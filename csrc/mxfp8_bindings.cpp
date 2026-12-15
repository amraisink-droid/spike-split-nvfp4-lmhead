#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cstdint>
#include "mxfp8_launch.h"

namespace {

inline void check_cuda(cudaError_t err, const char* name) {
    TORCH_CHECK(err == cudaSuccess, name, " failed: ", cudaGetErrorString(err));
}

inline void check_aligned16(const void* ptr, const char* name) {
    TORCH_CHECK((reinterpret_cast<uintptr_t>(ptr) & 15u) == 0u, name, " pointer must be 16-byte aligned");
}

std::vector<torch::Tensor> ce_spike_split_dual_mxfp8(
    torch::Tensor logits_bf, torch::Tensor targets_i32,
    bool zero_sum_renorm, bool independent_dw_zerosum
) {
    TORCH_CHECK(logits_bf.is_cuda() && targets_i32.is_cuda(), "ce_spike_split_dual_mxfp8 requires CUDA tensors");
    TORCH_CHECK(logits_bf.device() == targets_i32.device(), "logits and targets must be on the same CUDA device");
    TORCH_CHECK(logits_bf.dim() == 2 && targets_i32.dim() == 1, "expected 2D logits and 1D targets");
    c10::cuda::CUDAGuard guard(logits_bf.device());
    auto lg = logits_bf.to(torch::kBFloat16).contiguous();
    auto tg = targets_i32.to(torch::kInt32).contiguous();
    const int N_c = static_cast<int>(lg.size(0));
    const int V   = static_cast<int>(lg.size(1));
    TORCH_CHECK(tg.size(0) == N_c, "targets length mismatch");
    TORCH_CHECK(N_c % 128 == 0 && V % 128 == 0, "UE8M0-MXFP8 Spike-Split requires N_c%128==0 and V%128==0");

    auto fopt = lg.options().dtype(torch::kFloat32);
    auto dopt = lg.options().dtype(torch::kFloat64);
    auto uopt = lg.options().dtype(torch::kUInt8);
    auto row_loss   = torch::empty({N_c}, fopt);
    auto row_dlog_a = torch::empty({N_c}, fopt);
    auto py_out     = torch::empty({N_c}, fopt);
    auto top1_idx   = torch::empty({N_c}, lg.options().dtype(torch::kInt32));
    auto top1_val   = torch::empty({N_c}, fopt);
    auto row_s_out  = torch::empty({N_c}, fopt);
    auto shift_out  = torch::empty({N_c}, fopt);
    auto q_e4       = torch::empty({N_c, V}, uopt);
    auto q_sf       = torch::empty({N_c, V / 32}, uopt);
    auto qt_e4      = torch::empty({V, N_c}, uopt);
    auto qt_sf      = torch::empty({V, N_c / 32}, uopt);
    const bool want_r = zero_sum_renorm;
    const bool want_c = zero_sum_renorm && independent_dw_zerosum;
    auto q_sum_r_f64 = want_r ? torch::empty({N_c}, dopt) : torch::empty({0}, dopt);
    auto q_sum_c_f64 = want_c ? torch::empty({N_c}, dopt) : torch::empty({0}, dopt);

    check_cuda(p415_mxfp8::launch_ce_spike_split_dual_mxfp8(
        lg.data_ptr(), tg.data_ptr<int32_t>(),
        row_loss.data_ptr<float>(), row_dlog_a.data_ptr<float>(),
        py_out.data_ptr<float>(), top1_idx.data_ptr<int32_t>(), top1_val.data_ptr<float>(),
        row_s_out.data_ptr<float>(), shift_out.data_ptr<float>(),
        q_e4.data_ptr(), q_sf.data_ptr(), qt_e4.data_ptr(), qt_sf.data_ptr(),
        want_r ? q_sum_r_f64.data_ptr<double>() : nullptr,
        want_c ? q_sum_c_f64.data_ptr<double>() : nullptr,
        N_c, V, at::cuda::getCurrentCUDAStream()
    ), "ce_spike_split_dual_mxfp8");
    return {row_loss, row_dlog_a, py_out, top1_idx, top1_val, row_s_out, q_sum_r_f64, q_sum_c_f64, q_e4, q_sf, qt_e4, qt_sf};
}

std::vector<torch::Tensor> quant_t_mxfp8(torch::Tensor x_bf) {
    TORCH_CHECK(x_bf.is_cuda() && x_bf.dim() == 2, "quant_t_mxfp8 requires 2D CUDA tensor");
    c10::cuda::CUDAGuard guard(x_bf.device());
    auto xc = x_bf.to(torch::kBFloat16).contiguous();
    const int M = static_cast<int>(xc.size(0));
    const int K = static_cast<int>(xc.size(1));
    TORCH_CHECK(M % 128 == 0 && K % 128 == 0, "quant_t_mxfp8 requires M%128==0 && K%128==0");
    auto uopt = xc.options().dtype(torch::kUInt8);
    auto xt_e4 = torch::empty({K, M}, uopt);
    auto xt_sf = torch::empty({K, M / 32}, uopt);
    check_cuda(p415_mxfp8::launch_quant_t_mxfp8(
        xc.data_ptr(), xt_e4.data_ptr(), xt_sf.data_ptr(),
        M, K, at::cuda::getCurrentCUDAStream()
    ), "quant_t_mxfp8");
    return {xt_e4, xt_sf};
}

std::vector<torch::Tensor> head_dh_and_hscale_mxfp8(
    c10::optional<torch::Tensor> dh_tail_opt, torch::Tensor h_bf, torch::Tensor W_bf,
    torch::Tensor targets_i32, torch::Tensor py_val,
    torch::Tensor top1_idx, torch::Tensor top1_val,
    torch::Tensor row_s, torch::Tensor q_sum_r_f64, torch::Tensor q_sum_c_f64,
    double inv_N, bool emit_h_scaled, c10::optional<torch::Tensor> dh_out_opt,
    bool emit_rs_debug = false
) {
    TORCH_CHECK(h_bf.is_cuda() && W_bf.is_cuda() && h_bf.device() == W_bf.device(), "head_dh_and_hscale_mxfp8 requires CUDA tensors");
    const auto dev = h_bf.device();
    c10::cuda::CUDAGuard guard(dev);
    auto hc = h_bf.to(torch::kBFloat16).contiguous();
    auto wc = W_bf.to(torch::kBFloat16).contiguous();
    auto tg = targets_i32.to(torch::kInt32).contiguous();
    auto pyc = py_val.to(torch::kFloat32).contiguous();
    auto t1ic = top1_idx.to(torch::kInt32).contiguous();
    auto t1vc = top1_val.to(torch::kFloat32).contiguous();
    auto rsc = row_s.to(torch::kFloat32).contiguous();
    const int N_c = static_cast<int>(hc.size(0));
    const int D   = static_cast<int>(hc.size(1));
    const int V   = static_cast<int>(wc.size(0));
    TORCH_CHECK(D % 8 == 0 && wc.size(1) == D, "head_dh_and_hscale_mxfp8 requires D%8==0 and W.size(1)==D");
    TORCH_CHECK(q_sum_r_f64.numel() == 0 || (q_sum_r_f64.numel() == N_c && q_sum_r_f64.dtype() == torch::kFloat64 && q_sum_r_f64.is_cuda() && q_sum_r_f64.device() == dev),
                "q_sum_r_f64 must be empty or [N_c] float64 CUDA tensor");
    TORCH_CHECK(q_sum_c_f64.numel() == 0 || (q_sum_c_f64.numel() == N_c && q_sum_c_f64.dtype() == torch::kFloat64 && q_sum_c_f64.is_cuda() && q_sum_c_f64.device() == dev),
                "q_sum_c_f64 must be empty or [N_c] float64 CUDA tensor");
    auto qsr_c = q_sum_r_f64.contiguous();
    auto qsc_c = q_sum_c_f64.contiguous();

    const bool do_dh = dh_tail_opt.has_value();
    torch::Tensor dt_f32, dt_bf, dh_out;
    const float* dt_f32_ptr = nullptr;
    const void* dt_bf_ptr = nullptr;
    if (do_dh) {
        auto dt = dh_tail_opt.value().contiguous();
        TORCH_CHECK(dt.is_cuda() && dt.device() == dev && dt.size(0) == N_c && dt.size(1) == D, "dh_tail shape/device mismatch");
        if (dt.dtype() == torch::kFloat32) {
            dt_f32 = dt;
            dt_f32_ptr = dt_f32.data_ptr<float>();
        } else {
            dt_bf = dt.to(torch::kBFloat16).contiguous();
            dt_bf_ptr = dt_bf.data_ptr();
        }
        if (dh_out_opt.has_value()) {
            dh_out = dh_out_opt.value();
            TORCH_CHECK(dh_out.is_cuda() && dh_out.device() == dev && dh_out.dtype() == torch::kBFloat16
                        && dh_out.is_contiguous() && dh_out.size(0) == N_c && dh_out.size(1) == D,
                        "dh_out_opt must be contiguous BF16 [N_c, D]");
        } else {
            dh_out = torch::empty({N_c, D}, hc.options());
        }
    } else {
        dh_out = torch::empty({0}, hc.options());
    }

    torch::Tensor hs_bf = emit_h_scaled ? torch::empty({N_c, D}, hc.options()) : torch::empty({0}, hc.options());
    torch::Tensor rs_r_out = emit_rs_debug ? torch::empty({N_c}, hc.options().dtype(torch::kFloat32)) : torch::empty({0}, hc.options().dtype(torch::kFloat32));
    torch::Tensor rs_c_out = emit_rs_debug ? torch::empty({N_c}, hc.options().dtype(torch::kFloat32)) : torch::empty({0}, hc.options().dtype(torch::kFloat32));

    check_cuda(p415_mxfp8::launch_head_dh_and_hscale_mxfp8(
        dt_f32_ptr, dt_bf_ptr, hc.data_ptr(), wc.data_ptr(),
        tg.data_ptr<int32_t>(), pyc.data_ptr<float>(),
        t1ic.data_ptr<int32_t>(), t1vc.data_ptr<float>(),
        rsc.data_ptr<float>(),
        (qsr_c.numel() == N_c) ? qsr_c.data_ptr<double>() : nullptr,
        (qsc_c.numel() == N_c) ? qsc_c.data_ptr<double>() : nullptr,
        do_dh ? dh_out.data_ptr() : nullptr,
        emit_h_scaled ? hs_bf.data_ptr() : nullptr,
        emit_rs_debug ? rs_r_out.data_ptr<float>() : nullptr,
        emit_rs_debug ? rs_c_out.data_ptr<float>() : nullptr,
        N_c, D, V, static_cast<float>(inv_N),
        at::cuda::getCurrentCUDAStream()
    ), "head_dh_and_hscale_mxfp8");

    if (emit_rs_debug) {
        return {dh_out, hs_bf, rs_r_out, rs_c_out};
    }
    return {dh_out, hs_bf};
}

torch::Tensor mxfp8_gemm(
    torch::Tensor a_e4, torch::Tensor a_sf,
    torch::Tensor b_e4, torch::Tensor b_sf,
    double host_alpha, bool out_fp32,
    c10::optional<torch::Tensor> c_accum_opt, double beta,
    c10::optional<torch::Tensor> bf16_scratch_opt
) {
    TORCH_CHECK(a_e4.is_cuda() && a_sf.is_cuda() && b_e4.is_cuda() && b_sf.is_cuda(), "mxfp8_gemm requires CUDA tensors");
    const auto dev = a_e4.device();
    TORCH_CHECK(a_sf.device() == dev && b_e4.device() == dev && b_sf.device() == dev, "mxfp8_gemm tensors must share CUDA device");
    TORCH_CHECK(a_e4.is_contiguous() && a_sf.is_contiguous() && b_e4.is_contiguous() && b_sf.is_contiguous(), "mxfp8_gemm requires contiguous inputs");
    TORCH_CHECK(a_e4.dtype() == torch::kUInt8 && a_sf.dtype() == torch::kUInt8
                && b_e4.dtype() == torch::kUInt8 && b_sf.dtype() == torch::kUInt8, "mxfp8_gemm expects uint8 buffers");
    TORCH_CHECK(a_e4.dim() == 2 && b_e4.dim() == 2, "mxfp8_gemm expects 2D matrices");
    TORCH_CHECK(beta == 0.0 || beta == 1.0, "mxfp8_gemm only supports beta in {0.0, 1.0}");

    c10::cuda::CUDAGuard guard(dev);
    const int64_t M = a_e4.size(0);
    const int64_t K = a_e4.size(1);
    const int64_t N = b_e4.size(0);
    TORCH_CHECK(b_e4.size(1) == K, "mxfp8_gemm K dimension mismatch");
    TORCH_CHECK(M % 128 == 0 && N % 128 == 0 && K % 128 == 0, "mxfp8_gemm requires M%128==0, N%128==0, K%128==0");
    TORCH_CHECK(a_sf.numel() == M * (K / 32) && b_sf.numel() == N * (K / 32), "mxfp8_gemm SF numel mismatch");

    const auto expected_dt = out_fp32 ? torch::kFloat32 : torch::kBFloat16;
    torch::Tensor d_out;
    if (c_accum_opt.has_value()) {
        d_out = c_accum_opt.value();
        TORCH_CHECK(d_out.is_cuda() && d_out.device() == dev && d_out.is_contiguous()
                    && d_out.dtype() == expected_dt && d_out.dim() == 2 && d_out.size(0) == M && d_out.size(1) == N,
                    "mxfp8_gemm c_accum_opt mismatch");
    } else {
        TORCH_CHECK(beta == 0.0, "mxfp8_gemm requires c_accum_opt when beta != 0.0");
        d_out = torch::empty({M, N}, a_e4.options().dtype(expected_dt));
    }

    torch::Tensor scratch;
    void* scratch_ptr = nullptr;
    if (out_fp32) {
        if (bf16_scratch_opt.has_value()) {
            scratch = bf16_scratch_opt.value();
            TORCH_CHECK(scratch.is_cuda() && scratch.device() == dev && scratch.is_contiguous()
                        && scratch.dtype() == torch::kBFloat16 && scratch.dim() == 2
                        && scratch.size(0) == M && scratch.size(1) == N,
                        "mxfp8_gemm bf16_scratch_opt mismatch");
            scratch_ptr = scratch.data_ptr();
            check_aligned16(scratch_ptr, "bf16_scratch");
        } else if (!p415_mxfp8::query_mxfp8_plan_native_fp32(M, N, K, dev.index())) {
            scratch = torch::empty({M, N}, a_e4.options().dtype(torch::kBFloat16));
            scratch_ptr = scratch.data_ptr();
            check_aligned16(scratch_ptr, "bf16_scratch");
        }
    }

    check_aligned16(a_e4.data_ptr(), "a_e4");
    check_aligned16(a_sf.data_ptr(), "a_sf");
    check_aligned16(b_e4.data_ptr(), "b_e4");
    check_aligned16(b_sf.data_ptr(), "b_sf");
    check_aligned16(d_out.data_ptr(), "d_out");

    check_cuda(p415_mxfp8::launch_cublaslt_mxfp8_gemm(
        a_e4.data_ptr(), a_sf.data_ptr(),
        b_e4.data_ptr(), b_sf.data_ptr(),
        static_cast<float>(host_alpha), d_out.data_ptr(), out_fp32, static_cast<float>(beta),
        scratch_ptr, M, N, K, dev.index(), at::cuda::getCurrentCUDAStream()
    ), "mxfp8_gemm");
    return d_out;
}

bool mxfp8_plan_uses_native_fp32(int64_t M, int64_t N, int64_t K) {
    TORCH_CHECK(M % 128 == 0 && N % 128 == 0 && K % 128 == 0, "mxfp8_plan_uses_native_fp32 alignment mismatch");
    int dev_idx = at::cuda::current_device();
    return p415_mxfp8::query_mxfp8_plan_native_fp32(M, N, K, dev_idx);
}

void head_dw_spike_add_mxfp8(
    torch::Tensor h_bf, torch::Tensor targets_i32, torch::Tensor py_val,
    torch::Tensor top1_idx, torch::Tensor top1_val, torch::Tensor dW_f32, double inv_N
) {
    TORCH_CHECK(h_bf.is_cuda() && dW_f32.is_cuda() && h_bf.device() == dW_f32.device(), "head_dw_spike_add_mxfp8 device mismatch");
    TORCH_CHECK(dW_f32.dtype() == torch::kFloat32 && dW_f32.is_contiguous() && dW_f32.dim() == 2, "dW_f32 must be contiguous FP32 [V, D]");
    c10::cuda::CUDAGuard guard(h_bf.device());
    auto hc = h_bf.to(torch::kBFloat16).contiguous();
    auto tg = targets_i32.to(torch::kInt32).contiguous();
    auto py = py_val.to(torch::kFloat32).contiguous();
    auto t1i = top1_idx.to(torch::kInt32).contiguous();
    auto t1v = top1_val.to(torch::kFloat32).contiguous();
    const int N_c = static_cast<int>(hc.size(0));
    const int D   = static_cast<int>(hc.size(1));
    const int V   = static_cast<int>(dW_f32.size(0));
    TORCH_CHECK(dW_f32.size(1) == D, "dW_f32 D mismatch");
    check_cuda(p415_mxfp8::launch_head_dw_spike_add_mxfp8(
        hc.data_ptr(), tg.data_ptr<int32_t>(), py.data_ptr<float>(),
        t1i.data_ptr<int32_t>(), t1v.data_ptr<float>(),
        dW_f32.data_ptr<float>(), N_c, D, V, static_cast<float>(inv_N),
        at::cuda::getCurrentCUDAStream()
    ), "head_dw_spike_add_mxfp8");
}

}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("ce_spike_split_dual_mxfp8", &ce_spike_split_dual_mxfp8,
          "Blackwell sm_120a 1-pass Dual-UE8M0-MXFP8 Spike-Split CE",
          py::arg("logits_bf"), py::arg("targets_i32"),
          py::arg("zero_sum_renorm") = true, py::arg("independent_dw_zerosum") = true);
    m.def("quant_t_mxfp8", &quant_t_mxfp8, "64x64 SMEM Transpose + 1x32 UE8M0-MXFP8 quantizer",
          py::arg("x_bf"));
    m.def("head_dh_and_hscale_mxfp8", &head_dh_and_hscale_mxfp8, "Fused dH spike finalize + H_scaled (FP64 dual zero-sum)",
          py::arg("dh_tail_opt"), py::arg("h_bf"), py::arg("W_bf"),
          py::arg("targets_i32"), py::arg("py_val"), py::arg("top1_idx"), py::arg("top1_val"),
          py::arg("row_s"), py::arg("q_sum_r_f64"), py::arg("q_sum_c_f64"),
          py::arg("inv_N"), py::arg("emit_h_scaled"), py::arg("dh_out_opt") = c10::nullopt,
          py::arg("emit_rs_debug") = false);
    m.def("mxfp8_gemm", &mxfp8_gemm, "Blackwell cuBLASLt VEC32_UE8M0 MXFP8 GEMM",
          py::arg("a_e4"), py::arg("a_sf"), py::arg("b_e4"), py::arg("b_sf"),
          py::arg("host_alpha") = 1.0, py::arg("out_fp32") = true,
          py::arg("c_accum_opt") = c10::nullopt, py::arg("beta") = 0.0,
          py::arg("bf16_scratch_opt") = c10::nullopt);
    m.def("mxfp8_plan_uses_native_fp32", &mxfp8_plan_uses_native_fp32, "Query cuBLASLt VEC32_UE8M0 native FP32 support");
    m.def("head_dw_spike_add_mxfp8", &head_dw_spike_add_mxfp8, "Exact FP32 (y, top1) spike add into dW_f32");
}
