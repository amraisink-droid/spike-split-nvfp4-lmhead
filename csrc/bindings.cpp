#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cstdint>
#include "launch.h"

namespace {

inline void check_cuda(cudaError_t err, const char* name) {
    TORCH_CHECK(err == cudaSuccess, name, " failed: ", cudaGetErrorString(err));
}

inline void check_aligned16(const void* ptr, const char* name) {
    TORCH_CHECK((reinterpret_cast<uintptr_t>(ptr) & 15u) == 0u, name, " pointer must be 16-byte aligned");
}

std::vector<torch::Tensor> ce_spike_split_dual_nvfp4(
    torch::Tensor logits_bf, torch::Tensor targets_i32,
    bool zero_sum_renorm, bool independent_dw_zerosum, bool use_sr, bool apply_h16, int64_t rng_seed,
    c10::optional<torch::Tensor> rng_counter_opt = c10::nullopt
) {
    TORCH_CHECK(logits_bf.is_cuda() && targets_i32.is_cuda(), "ce_spike_split_dual_nvfp4 requires CUDA tensors");
    TORCH_CHECK(logits_bf.device() == targets_i32.device(), "logits and targets must be on the same CUDA device");
    TORCH_CHECK(logits_bf.dim() == 2 && targets_i32.dim() == 1, "expected 2D logits and 1D targets");
    c10::cuda::CUDAGuard guard(logits_bf.device());
    auto lg = logits_bf.to(torch::kBFloat16).contiguous();
    auto tg = targets_i32.to(torch::kInt32).contiguous();
    const int N_c = static_cast<int>(lg.size(0));
    const int V   = static_cast<int>(lg.size(1));
    TORCH_CHECK(tg.size(0) == N_c, "targets length mismatch");
    TORCH_CHECK(N_c % 128 == 0 && V % 128 == 0, "NVFP4 Spike-Split requires N_c%128==0 and V%128==0");

    uint64_t* rng_cnt_ptr = nullptr;
    if (rng_counter_opt.has_value()) {
        auto rc = rng_counter_opt.value();
        TORCH_CHECK(rc.is_cuda() && rc.device() == lg.device() && rc.dtype() == torch::kInt64 && rc.numel() == 1 && rc.is_contiguous(),
                    "rng_counter_dev must be 1-element contiguous int64 CUDA tensor on same device");
        rng_cnt_ptr = reinterpret_cast<uint64_t*>(rc.data_ptr<int64_t>());
    }

    auto fopt = lg.options().dtype(torch::kFloat32);
    auto uopt = lg.options().dtype(torch::kUInt8);
    auto row_loss   = torch::empty({N_c}, fopt);
    auto row_dlog_a = torch::empty({N_c}, fopt);
    auto py_out     = torch::empty({N_c}, fopt);
    auto top1_idx   = torch::empty({N_c}, lg.options().dtype(torch::kInt32));
    auto top1_val   = torch::empty({N_c}, fopt);
    auto row_s_out  = torch::empty({N_c}, fopt);
    auto shift_out  = torch::empty({N_c}, fopt);
    auto q_u8       = torch::empty({N_c, V / 2}, uopt);
    auto q_sf       = torch::empty({N_c, V / 16}, uopt);
    auto qt_u8      = torch::empty({V, N_c / 2}, uopt);
    auto qt_sf      = torch::empty({V, N_c / 16}, uopt);
    const bool want_r = (zero_sum_renorm && !apply_h16);
    const bool want_c = (want_r && independent_dw_zerosum);
    auto q_sum_r_i64 = want_r
        ? torch::empty({N_c}, lg.options().dtype(torch::kInt64))
        : torch::empty({0}, lg.options().dtype(torch::kInt64));
    auto q_sum_c_i64 = want_c
        ? torch::empty({N_c}, lg.options().dtype(torch::kInt64))
        : torch::empty({0}, lg.options().dtype(torch::kInt64));

    check_cuda(p415::launch_ce_spike_split_dual_nvfp4(
        lg.data_ptr(), tg.data_ptr<int32_t>(),
        row_loss.data_ptr<float>(), row_dlog_a.data_ptr<float>(),
        py_out.data_ptr<float>(), top1_idx.data_ptr<int32_t>(), top1_val.data_ptr<float>(),
        row_s_out.data_ptr<float>(), shift_out.data_ptr<float>(),
        q_u8.data_ptr(), q_sf.data_ptr(), qt_u8.data_ptr(), qt_sf.data_ptr(),
        want_r ? reinterpret_cast<uint64_t*>(q_sum_r_i64.data_ptr<int64_t>()) : nullptr,
        want_c ? reinterpret_cast<uint64_t*>(q_sum_c_i64.data_ptr<int64_t>()) : nullptr,
        rng_cnt_ptr,
        N_c, V, use_sr, apply_h16, static_cast<uint64_t>(rng_seed),
        lg.device().index(), at::cuda::getCurrentCUDAStream()
    ), "ce_spike_split_dual_nvfp4");
    return {row_loss, row_dlog_a, py_out, top1_idx, top1_val, row_s_out, q_sum_r_i64, q_sum_c_i64, q_u8, q_sf, qt_u8, qt_sf};
}

std::vector<torch::Tensor> quant_t_nvfp4(
    torch::Tensor x_bf, torch::Tensor g_scale_dev, bool apply_h16
) {
    TORCH_CHECK(x_bf.is_cuda() && g_scale_dev.is_cuda() && x_bf.device() == g_scale_dev.device(), "quant_t_nvfp4 requires CUDA tensors on same device");
    TORCH_CHECK(x_bf.dim() == 2 && g_scale_dev.numel() == 1, "quant_t_nvfp4 shape mismatch");
    c10::cuda::CUDAGuard guard(x_bf.device());
    auto xc = x_bf.to(torch::kBFloat16).contiguous();
    auto gs = g_scale_dev.to(torch::kFloat32).contiguous();
    const int M = static_cast<int>(xc.size(0));
    const int K = static_cast<int>(xc.size(1));
    TORCH_CHECK(M % 128 == 0 && K % 128 == 0, "quant_t_nvfp4 requires M%128==0 && K%128==0");
    auto uopt = xc.options().dtype(torch::kUInt8);
    auto xt_u8 = torch::empty({K, M / 2}, uopt);
    auto xt_sf = torch::empty({K, M / 16}, uopt);
    check_cuda(p415::launch_quant_t_nvfp4(
        xc.data_ptr(), gs.data_ptr<float>(),
        xt_u8.data_ptr(), xt_sf.data_ptr(),
        M, K, apply_h16, at::cuda::getCurrentCUDAStream()
    ), "quant_t_nvfp4");
    return {xt_u8, xt_sf};
}

std::vector<torch::Tensor> nvfp4_t_residual_bf16(
    torch::Tensor W_bf, torch::Tensor wt_u8, torch::Tensor wt_sf, torch::Tensor g_scale0_dev
) {
    TORCH_CHECK(W_bf.is_cuda() && wt_u8.is_cuda() && wt_sf.is_cuda() && g_scale0_dev.is_cuda(),
                "nvfp4_t_residual_bf16 requires CUDA tensors");
    const auto dev = W_bf.device();
    TORCH_CHECK(wt_u8.device() == dev && wt_sf.device() == dev && g_scale0_dev.device() == dev,
                "nvfp4_t_residual_bf16 tensors must be on the same CUDA device");
    TORCH_CHECK(W_bf.dim() == 2 && wt_u8.dim() == 2 && g_scale0_dev.numel() == 1,
                "nvfp4_t_residual_bf16 shape mismatch");
    TORCH_CHECK(wt_u8.dtype() == torch::kUInt8 && wt_sf.dtype() == torch::kUInt8
                && wt_u8.is_contiguous() && wt_sf.is_contiguous(),
                "nvfp4_t_residual_bf16 requires contiguous uint8 wt_u8 and wt_sf");
    c10::cuda::CUDAGuard guard(dev);
    auto wc = W_bf.to(torch::kBFloat16).contiguous();
    auto gs0 = g_scale0_dev.to(torch::kFloat32).contiguous();
    const int M = static_cast<int>(wc.size(0));
    const int K = static_cast<int>(wc.size(1));
    TORCH_CHECK(M % 128 == 0 && K % 128 == 0, "nvfp4_t_residual_bf16 requires M%128==0 && K%128==0");
    TORCH_CHECK(wt_u8.size(0) == K && wt_u8.size(1) == M / 2, "wt_u8 shape must be [K, M/2]");
    TORCH_CHECK(wt_sf.numel() == static_cast<int64_t>(K) * (M / 16), "wt_sf numel mismatch");
    auto w_res = torch::empty({M, K}, wc.options());
    auto gw1 = torch::empty({1}, wc.options().dtype(torch::kFloat32));
    check_aligned16(wc.data_ptr(), "W_bf");
    check_aligned16(wt_u8.data_ptr(), "wt_u8");
    check_aligned16(w_res.data_ptr(), "W_res_bf");
    check_cuda(p415::launch_nvfp4_t_residual_bf16(
        wc.data_ptr(), wt_u8.data_ptr(), wt_sf.data_ptr(), gs0.data_ptr<float>(),
        w_res.data_ptr(), gw1.data_ptr<float>(),
        M, K, at::cuda::getCurrentCUDAStream()
    ), "nvfp4_t_residual_bf16");
    return {w_res, gw1};
}

std::vector<torch::Tensor> head_dh_and_hscale_nvfp4(
    c10::optional<torch::Tensor> dh_tail_bf_opt, torch::Tensor h_bf, torch::Tensor W_bf,
    torch::Tensor targets_i32, torch::Tensor py_val,
    torch::Tensor top1_idx, torch::Tensor top1_val,
    torch::Tensor row_s, torch::Tensor q_sum_r_i64, torch::Tensor q_sum_c_i64,
    double inv_N, bool emit_h_scaled, c10::optional<torch::Tensor> dh_out_opt,
    bool emit_rs_debug = false
) {
    TORCH_CHECK(h_bf.is_cuda() && W_bf.is_cuda() && h_bf.device() == W_bf.device(), "head_dh_and_hscale_nvfp4 requires CUDA tensors");
    const auto dev = h_bf.device();
    TORCH_CHECK(targets_i32.is_cuda() && targets_i32.device() == dev
                && py_val.is_cuda() && py_val.device() == dev
                && top1_idx.is_cuda() && top1_idx.device() == dev
                && top1_val.is_cuda() && top1_val.device() == dev
                && row_s.is_cuda() && row_s.device() == dev,
                "head_dh_and_hscale_nvfp4 row vectors must be on same CUDA device as h_bf");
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
    TORCH_CHECK(D % 8 == 0 && wc.size(1) == D, "head_dh_and_hscale_nvfp4 requires D%8==0 and W.size(1)==D");
    TORCH_CHECK(tg.numel() == N_c && pyc.numel() == N_c && t1ic.numel() == N_c && t1vc.numel() == N_c && rsc.numel() == N_c,
                "row vector length mismatch");

    // Strict validation: mass tensor must be either empty (0) or exact N_c on SAME CUDA device!
    TORCH_CHECK(q_sum_r_i64.numel() == 0 || (q_sum_r_i64.numel() == N_c && q_sum_r_i64.dtype() == torch::kInt64 && q_sum_r_i64.is_cuda() && q_sum_r_i64.device() == dev),
                "q_sum_r_i64 must be empty or [N_c] int64 CUDA tensor on same device");
    TORCH_CHECK(q_sum_c_i64.numel() == 0 || (q_sum_c_i64.numel() == N_c && q_sum_c_i64.dtype() == torch::kInt64 && q_sum_c_i64.is_cuda() && q_sum_c_i64.device() == dev),
                "q_sum_c_i64 must be empty or [N_c] int64 CUDA tensor on same device");
    auto qsr_c = q_sum_r_i64.contiguous();
    auto qsc_c = q_sum_c_i64.contiguous();

    const bool do_dh = dh_tail_bf_opt.has_value();
    torch::Tensor dt;
    torch::Tensor dh_out;
    if (do_dh) {
        dt = dh_tail_bf_opt.value().to(torch::kBFloat16).contiguous();
        TORCH_CHECK(dt.is_cuda() && dt.device() == hc.device() && dt.size(0) == N_c && dt.size(1) == D, "dh_tail shape/device mismatch");
        if (dh_out_opt.has_value()) {
            dh_out = dh_out_opt.value();
            TORCH_CHECK(dh_out.is_cuda() && dh_out.device() == hc.device() && dh_out.dtype() == torch::kBFloat16
                        && dh_out.is_contiguous() && dh_out.size(0) == N_c && dh_out.size(1) == D,
                        "dh_out_opt must be contiguous BF16 [N_c, D] on same device");
        } else {
            dh_out = torch::empty({N_c, D}, hc.options());
        }
    } else {
        dh_out = torch::empty({0}, hc.options());
    }

    torch::Tensor hs_bf = emit_h_scaled
        ? torch::empty({N_c, D}, hc.options())
        : torch::empty({0}, hc.options());
    torch::Tensor ghs_out = emit_h_scaled
        ? torch::empty({1}, hc.options().dtype(torch::kFloat32))
        : torch::empty({0}, hc.options().dtype(torch::kFloat32));
    torch::Tensor rs_r_out = emit_rs_debug
        ? torch::empty({N_c}, hc.options().dtype(torch::kFloat32))
        : torch::empty({0}, hc.options().dtype(torch::kFloat32));
    torch::Tensor rs_c_out = emit_rs_debug
        ? torch::empty({N_c}, hc.options().dtype(torch::kFloat32))
        : torch::empty({0}, hc.options().dtype(torch::kFloat32));

    const uint64_t* qsum_r_ptr = (qsr_c.numel() == N_c)
        ? reinterpret_cast<const uint64_t*>(qsr_c.data_ptr<int64_t>())
        : nullptr;
    const uint64_t* qsum_c_ptr = (qsc_c.numel() == N_c)
        ? reinterpret_cast<const uint64_t*>(qsc_c.data_ptr<int64_t>())
        : nullptr;

    check_cuda(p415::launch_head_dh_and_hscale_nvfp4(
        do_dh ? dt.data_ptr() : nullptr, hc.data_ptr(), wc.data_ptr(),
        tg.data_ptr<int32_t>(), pyc.data_ptr<float>(),
        t1ic.data_ptr<int32_t>(), t1vc.data_ptr<float>(),
        rsc.data_ptr<float>(), qsum_r_ptr, qsum_c_ptr,
        do_dh ? dh_out.data_ptr() : nullptr,
        emit_h_scaled ? hs_bf.data_ptr() : nullptr,
        emit_h_scaled ? ghs_out.data_ptr<float>() : nullptr,
        emit_rs_debug ? rs_r_out.data_ptr<float>() : nullptr,
        emit_rs_debug ? rs_c_out.data_ptr<float>() : nullptr,
        N_c, D, V, static_cast<float>(inv_N), 1.0f / 1024.0f,
        at::cuda::getCurrentCUDAStream()
    ), "head_dh_and_hscale_nvfp4");

    if (emit_rs_debug) {
        return {dh_out, hs_bf, ghs_out, rs_r_out, rs_c_out};
    }
    return {dh_out, hs_bf, ghs_out};
}

torch::Tensor nvfp4_gemm(
    torch::Tensor a_u8, torch::Tensor a_sf,
    torch::Tensor b_u8, torch::Tensor b_sf,
    torch::Tensor alpha_dev, double host_mult,
    bool out_fp32, c10::optional<torch::Tensor> c_accum_opt, double beta,
    c10::optional<torch::Tensor> bf16_scratch_opt
) {
    TORCH_CHECK(a_u8.is_cuda() && a_sf.is_cuda() && b_u8.is_cuda() && b_sf.is_cuda() && alpha_dev.is_cuda(),
                "nvfp4_gemm requires CUDA tensors");
    const auto dev = a_u8.device();
    TORCH_CHECK(a_sf.device() == dev && b_u8.device() == dev && b_sf.device() == dev && alpha_dev.device() == dev,
                "nvfp4_gemm tensors must be on the same CUDA device");
    TORCH_CHECK(a_u8.is_contiguous() && a_sf.is_contiguous() && b_u8.is_contiguous() && b_sf.is_contiguous() && alpha_dev.is_contiguous(),
                "nvfp4_gemm requires contiguous inputs");
    TORCH_CHECK(a_u8.dtype() == torch::kUInt8 && a_sf.dtype() == torch::kUInt8
                && b_u8.dtype() == torch::kUInt8 && b_sf.dtype() == torch::kUInt8
                && alpha_dev.dtype() == torch::kFloat32 && alpha_dev.numel() == 1,
                "nvfp4_gemm dtype mismatch");
    TORCH_CHECK(a_u8.dim() == 2 && b_u8.dim() == 2, "nvfp4_gemm expects 2D matrices");
    TORCH_CHECK(beta == 0.0 || beta == 1.0, "nvfp4_gemm only supports beta in {0.0, 1.0}");

    c10::cuda::CUDAGuard guard(dev);
    const int64_t M = a_u8.size(0);
    const int64_t K = a_u8.size(1) * 2;
    const int64_t N = b_u8.size(0);
    TORCH_CHECK(b_u8.size(1) == a_u8.size(1), "nvfp4_gemm K dimension mismatch between A and B");
    TORCH_CHECK(M % 128 == 0 && N % 128 == 0 && K % 64 == 0, "NVFP4 GEMM alignment M%128,N%128,K%64");
    TORCH_CHECK(a_sf.numel() == M * (K / 16) && b_sf.numel() == N * (K / 16), "nvfp4_gemm SF numel mismatch");

    const auto expected_dt = out_fp32 ? torch::kFloat32 : torch::kBFloat16;
    torch::Tensor d_out;
    if (c_accum_opt.has_value()) {
        d_out = c_accum_opt.value();
        TORCH_CHECK(d_out.is_cuda() && d_out.device() == dev && d_out.is_contiguous()
                    && d_out.dtype() == expected_dt && d_out.dim() == 2 && d_out.size(0) == M && d_out.size(1) == N,
                    "nvfp4_gemm c_accum_opt shape/dtype/device/contiguity mismatch");
    } else {
        TORCH_CHECK(beta == 0.0, "nvfp4_gemm requires c_accum_opt when beta != 0.0");
        d_out = torch::empty({M, N}, a_u8.options().dtype(expected_dt));
    }

    torch::Tensor scratch;
    void* scratch_ptr = nullptr;
    if (out_fp32) {
        if (bf16_scratch_opt.has_value()) {
            scratch = bf16_scratch_opt.value();
            TORCH_CHECK(scratch.is_cuda() && scratch.device() == dev && scratch.is_contiguous()
                        && scratch.dtype() == torch::kBFloat16 && scratch.dim() == 2
                        && scratch.size(0) == M && scratch.size(1) == N,
                        "nvfp4_gemm bf16_scratch_opt shape/dtype/device/contiguity mismatch");
            scratch_ptr = scratch.data_ptr();
            check_aligned16(scratch_ptr, "bf16_scratch");
        } else if (!p415::query_nvfp4_plan_native_fp32(M, N, K, dev.index())) {
            scratch = torch::empty({M, N}, a_u8.options().dtype(torch::kBFloat16));
            scratch_ptr = scratch.data_ptr();
            check_aligned16(scratch_ptr, "bf16_scratch");
        }
    }

    check_aligned16(a_u8.data_ptr(), "a_u8");
    check_aligned16(a_sf.data_ptr(), "a_sf");
    check_aligned16(b_u8.data_ptr(), "b_u8");
    check_aligned16(b_sf.data_ptr(), "b_sf");
    check_aligned16(d_out.data_ptr(), "d_out");

    check_cuda(p415::launch_cublaslt_nvfp4_gemm(
        a_u8.data_ptr(), a_sf.data_ptr(),
        b_u8.data_ptr(), b_sf.data_ptr(),
        alpha_dev.data_ptr<float>(), static_cast<float>(host_mult),
        d_out.data_ptr(), out_fp32, static_cast<float>(beta),
        scratch_ptr, M, N, K, dev.index(),
        at::cuda::getCurrentCUDAStream()
    ), "nvfp4_gemm");
    return d_out;
}

bool nvfp4_plan_uses_native_fp32(int64_t M, int64_t N, int64_t K) {
    TORCH_CHECK(M % 128 == 0 && N % 128 == 0 && K % 64 == 0, "alignment M%128,N%128,K%64");
    int dev_id = at::cuda::current_device();
    return p415::query_nvfp4_plan_native_fp32(M, N, K, dev_id);
}

std::vector<torch::Tensor> ce_global_e5m2_dual(
    torch::Tensor logits_bf, torch::Tensor targets_i32, double grad_scale
) {
    TORCH_CHECK(logits_bf.is_cuda() && targets_i32.is_cuda() && logits_bf.device() == targets_i32.device(),
                "ce_global_e5m2_dual requires CUDA tensors on same device");
    c10::cuda::CUDAGuard guard(logits_bf.device());
    auto lg = logits_bf.to(torch::kBFloat16).contiguous();
    auto tg = targets_i32.to(torch::kInt32).contiguous();
    const int N_c = static_cast<int>(lg.size(0));
    const int V   = static_cast<int>(lg.size(1));
    TORCH_CHECK(tg.numel() == N_c, "targets length mismatch");
    TORCH_CHECK(N_c % 128 == 0 && V % 64 == 0, "ce_global_e5m2_dual requires N_c%128==0 and V%64==0");
    auto fopt = lg.options().dtype(torch::kFloat32);
    auto e5opt = lg.options().dtype(torch::kFloat8_e5m2);
    auto row_loss = torch::empty({N_c}, fopt);
    auto row_lse  = torch::empty({N_c}, fopt);
    auto g_e5     = torch::empty({N_c, V}, e5opt);
    auto g_e5_t   = torch::empty({V, N_c}, e5opt);
    check_cuda(p415::launch_ce_global_e5m2_dual(
        lg.data_ptr(), tg.data_ptr<int32_t>(),
        row_loss.data_ptr<float>(), row_lse.data_ptr<float>(),
        g_e5.data_ptr(), g_e5_t.data_ptr(),
        N_c, V, static_cast<float>(grad_scale),
        at::cuda::getCurrentCUDAStream()
    ), "ce_global_e5m2_dual");
    return {row_loss, g_e5, g_e5_t};
}

torch::Tensor e5m2_e4m3_gemm(
    torch::Tensor a_e5, torch::Tensor b_e4,
    torch::Tensor sa_dev, torch::Tensor sb_dev,
    bool out_fp32, c10::optional<torch::Tensor> c_accum_opt, double beta
) {
    TORCH_CHECK(a_e5.is_cuda() && b_e4.is_cuda() && sa_dev.is_cuda() && sb_dev.is_cuda(), "e5m2_e4m3_gemm requires CUDA");
    const auto dev = a_e5.device();
    TORCH_CHECK(b_e4.device() == dev && sa_dev.device() == dev && sb_dev.device() == dev, "device mismatch");
    TORCH_CHECK(a_e5.is_contiguous() && b_e4.is_contiguous() && sa_dev.is_contiguous() && sb_dev.is_contiguous(), "contiguous required");
    TORCH_CHECK(a_e5.dtype() == torch::kFloat8_e5m2 && b_e4.dtype() == torch::kFloat8_e4m3fn
                && sa_dev.dtype() == torch::kFloat32 && sb_dev.dtype() == torch::kFloat32
                && sa_dev.numel() == 1 && sb_dev.numel() == 1, "dtype mismatch");
    TORCH_CHECK(a_e5.dim() == 2 && b_e4.dim() == 2 && a_e5.size(1) == b_e4.size(1), "shape/K mismatch");
    TORCH_CHECK(beta == 0.0 || beta == 1.0, "e5m2_e4m3_gemm only supports beta in {0.0, 1.0}");
    c10::cuda::CUDAGuard guard(dev);
    const int64_t M = a_e5.size(0);
    const int64_t K = a_e5.size(1);
    const int64_t N = b_e4.size(0);
    const auto expected_dt = out_fp32 ? torch::kFloat32 : torch::kBFloat16;
    torch::Tensor d_out;
    if (c_accum_opt.has_value()) {
        d_out = c_accum_opt.value();
        TORCH_CHECK(d_out.is_cuda() && d_out.device() == dev && d_out.is_contiguous()
                    && d_out.dtype() == expected_dt && d_out.dim() == 2 && d_out.size(0) == M && d_out.size(1) == N,
                    "e5m2_e4m3_gemm c_accum_opt mismatch");
    } else {
        TORCH_CHECK(beta == 0.0, "e5m2_e4m3_gemm requires c_accum_opt when beta != 0.0");
        d_out = torch::empty({M, N}, a_e5.options().dtype(expected_dt));
    }
    check_cuda(p415::launch_cublaslt_e5m2_e4m3_gemm(
        a_e5.data_ptr(), b_e4.data_ptr(),
        sa_dev.data_ptr<float>(), sb_dev.data_ptr<float>(),
        d_out.data_ptr(), out_fp32, static_cast<float>(beta),
        M, N, K, dev.index(),
        at::cuda::getCurrentCUDAStream()
    ), "e5m2_e4m3_gemm");
    return d_out;
}


void head_dw_spike_add(
    torch::Tensor h_bf, torch::Tensor targets_i32, torch::Tensor py_val,
    torch::Tensor top1_idx, torch::Tensor top1_val,
    torch::Tensor dW_f32, double inv_N
) {
    TORCH_CHECK(h_bf.is_cuda() && dW_f32.is_cuda() && h_bf.device() == dW_f32.device(), "head_dw_spike_add requires CUDA");
    c10::cuda::CUDAGuard guard(h_bf.device());
    auto hc = h_bf.to(torch::kBFloat16).contiguous();
    auto tg = targets_i32.to(torch::kInt32).contiguous();
    auto pyc = py_val.to(torch::kFloat32).contiguous();
    auto t1i = top1_idx.to(torch::kInt32).contiguous();
    auto t1v = top1_val.to(torch::kFloat32).contiguous();
    TORCH_CHECK(dW_f32.dtype() == torch::kFloat32 && dW_f32.is_contiguous(), "dW_f32 must be contiguous fp32");
    const int N_c = static_cast<int>(hc.size(0));
    const int D   = static_cast<int>(hc.size(1));
    const int V   = static_cast<int>(dW_f32.size(0));
    check_cuda(p415::launch_head_dw_spike_add(
        hc.data_ptr(), tg.data_ptr<int32_t>(), pyc.data_ptr<float>(),
        t1i.data_ptr<int32_t>(), t1v.data_ptr<float>(), dW_f32.data_ptr<float>(),
        N_c, D, V, static_cast<float>(inv_N), at::cuda::getCurrentCUDAStream()
    ), "head_dw_spike_add");
}

}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def(
        "ce_spike_split_dual_nvfp4", &ce_spike_split_dual_nvfp4,
        py::arg("logits_bf"), py::arg("targets_i32"),
        py::arg("zero_sum_renorm"), py::arg("independent_dw_zerosum"),
        py::arg("use_sr"), py::arg("apply_h16"), py::arg("rng_seed"),
        py::arg("rng_counter_opt") = c10::nullopt
    );
    m.def("quant_t_nvfp4", &quant_t_nvfp4);
    m.def("nvfp4_t_residual_bf16", &nvfp4_t_residual_bf16);
    m.def(
        "head_dh_and_hscale_nvfp4", &head_dh_and_hscale_nvfp4,
        py::arg("dh_tail_bf_opt"), py::arg("h_bf"), py::arg("W_bf"),
        py::arg("targets_i32"), py::arg("py_val"),
        py::arg("top1_idx"), py::arg("top1_val"),
        py::arg("row_s"), py::arg("q_sum_r_i64"), py::arg("q_sum_c_i64"),
        py::arg("inv_N"), py::arg("emit_h_scaled"), py::arg("dh_out_opt") = c10::nullopt,
        py::arg("emit_rs_debug") = false
    );
    m.def("nvfp4_gemm", &nvfp4_gemm);
    m.def("head_dw_spike_add", &head_dw_spike_add);
    m.def("nvfp4_plan_uses_native_fp32", &nvfp4_plan_uses_native_fp32);
    m.def("ce_global_e5m2_dual", &ce_global_e5m2_dual);
    m.def("e5m2_e4m3_gemm", &e5m2_e4m3_gemm);
}
