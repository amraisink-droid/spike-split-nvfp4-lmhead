#include "mxfp8_launch.h"
#include "spike_split_mxfp8_ue8m0.cuh"

#include <cublasLt.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <mutex>
#include <stdexcept>
#include <string>
#include <unordered_map>

namespace p415_mxfp8 {

namespace {

constexpr size_t kLtWsBytes = 32ULL * 1024ULL * 1024ULL;

inline void check_cuda_throw(cudaError_t st, const char* what) {
    if (st != cudaSuccess) {
        throw std::runtime_error(std::string(what) + " failed: " + cudaGetErrorString(st));
    }
}

inline void check_cublas_throw(cublasStatus_t st, const char* what) {
    if (st != CUBLAS_STATUS_SUCCESS) {
        throw std::runtime_error(std::string(what) + " failed: cublasStatus=" + std::to_string(static_cast<int>(st)));
    }
}

struct DevLtCtx {
    cublasLtHandle_t handle = nullptr;
    void* dev_dummy_sf = nullptr;
};

struct StreamLtKey {
    int dev;
    uintptr_t stream_id;
    bool operator==(const StreamLtKey& o) const {
        return dev == o.dev && stream_id == o.stream_id;
    }
};
struct StreamLtKeyHash {
    size_t operator()(const StreamLtKey& k) const {
        return static_cast<size_t>(k.dev) ^ (std::hash<uintptr_t>()(k.stream_id) << 1);
    }
};
struct StreamLtScratch {
    void* workspace = nullptr;
};

static std::mutex g_ctx_mu;
static std::unordered_map<int, DevLtCtx> g_dev_ctxs;
static std::unordered_map<StreamLtKey, StreamLtScratch, StreamLtKeyHash> g_stream_scratches;

static DevLtCtx& get_dev_ctx(int dev_id) {
    std::lock_guard<std::mutex> lk(g_ctx_mu);
    auto it = g_dev_ctxs.find(dev_id);
    if (it != g_dev_ctxs.end()) return it->second;
    DevLtCtx c{};
    check_cublas_throw(cublasLtCreate(&c.handle), "cublasLtCreate(mxfp8)");
    check_cuda_throw(cudaMalloc(&c.dev_dummy_sf, 256), "cudaMalloc(dev_dummy_sf)");
    check_cuda_throw(cudaMemset(c.dev_dummy_sf, 127, 256), "cudaMemset(dev_dummy_sf)");
    auto res = g_dev_ctxs.emplace(dev_id, c);
    return res.first->second;
}

static StreamLtScratch& get_stream_scratch(int dev_id, cudaStream_t stream) {
    std::lock_guard<std::mutex> lk(g_ctx_mu);
    StreamLtKey key{dev_id, reinterpret_cast<uintptr_t>(stream)};
    auto it = g_stream_scratches.find(key);
    if (it != g_stream_scratches.end()) return it->second;
    StreamLtScratch s{};
    check_cuda_throw(cudaMalloc(&s.workspace, kLtWsBytes), "cudaMalloc(mxfp8_lt_workspace)");
    auto res = g_stream_scratches.emplace(key, s);
    return res.first->second;
}

struct Mxfp8PlanKey {
    int dev;
    int64_t m, n, k;
    bool out_fp32;
    bool operator==(const Mxfp8PlanKey& o) const {
        return dev == o.dev && m == o.m && n == o.n && k == o.k && out_fp32 == o.out_fp32;
    }
};
struct Mxfp8PlanHash {
    size_t operator()(const Mxfp8PlanKey& x) const {
        return static_cast<size_t>(x.dev) ^ (std::hash<int64_t>()(x.m) << 3)
             ^ (std::hash<int64_t>()(x.n) << 15) ^ (std::hash<int64_t>()(x.k) << 29)
             ^ (x.out_fp32 ? 1ULL : 0ULL);
    }
};
struct Mxfp8Plan {
    cublasLtMatmulDesc_t desc = nullptr;
    cublasLtMatrixLayout_t layA = nullptr, layB = nullptr, layD = nullptr;
    cublasLtMatmulAlgo_t algo{};
    bool native_fp32_ok = false;
};
static thread_local std::unordered_map<Mxfp8PlanKey, Mxfp8Plan, Mxfp8PlanHash> tl_mxfp8_plans;

static Mxfp8Plan& get_mxfp8_plan(
    DevLtCtx& dctx, int dev_id, int64_t M, int64_t N, int64_t K, bool want_fp32,
    const void* b_sf_ptr, const void* a_sf_ptr
) {
    Mxfp8PlanKey key{dev_id, M, N, K, want_fp32};
    auto it = tl_mxfp8_plans.find(key);
    if (it != tl_mxfp8_plans.end()) return it->second;

    auto destroy_partial = [](Mxfp8Plan& pl) {
        if (pl.layA) cublasLtMatrixLayoutDestroy(pl.layA);
        if (pl.layB) cublasLtMatrixLayoutDestroy(pl.layB);
        if (pl.layD) cublasLtMatrixLayoutDestroy(pl.layD);
        if (pl.desc) cublasLtMatmulDescDestroy(pl.desc);
        pl = Mxfp8Plan{};
    };

    auto try_build = [&](cudaDataType_t out_dt, Mxfp8Plan& pl) -> bool {
        cublasLtMatmulPreference_t pref = nullptr;
        auto cleanup = [&]() {
            if (pref) cublasLtMatmulPreferenceDestroy(pref);
            destroy_partial(pl);
        };
        if (cublasLtMatmulDescCreate(&pl.desc, CUBLAS_COMPUTE_32F, CUDA_R_32F) != CUBLAS_STATUS_SUCCESS) {
            cleanup(); return false;
        }
        cublasOperation_t opT = CUBLAS_OP_T, opN = CUBLAS_OP_N;
        cublasLtPointerMode_t pmode = CUBLASLT_POINTER_MODE_HOST;
        cublasLtMatmulMatrixScale_t smode = CUBLASLT_MATMUL_MATRIX_SCALE_VEC32_UE8M0;
        bool ok = true;
        ok = ok && (cublasLtMatmulDescSetAttribute(pl.desc, CUBLASLT_MATMUL_DESC_TRANSA, &opT, sizeof(opT)) == CUBLAS_STATUS_SUCCESS);
        ok = ok && (cublasLtMatmulDescSetAttribute(pl.desc, CUBLASLT_MATMUL_DESC_TRANSB, &opN, sizeof(opN)) == CUBLAS_STATUS_SUCCESS);
        ok = ok && (cublasLtMatmulDescSetAttribute(pl.desc, CUBLASLT_MATMUL_DESC_POINTER_MODE, &pmode, sizeof(pmode)) == CUBLAS_STATUS_SUCCESS);
        ok = ok && (cublasLtMatmulDescSetAttribute(pl.desc, CUBLASLT_MATMUL_DESC_A_SCALE_MODE, &smode, sizeof(smode)) == CUBLAS_STATUS_SUCCESS);
        ok = ok && (cublasLtMatmulDescSetAttribute(pl.desc, CUBLASLT_MATMUL_DESC_B_SCALE_MODE, &smode, sizeof(smode)) == CUBLAS_STATUS_SUCCESS);
        if (b_sf_ptr != nullptr) {
            ok = ok && (cublasLtMatmulDescSetAttribute(pl.desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &b_sf_ptr, sizeof(b_sf_ptr)) == CUBLAS_STATUS_SUCCESS);
        }
        if (a_sf_ptr != nullptr) {
            ok = ok && (cublasLtMatmulDescSetAttribute(pl.desc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &a_sf_ptr, sizeof(a_sf_ptr)) == CUBLAS_STATUS_SUCCESS);
        }
        // Col-major swap: col-A = row-B [N, K], col-B = row-A [M, K], col-D = row-D [M, N]
        ok = ok && (cublasLtMatrixLayoutCreate(&pl.layA, CUDA_R_8F_E4M3, K, N, K) == CUBLAS_STATUS_SUCCESS);
        ok = ok && (cublasLtMatrixLayoutCreate(&pl.layB, CUDA_R_8F_E4M3, K, M, K) == CUBLAS_STATUS_SUCCESS);
        ok = ok && (cublasLtMatrixLayoutCreate(&pl.layD, out_dt, N, M, N) == CUBLAS_STATUS_SUCCESS);
        ok = ok && (cublasLtMatmulPreferenceCreate(&pref) == CUBLAS_STATUS_SUCCESS);
        size_t ws = kLtWsBytes;
        ok = ok && (cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws, sizeof(ws)) == CUBLAS_STATUS_SUCCESS);
        if (!ok) {
            cleanup(); return false;
        }
        cublasLtMatmulHeuristicResult_t heur{};
        int cnt = 0;
        cublasStatus_t hs = cublasLtMatmulAlgoGetHeuristic(
            dctx.handle, pl.desc, pl.layA, pl.layB, pl.layD, pl.layD, pref, 1, &heur, &cnt
        );
        cublasLtMatmulPreferenceDestroy(pref);
        pref = nullptr;
        if (hs == CUBLAS_STATUS_SUCCESS && cnt > 0 && heur.state == CUBLAS_STATUS_SUCCESS && heur.workspaceSize <= kLtWsBytes) {
            pl.algo = heur.algo;
            return true;
        }
        destroy_partial(pl);
        return false;
    };

    Mxfp8Plan pl{};
    if (want_fp32 && try_build(CUDA_R_32F, pl)) {
        pl.native_fp32_ok = true;
    } else {
        if (!try_build(CUDA_R_16BF, pl)) {
            throw std::runtime_error("p415_mxfp8 cuBLASLt VEC32_UE8M0 heuristic failed for both FP32 and BF16!");
        }
        pl.native_fp32_ok = false;
    }
    auto res = tl_mxfp8_plans.emplace(key, pl);
    return res.first->second;
}

}  // namespace

cudaError_t launch_ce_spike_split_dual_mxfp8(
    const void* logits_bf, const int32_t* targets,
    float* row_loss, float* row_dlog_a, float* py_out, int32_t* top1_idx, float* top1_val,
    float* row_s_out, float* shift_out,
    void* q_e4, void* q_sf, void* qt_e4, void* qt_sf,
    double* q_sum_r_f64, double* q_sum_c_f64,
    int N_c, int V, cudaStream_t stream
) {
    if (N_c <= 0 || V <= 0) return cudaSuccess;
    mxfp8_ce_row_stats_kernel<<<N_c, 256, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(logits_bf), targets,
        row_loss, row_dlog_a, py_out, top1_idx, top1_val, row_s_out, shift_out,
        N_c, V, 384.0f
    );
    if (q_sum_r_f64 != nullptr) {
        cudaError_t mst = cudaMemsetAsync(q_sum_r_f64, 0, static_cast<size_t>(N_c) * sizeof(double), stream);
        if (mst != cudaSuccess) return mst;
    }
    if (q_sum_c_f64 != nullptr) {
        cudaError_t mst = cudaMemsetAsync(q_sum_c_f64, 0, static_cast<size_t>(N_c) * sizeof(double), stream);
        if (mst != cudaSuccess) return mst;
    }
    dim3 g2(V / 64, N_c / 64);
    mxfp8_ce_dual_64x64_kernel<<<g2, 128, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(logits_bf), targets, top1_idx, shift_out,
        static_cast<uint8_t*>(q_e4), static_cast<uint8_t*>(q_sf),
        static_cast<uint8_t*>(qt_e4), static_cast<uint8_t*>(qt_sf),
        q_sum_r_f64, q_sum_c_f64, N_c, V
    );
    return cudaGetLastError();
}

cudaError_t launch_quant_t_mxfp8(
    const void* x_bf, void* xt_e4, void* xt_sf,
    int M, int K, cudaStream_t stream
) {
    if (M <= 0 || K <= 0) return cudaSuccess;
    dim3 g(K / 64, M / 64);
    mxfp8_quant_t_64x64_kernel<<<g, 128, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(x_bf),
        static_cast<uint8_t*>(xt_e4),
        static_cast<uint8_t*>(xt_sf),
        M, K
    );
    return cudaGetLastError();
}

cudaError_t launch_head_dh_and_hscale_mxfp8(
    const float* dh_tail_f32, const void* dh_tail_bf, const void* h_bf, const void* W_bf,
    const int32_t* targets, const float* py_val,
    const int32_t* top1_idx, const float* top1_val, const float* row_s,
    const double* q_sum_r_f64, const double* q_sum_c_f64,
    void* dh_out, void* h_scaled_bf,
    float* rs_r_out, float* rs_c_out,
    int N_c, int D, int V, float inv_N, cudaStream_t stream
) {
    if (N_c <= 0 || D <= 0) return cudaSuccess;
    if ((D & 7) != 0) return cudaErrorInvalidValue;
    int blk = ((D + 7) / 8 + 31) & ~31;
    if (blk < 32) blk = 32;
    if (blk > 256) blk = 256;
    mxfp8_head_dh_and_hscale_kernel<<<N_c, blk, 0, stream>>>(
        dh_tail_f32,
        static_cast<const __nv_bfloat16*>(dh_tail_bf),
        static_cast<const __nv_bfloat16*>(h_bf),
        static_cast<const __nv_bfloat16*>(W_bf),
        targets, py_val, top1_idx, top1_val, row_s,
        q_sum_r_f64, q_sum_c_f64,
        static_cast<__nv_bfloat16*>(dh_out),
        static_cast<__nv_bfloat16*>(h_scaled_bf),
        rs_r_out, rs_c_out, N_c, D, V, inv_N
    );
    return cudaGetLastError();
}

bool query_mxfp8_plan_native_fp32(int64_t M, int64_t N, int64_t K, int dev_id) {
    DevLtCtx& dctx = get_dev_ctx(dev_id);
    Mxfp8Plan& pl = get_mxfp8_plan(dctx, dev_id, M, N, K, true, dctx.dev_dummy_sf, dctx.dev_dummy_sf);
    return pl.native_fp32_ok;
}

cudaError_t launch_cublaslt_mxfp8_gemm(
    const void* a_e4, const void* a_sf,
    const void* b_e4, const void* b_sf,
    float host_alpha, void* d_out, bool out_fp32, float host_beta,
    void* bf16_scratch_opt,
    int64_t M, int64_t N, int64_t K, int dev_id, cudaStream_t stream
) {
    if (host_beta != 0.0f && host_beta != 1.0f) return cudaErrorInvalidValue;
    DevLtCtx& dctx = get_dev_ctx(dev_id);
    StreamLtScratch& sctx = get_stream_scratch(dev_id, stream);
    Mxfp8Plan& pl = get_mxfp8_plan(dctx, dev_id, M, N, K, out_fp32, b_sf, a_sf);
    check_cublas_throw(cublasLtMatmulDescSetAttribute(pl.desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &b_sf, sizeof(b_sf)), "mxfp8 set A_SCALE");
    check_cublas_throw(cublasLtMatmulDescSetAttribute(pl.desc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &a_sf, sizeof(a_sf)), "mxfp8 set B_SCALE");

    if (!out_fp32 || pl.native_fp32_ok) {
        if (host_beta == 0.0f) {
            const size_t nbytes = static_cast<size_t>(M) * static_cast<size_t>(N) * (out_fp32 ? sizeof(float) : 2ULL);
            cudaError_t mst = cudaMemsetAsync(d_out, 0, nbytes, stream);
            if (mst != cudaSuccess) return mst;
        }
        cublasStatus_t cst = cublasLtMatmul(
            dctx.handle, pl.desc, &host_alpha,
            b_e4, pl.layA, a_e4, pl.layB,
            &host_beta, d_out, pl.layD,
            d_out, pl.layD,
            &pl.algo, sctx.workspace, kLtWsBytes, stream
        );
        if (cst != CUBLAS_STATUS_SUCCESS) return cudaErrorUnknown;
        return cudaGetLastError();
    }

    if (bf16_scratch_opt == nullptr) return cudaErrorInvalidValue;
    cudaError_t mst_s = cudaMemsetAsync(bf16_scratch_opt, 0, static_cast<size_t>(M) * static_cast<size_t>(N) * 2ULL, stream);
    if (mst_s != cudaSuccess) return mst_s;
    const float one = 1.0f, zero = 0.0f;
    cublasStatus_t cst = cublasLtMatmul(
        dctx.handle, pl.desc, &one,
        b_e4, pl.layA, a_e4, pl.layB,
        &zero, bf16_scratch_opt, pl.layD,
        bf16_scratch_opt, pl.layD,
        &pl.algo, sctx.workspace, kLtWsBytes, stream
    );
    if (cst != CUBLAS_STATUS_SUCCESS) return cudaErrorUnknown;
    const int64_t n_elems = M * N;
    const int64_t n_vec8 = n_elems >> 3;
    const int blocks = static_cast<int>((n_vec8 + 255) / 256);
    mxfp8_bf16_scale_accum_f32_kernel<<<blocks, 256, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(bf16_scratch_opt),
        static_cast<float*>(d_out),
        n_elems, host_alpha, (host_beta == 1.0f)
    );
    return cudaGetLastError();
}

cudaError_t launch_head_dw_spike_add_mxfp8(
    const void* h_bf, const int32_t* targets, const float* py_val,
    const int32_t* top1_idx, const float* top1_val,
    float* dW_f32, int N_c, int D, int V, float inv_N, cudaStream_t stream
) {
    if (N_c <= 0 || D <= 0) return cudaSuccess;
    mxfp8_head_dw_spike_add_kernel<<<N_c, 256, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(h_bf), targets, py_val, top1_idx, top1_val,
        dW_f32, N_c, D, V, inv_N
    );
    return cudaGetLastError();
}

}  // namespace p415_mxfp8
