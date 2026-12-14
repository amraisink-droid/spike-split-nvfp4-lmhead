#include "launch.h"
#include "spike_split_nvfp4.cuh"

#include <cublasLt.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <mutex>
#include <stdexcept>
#include <string>
#include <unordered_map>

namespace p415 {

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

// Read-only per-device cuBLASLt handle + constant beta scalars (safe to share across streams)
struct DevLtCtx {
    cublasLtHandle_t handle = nullptr;
    float* dev_beta_zero = nullptr;
    float* dev_beta_one = nullptr;
};

// Mutable per-(device, stream) workspace & alpha scratch (eliminates multi-stream race!)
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
    float* dev_alpha_scratch = nullptr;
    unsigned long long* dev_rng_ticket = nullptr;
};

static std::mutex g_ctx_mu;
static std::unordered_map<int, DevLtCtx> g_dev_ctxs;
static std::unordered_map<StreamLtKey, StreamLtScratch, StreamLtKeyHash> g_stream_scratches;

static DevLtCtx& get_dev_ctx(int dev_id) {
    std::lock_guard<std::mutex> lk(g_ctx_mu);
    auto it = g_dev_ctxs.find(dev_id);
    if (it != g_dev_ctxs.end()) return it->second;
    DevLtCtx c{};
    check_cublas_throw(cublasLtCreate(&c.handle), "cublasLtCreate");
    check_cuda_throw(cudaMalloc(&c.dev_beta_zero, sizeof(float)), "cudaMalloc(dev_beta_zero)");
    check_cuda_throw(cudaMalloc(&c.dev_beta_one, sizeof(float)), "cudaMalloc(dev_beta_one)");
    const float z = 0.0f, o = 1.0f;
    check_cuda_throw(cudaMemcpy(c.dev_beta_zero, &z, sizeof(float), cudaMemcpyHostToDevice), "cudaMemcpy(beta0)");
    check_cuda_throw(cudaMemcpy(c.dev_beta_one, &o, sizeof(float), cudaMemcpyHostToDevice), "cudaMemcpy(beta1)");
    auto res = g_dev_ctxs.emplace(dev_id, c);
    return res.first->second;
}

static StreamLtScratch& get_stream_scratch(int dev_id, cudaStream_t stream) {
    std::lock_guard<std::mutex> lk(g_ctx_mu);
    StreamLtKey key{dev_id, reinterpret_cast<uintptr_t>(stream)};
    auto it = g_stream_scratches.find(key);
    if (it != g_stream_scratches.end()) return it->second;
    StreamLtScratch s{};
    check_cuda_throw(cudaMalloc(&s.workspace, kLtWsBytes), "cudaMalloc(lt_workspace)");
    check_cuda_throw(cudaMalloc(&s.dev_alpha_scratch, sizeof(float)), "cudaMalloc(dev_alpha_scratch)");
    check_cuda_throw(cudaMalloc(&s.dev_rng_ticket, sizeof(unsigned long long)), "cudaMalloc(dev_rng_ticket)");
    auto res = g_stream_scratches.emplace(key, s);
    return res.first->second;
}

struct Nvfp4PlanKey {
    int dev;
    int64_t m, n, k;
    bool out_fp32;
    bool operator==(const Nvfp4PlanKey& o) const {
        return dev == o.dev && m == o.m && n == o.n && k == o.k && out_fp32 == o.out_fp32;
    }
};
struct Nvfp4PlanHash {
    size_t operator()(const Nvfp4PlanKey& x) const {
        return static_cast<size_t>(x.dev) ^ (std::hash<int64_t>()(x.m) << 3)
             ^ (std::hash<int64_t>()(x.n) << 15) ^ (std::hash<int64_t>()(x.k) << 29)
             ^ (x.out_fp32 ? 1ULL : 0ULL);
    }
};
struct Nvfp4Plan {
    cublasLtMatmulDesc_t desc = nullptr;
    cublasLtMatrixLayout_t layA = nullptr, layB = nullptr, layD = nullptr;
    cublasLtMatmulAlgo_t algo{};
    bool native_fp32_ok = false;
};
static thread_local std::unordered_map<Nvfp4PlanKey, Nvfp4Plan, Nvfp4PlanHash> tl_nvfp4_plans;

static Nvfp4Plan& get_nvfp4_plan(
    DevLtCtx& dctx, int dev_id, int64_t M, int64_t N, int64_t K, bool want_fp32,
    const void* b_sf_ptr, const void* a_sf_ptr
) {
    Nvfp4PlanKey key{dev_id, M, N, K, want_fp32};
    auto it = tl_nvfp4_plans.find(key);
    if (it != tl_nvfp4_plans.end()) return it->second;

    auto destroy_partial = [](Nvfp4Plan& pl) {
        if (pl.layA) cublasLtMatrixLayoutDestroy(pl.layA);
        if (pl.layB) cublasLtMatrixLayoutDestroy(pl.layB);
        if (pl.layD) cublasLtMatrixLayoutDestroy(pl.layD);
        if (pl.desc) cublasLtMatmulDescDestroy(pl.desc);
        pl = Nvfp4Plan{};
    };

    auto try_build = [&](cudaDataType_t out_dt, Nvfp4Plan& pl) -> bool {
        cublasLtMatmulPreference_t pref = nullptr;
        auto cleanup = [&]() {
            if (pref) cublasLtMatmulPreferenceDestroy(pref);
            destroy_partial(pl);
        };
        if (cublasLtMatmulDescCreate(&pl.desc, CUBLAS_COMPUTE_32F, CUDA_R_32F) != CUBLAS_STATUS_SUCCESS) {
            cleanup(); return false;
        }
        cublasOperation_t opT = CUBLAS_OP_T, opN = CUBLAS_OP_N;
        cublasLtPointerMode_t pmode = CUBLASLT_POINTER_MODE_DEVICE;
        cublasLtMatmulMatrixScale_t smode = CUBLASLT_MATMUL_MATRIX_SCALE_VEC16_UE4M3;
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
        ok = ok && (cublasLtMatrixLayoutCreate(&pl.layA, CUDA_R_4F_E2M1, K, N, K) == CUBLAS_STATUS_SUCCESS);
        ok = ok && (cublasLtMatrixLayoutCreate(&pl.layB, CUDA_R_4F_E2M1, K, M, K) == CUBLAS_STATUS_SUCCESS);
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

    Nvfp4Plan pl{};
    if (want_fp32 && try_build(CUDA_R_32F, pl)) {
        pl.native_fp32_ok = true;
    } else {
        if (!try_build(CUDA_R_16BF, pl)) {
            throw std::runtime_error("p415 cuBLASLt NVFP4 heuristic failed for both FP32 and BF16!");
        }
        pl.native_fp32_ok = false;
    }
    auto res = tl_nvfp4_plans.emplace(key, pl);
    return res.first->second;
}

// Lock-free cached plan for E5M2 x E4M3 (modded-nanoGPT fair ablation baseline!)
struct E5PlanKey {
    int dev;
    int64_t m, n, k;
    bool out_fp32;
    bool operator==(const E5PlanKey& o) const {
        return dev == o.dev && m == o.m && n == o.n && k == o.k && out_fp32 == o.out_fp32;
    }
};
struct E5PlanHash {
    size_t operator()(const E5PlanKey& x) const {
        return static_cast<size_t>(x.dev) ^ (std::hash<int64_t>()(x.m) << 5)
             ^ (std::hash<int64_t>()(x.n) << 19) ^ (std::hash<int64_t>()(x.k) << 33)
             ^ (x.out_fp32 ? 1ULL : 0ULL);
    }
};
struct E5Plan {
    cublasLtMatmulDesc_t desc = nullptr;
    cublasLtMatrixLayout_t layA = nullptr, layB = nullptr, layD = nullptr;
    cublasLtMatmulAlgo_t algo{};
};
static thread_local std::unordered_map<E5PlanKey, E5Plan, E5PlanHash> tl_e5_plans;

static E5Plan& get_e5_plan(
    DevLtCtx& dctx, int dev_id, int64_t M, int64_t N, int64_t K, bool out_fp32,
    const void* sb_ptr, const void* sa_ptr
) {
    E5PlanKey key{dev_id, M, N, K, out_fp32};
    auto it = tl_e5_plans.find(key);
    if (it != tl_e5_plans.end()) return it->second;

    E5Plan pl{};
    check_cublas_throw(cublasLtMatmulDescCreate(&pl.desc, CUBLAS_COMPUTE_32F, CUDA_R_32F), "e5 desc");
    cublasOperation_t opT = CUBLAS_OP_T, opN = CUBLAS_OP_N;
    check_cublas_throw(cublasLtMatmulDescSetAttribute(pl.desc, CUBLASLT_MATMUL_DESC_TRANSA, &opT, sizeof(opT)), "e5 transA");
    check_cublas_throw(cublasLtMatmulDescSetAttribute(pl.desc, CUBLASLT_MATMUL_DESC_TRANSB, &opN, sizeof(opN)), "e5 transB");
    check_cublas_throw(cublasLtMatmulDescSetAttribute(pl.desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &sb_ptr, sizeof(sb_ptr)), "e5 sA");
    check_cublas_throw(cublasLtMatmulDescSetAttribute(pl.desc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &sa_ptr, sizeof(sa_ptr)), "e5 sB");
    // Note col-major swap: col-A = row-B (E4M3 [N, K]), col-B = row-A (E5M2 [M, K])!
    check_cublas_throw(cublasLtMatrixLayoutCreate(&pl.layA, CUDA_R_8F_E4M3, K, N, K), "e5 layA");
    check_cublas_throw(cublasLtMatrixLayoutCreate(&pl.layB, CUDA_R_8F_E5M2, K, M, K), "e5 layB");
    check_cublas_throw(cublasLtMatrixLayoutCreate(&pl.layD, out_fp32 ? CUDA_R_32F : CUDA_R_16BF, N, M, N), "e5 layD");

    cublasLtMatmulPreference_t pref = nullptr;
    check_cublas_throw(cublasLtMatmulPreferenceCreate(&pref), "e5 pref");
    size_t ws = kLtWsBytes;
    check_cublas_throw(cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws, sizeof(ws)), "e5 pref ws");
    cublasLtMatmulHeuristicResult_t heur{};
    int cnt = 0;
    cublasStatus_t hs = cublasLtMatmulAlgoGetHeuristic(dctx.handle, pl.desc, pl.layA, pl.layB, pl.layD, pl.layD, pref, 1, &heur, &cnt);
    cublasLtMatmulPreferenceDestroy(pref);
    if (hs != CUBLAS_STATUS_SUCCESS || cnt <= 0 || heur.state != CUBLAS_STATUS_SUCCESS || heur.workspaceSize > kLtWsBytes) {
        cublasLtMatrixLayoutDestroy(pl.layA);
        cublasLtMatrixLayoutDestroy(pl.layB);
        cublasLtMatrixLayoutDestroy(pl.layD);
        cublasLtMatmulDescDestroy(pl.desc);
        throw std::runtime_error("p415 cuBLASLt E5M2xE4M3 heuristic failed!");
    }
    pl.algo = heur.algo;
    auto res = tl_e5_plans.emplace(key, pl);
    return res.first->second;
}

}  // namespace

cudaError_t launch_ce_spike_split_dual_nvfp4(
    const void* logits_bf, const int32_t* targets,
    float* row_loss, float* row_dlog_a, float* py_out, int32_t* top1_idx, float* top1_val,
    float* row_s_out, float* shift_out,
    void* q_u8, void* q_sf, void* qt_u8, void* qt_sf,
    uint64_t* q_sum_r_u64, uint64_t* q_sum_c_u64,
    uint64_t* rng_counter_dev,
    int N_c, int V, bool use_sr, bool apply_h16, uint64_t rng_seed,
    int dev_id, cudaStream_t stream
) {
    if (N_c <= 0 || V <= 0) return cudaSuccess;
    auto* cnt_ptr = reinterpret_cast<unsigned long long*>(rng_counter_dev);
    unsigned long long* ticket_ptr = nullptr;
    if (cnt_ptr != nullptr && use_sr) {
        ticket_ptr = get_stream_scratch(dev_id, stream).dev_rng_ticket;
    }
    p415_ce_row_stats_cmax_kernel<<<N_c, 256, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(logits_bf), targets,
        row_loss, row_dlog_a, py_out, top1_idx, top1_val, row_s_out, shift_out,
        cnt_ptr, ticket_ptr, N_c, V, 2048.0f
    );
    if (q_sum_r_u64 != nullptr && !apply_h16) {
        cudaError_t mst = cudaMemsetAsync(q_sum_r_u64, 0, static_cast<size_t>(N_c) * sizeof(uint64_t), stream);
        if (mst != cudaSuccess) return mst;
    }
    if (q_sum_c_u64 != nullptr && !apply_h16) {
        cudaError_t mst = cudaMemsetAsync(q_sum_c_u64, 0, static_cast<size_t>(N_c) * sizeof(uint64_t), stream);
        if (mst != cudaSuccess) return mst;
    }
    dim3 g2(V / 64, N_c / 64);
    auto* qsr_ptr = reinterpret_cast<unsigned long long*>(apply_h16 ? nullptr : q_sum_r_u64);
    auto* qsc_ptr = reinterpret_cast<unsigned long long*>(apply_h16 ? nullptr : q_sum_c_u64);
    if (use_sr && !apply_h16) {
        p415_ce_dual_nvfp4_64x64_kernel<true, false><<<g2, 256, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(logits_bf), targets, top1_idx, shift_out,
            static_cast<uint32_t*>(q_u8), static_cast<uint8_t*>(q_sf),
            static_cast<uint32_t*>(qt_u8), static_cast<uint8_t*>(qt_sf),
            qsr_ptr, qsc_ptr, ticket_ptr, N_c, V, rng_seed
        );
    } else if (use_sr && apply_h16) {
        p415_ce_dual_nvfp4_64x64_kernel<true, true><<<g2, 256, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(logits_bf), targets, top1_idx, shift_out,
            static_cast<uint32_t*>(q_u8), static_cast<uint8_t*>(q_sf),
            static_cast<uint32_t*>(qt_u8), static_cast<uint8_t*>(qt_sf),
            nullptr, nullptr, ticket_ptr, N_c, V, rng_seed
        );
    } else if (!use_sr && !apply_h16) {
        p415_ce_dual_nvfp4_64x64_kernel<false, false><<<g2, 256, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(logits_bf), targets, top1_idx, shift_out,
            static_cast<uint32_t*>(q_u8), static_cast<uint8_t*>(q_sf),
            static_cast<uint32_t*>(qt_u8), static_cast<uint8_t*>(qt_sf),
            qsr_ptr, qsc_ptr, nullptr, N_c, V, 0ULL
        );
    } else {
        p415_ce_dual_nvfp4_64x64_kernel<false, true><<<g2, 256, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(logits_bf), targets, top1_idx, shift_out,
            static_cast<uint32_t*>(q_u8), static_cast<uint8_t*>(q_sf),
            static_cast<uint32_t*>(qt_u8), static_cast<uint8_t*>(qt_sf),
            nullptr, nullptr, nullptr, N_c, V, 0ULL
        );
    }
    return cudaGetLastError();
}

cudaError_t launch_quant_t_nvfp4(
    const void* x_bf, const float* g_scale_dev,
    void* xt_u8, void* xt_sf,
    int M, int K, bool apply_h16, cudaStream_t stream
) {
    if (M <= 0 || K <= 0) return cudaSuccess;
    dim3 g(K / 64, M / 64);
    if (apply_h16) {
        p415_quant_t_nvfp4_64x64_kernel<true><<<g, 256, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(x_bf), g_scale_dev,
            static_cast<uint32_t*>(xt_u8), static_cast<uint8_t*>(xt_sf), M, K
        );
    } else {
        p415_quant_t_nvfp4_64x64_kernel<false><<<g, 256, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(x_bf), g_scale_dev,
            static_cast<uint32_t*>(xt_u8), static_cast<uint8_t*>(xt_sf), M, K
        );
    }
    return cudaGetLastError();
}

cudaError_t launch_nvfp4_t_residual_bf16(
    const void* W_bf, const void* wt_u8, const void* wt_sf, const float* g_scale0_dev,
    void* W_res_bf, float* gw1_out,
    int M, int K, cudaStream_t stream
) {
    if (M <= 0 || K <= 0) return cudaSuccess;
    if (gw1_out != nullptr) {
        cudaError_t mst = cudaMemsetAsync(gw1_out, 0, sizeof(float), stream);
        if (mst != cudaSuccess) return mst;
    }
    dim3 g(K / 64, M / 64);
    p415_nvfp4_t_residual_bf16_kernel<<<g, 256, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(W_bf),
        static_cast<const uint32_t*>(wt_u8),
        static_cast<const uint8_t*>(wt_sf),
        g_scale0_dev,
        static_cast<__nv_bfloat16*>(W_res_bf),
        gw1_out,
        M, K
    );
    return cudaGetLastError();
}

cudaError_t launch_head_dh_and_hscale_nvfp4(
    const void* dh_tail_bf, const void* h_bf, const void* W_bf,
    const int32_t* targets, const float* py_val,
    const int32_t* top1_idx, const float* top1_val, const float* row_s,
    const uint64_t* q_sum_r_u64, const uint64_t* q_sum_c_u64,
    void* dh_out, void* h_scaled_bf, float* ghs_out,
    float* rs_r_out, float* rs_c_out,
    int N_c, int D, int V, float inv_N, float q_sum_inv_unit, cudaStream_t stream
) {
    if (N_c <= 0 || D <= 0) return cudaSuccess;
    if ((D & 7) != 0) return cudaErrorInvalidValue;
    if (ghs_out != nullptr && h_scaled_bf != nullptr) {
        cudaError_t mst = cudaMemsetAsync(ghs_out, 0, sizeof(float), stream);
        if (mst != cudaSuccess) return mst;
    }
    int blk = ((D + 7) / 8 + 31) & ~31;
    if (blk < 32) blk = 32;
    if (blk > 256) blk = 256;
    p415_head_dh_and_hscale_nvfp4_kernel<<<N_c, blk, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(dh_tail_bf),
        static_cast<const __nv_bfloat16*>(h_bf),
        static_cast<const __nv_bfloat16*>(W_bf),
        targets, py_val, top1_idx, top1_val, row_s,
        reinterpret_cast<const unsigned long long*>(q_sum_r_u64),
        reinterpret_cast<const unsigned long long*>(q_sum_c_u64),
        static_cast<__nv_bfloat16*>(dh_out),
        static_cast<__nv_bfloat16*>(h_scaled_bf),
        ghs_out, rs_r_out, rs_c_out, N_c, D, V, inv_N, q_sum_inv_unit
    );
    return cudaGetLastError();
}

bool query_nvfp4_plan_native_fp32(int64_t M, int64_t N, int64_t K, int dev_id) {
    DevLtCtx& dctx = get_dev_ctx(dev_id);
    // cuBLASLt VEC16_UE4M3 heuristic requires non-null 16B-aligned device scale pointers!
    const void* dummy_dev = static_cast<const void*>(dctx.dev_beta_zero);
    Nvfp4Plan& pl = get_nvfp4_plan(dctx, dev_id, M, N, K, true, dummy_dev, dummy_dev);
    return pl.native_fp32_ok;
}

cudaError_t launch_cublaslt_nvfp4_gemm(
    const void* a_u8, const void* a_sf,
    const void* b_u8, const void* b_sf,
    const float* alpha_dev, float host_mult,
    void* d_out, bool out_fp32, float beta,
    void* bf16_scratch_opt,
    int64_t M, int64_t N, int64_t K, int dev_id, cudaStream_t stream
) {
    if (beta != 0.0f && beta != 1.0f) return cudaErrorInvalidValue;
    DevLtCtx& dctx = get_dev_ctx(dev_id);
    StreamLtScratch& sctx = get_stream_scratch(dev_id, stream);
    Nvfp4Plan& pl = get_nvfp4_plan(dctx, dev_id, M, N, K, out_fp32, b_sf, a_sf);
    check_cublas_throw(cublasLtMatmulDescSetAttribute(pl.desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &b_sf, sizeof(b_sf)), "nvfp4 set A_SCALE");
    check_cublas_throw(cublasLtMatmulDescSetAttribute(pl.desc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &a_sf, sizeof(a_sf)), "nvfp4 set B_SCALE");

    if (!out_fp32 || pl.native_fp32_ok) {
        const float* al_ptr = alpha_dev;
        if (fabsf(host_mult - 1.0f) > 1e-7f) {
            p415_scale_dev_scalar_kernel<<<1, 1, 0, stream>>>(alpha_dev, host_mult, sctx.dev_alpha_scratch);
            al_ptr = sctx.dev_alpha_scratch;
        }
        // In DEVICE pointer mode cuBLASLt may read C even when *beta==0; zero d_out when beta==0 to prevent 0*NaN!
        if (beta == 0.0f) {
            const size_t nbytes = static_cast<size_t>(M) * static_cast<size_t>(N) * (out_fp32 ? sizeof(float) : 2ULL);
            cudaError_t mst = cudaMemsetAsync(d_out, 0, nbytes, stream);
            if (mst != cudaSuccess) return mst;
        }
        const float* bt_ptr = (beta == 1.0f) ? dctx.dev_beta_one : dctx.dev_beta_zero;
        cublasStatus_t cst = cublasLtMatmul(
            dctx.handle, pl.desc, al_ptr,
            b_u8, pl.layA, a_u8, pl.layB,
            bt_ptr, d_out, pl.layD,
            d_out, pl.layD,
            &pl.algo, sctx.workspace, kLtWsBytes, stream
        );
        if (cst != CUBLAS_STATUS_SUCCESS) return cudaErrorUnknown;
        return cudaGetLastError();
    }

    // Fallback when cuBLASLt NVFP4 requires BF16 output: run unscaled (alpha = alpha_dev) into
    // per-stream BF16 scratch, then accumulate into FP32 d_out with host_mult (note BF16 mantissa truncation applies).
    if (bf16_scratch_opt == nullptr) return cudaErrorInvalidValue;
    cudaError_t mst_s = cudaMemsetAsync(bf16_scratch_opt, 0, static_cast<size_t>(M) * static_cast<size_t>(N) * 2ULL, stream);
    if (mst_s != cudaSuccess) return mst_s;
    cublasStatus_t cst = cublasLtMatmul(
        dctx.handle, pl.desc, alpha_dev,
        b_u8, pl.layA, a_u8, pl.layB,
        dctx.dev_beta_zero, bf16_scratch_opt, pl.layD,
        bf16_scratch_opt, pl.layD,
        &pl.algo, sctx.workspace, kLtWsBytes, stream
    );
    if (cst != CUBLAS_STATUS_SUCCESS) return cudaErrorUnknown;
    const int64_t n_elems = M * N;
    const int64_t n_vec8 = n_elems >> 3;
    const int grid = static_cast<int>((n_vec8 + 255) / 256);
    p415_bf16_scale_accum_f32_kernel<<<grid, 256, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(bf16_scratch_opt),
        static_cast<float*>(d_out), n_elems, host_mult, (beta == 1.0f)
    );
    return cudaGetLastError();
}

cudaError_t launch_ce_global_e5m2_dual(
    const void* logits_bf, const int32_t* targets,
    float* row_loss, float* row_lse,
    void* g_e5, void* g_e5_t,
    int N_c, int V, float grad_scale, cudaStream_t stream
) {
    if (N_c <= 0 || V <= 0) return cudaSuccess;
    p415_ce_lse_only_kernel<<<N_c, 256, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(logits_bf), targets, row_loss, row_lse, N_c, V
    );
    dim3 g2((V + 63) / 64, (N_c + 127) / 128);
    p415_ce_global_e5m2_dual_128x64_kernel<<<g2, 256, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(logits_bf), targets, row_lse,
        static_cast<uint8_t*>(g_e5), static_cast<uint8_t*>(g_e5_t),
        N_c, V, grad_scale
    );
    return cudaGetLastError();
}

cudaError_t launch_cublaslt_e5m2_e4m3_gemm(
    const void* a_e5, const void* b_e4,
    const float* sa_dev, const float* sb_dev,
    void* d_out, bool out_fp32, float beta,
    int64_t M, int64_t N, int64_t K, int dev_id, cudaStream_t stream
) {
    DevLtCtx& dctx = get_dev_ctx(dev_id);
    StreamLtScratch& sctx = get_stream_scratch(dev_id, stream);
    E5Plan& pl = get_e5_plan(dctx, dev_id, M, N, K, out_fp32, sb_dev, sa_dev);
    check_cublas_throw(cublasLtMatmulDescSetAttribute(pl.desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &sb_dev, sizeof(sb_dev)), "e5 set sA");
    check_cublas_throw(cublasLtMatmulDescSetAttribute(pl.desc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &sa_dev, sizeof(sa_dev)), "e5 set sB");
    float h_alpha = 1.0f, h_beta = beta;
    cublasStatus_t cst = cublasLtMatmul(
        dctx.handle, pl.desc, &h_alpha,
        b_e4, pl.layA, a_e5, pl.layB,
        &h_beta, (beta != 0.0f) ? d_out : nullptr, pl.layD,
        d_out, pl.layD,
        &pl.algo, sctx.workspace, kLtWsBytes, stream
    );
    if (cst != CUBLAS_STATUS_SUCCESS) return cudaErrorUnknown;
    return cudaGetLastError();
}


cudaError_t launch_head_dw_spike_add(
    const void* h_bf, const int32_t* targets, const float* py_val,
    const int32_t* top1_idx, const float* top1_val,
    float* dW_f32, int N_c, int D, int V, float inv_N, cudaStream_t stream
) {
    if (N_c <= 0 || D <= 0) return cudaSuccess;
    p415_head_dw_spike_add_kernel<<<N_c, 256, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(h_bf), targets, py_val, top1_idx, top1_val,
        dW_f32, N_c, D, V, inv_N
    );
    return cudaGetLastError();
}

}  // namespace p415
