#pragma once

#include <cuda_runtime.h>
#include <cstdint>

namespace p415 {

cudaError_t launch_ce_spike_split_dual_nvfp4(
    const void* logits_bf, const int32_t* targets,
    float* row_loss, float* row_dlog_a, float* py_out, int32_t* top1_idx, float* top1_val,
    float* row_s_out, float* shift_out,
    void* q_u8, void* q_sf, void* qt_u8, void* qt_sf,
    uint64_t* q_sum_r_u64, uint64_t* q_sum_c_u64,
    uint64_t* rng_counter_dev,
    int N_c, int V, bool use_sr, bool apply_h16, uint64_t rng_seed,
    int dev_id, cudaStream_t stream
);

cudaError_t launch_quant_t_nvfp4(
    const void* x_bf, const float* g_scale_dev,
    void* xt_u8, void* xt_sf,
    int M, int K, bool apply_h16, cudaStream_t stream
);

cudaError_t launch_nvfp4_t_residual_bf16(
    const void* W_bf, const void* wt_u8, const void* wt_sf, const float* g_scale0_dev,
    void* W_res_bf, float* gw1_out,
    int M, int K, cudaStream_t stream
);

cudaError_t launch_head_dh_and_hscale_nvfp4(
    const void* dh_tail_bf, const void* h_bf, const void* W_bf,
    const int32_t* targets, const float* py_val,
    const int32_t* top1_idx, const float* top1_val, const float* row_s,
    const uint64_t* q_sum_r_u64, const uint64_t* q_sum_c_u64,
    void* dh_out, void* h_scaled_bf, float* ghs_out,
    float* rs_r_out, float* rs_c_out,
    int N_c, int D, int V, float inv_N, float q_sum_inv_unit, cudaStream_t stream
);

cudaError_t launch_cublaslt_nvfp4_gemm(
    const void* a_u8, const void* a_sf,
    const void* b_u8, const void* b_sf,
    const float* alpha_dev, float host_mult,
    void* d_out, bool out_fp32, float beta,
    void* bf16_scratch_opt,
    int64_t M, int64_t N, int64_t K, int dev_id, cudaStream_t stream
);

bool query_nvfp4_plan_native_fp32(int64_t M, int64_t N, int64_t K, int dev_id);

cudaError_t launch_ce_global_e5m2_dual(
    const void* logits_bf, const int32_t* targets,
    float* row_loss, float* row_lse,
    void* g_e5, void* g_e5_t,
    int N_c, int V, float grad_scale, cudaStream_t stream
);

cudaError_t launch_cublaslt_e5m2_e4m3_gemm(
    const void* a_e5, const void* b_e4,
    const float* sa_dev, const float* sb_dev,
    void* d_out, bool out_fp32, float beta,
    int64_t M, int64_t N, int64_t K, int dev_id, cudaStream_t stream
);


cudaError_t launch_head_dw_spike_add(
    const void* h_bf, const int32_t* targets, const float* py_val,
    const int32_t* top1_idx, const float* top1_val,
    float* dW_f32, int N_c, int D, int V, float inv_N, cudaStream_t stream
);

}  // namespace p415
