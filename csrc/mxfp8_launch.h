#pragma once

#include <cuda_runtime.h>
#include <cstdint>

namespace p415_mxfp8 {

cudaError_t launch_ce_spike_split_dual_mxfp8(
    const void* logits_bf, const int32_t* targets,
    float* row_loss, float* row_dlog_a, float* py_out, int32_t* top1_idx, float* top1_val,
    float* row_s_out, float* shift_out,
    void* q_e4, void* q_sf, void* qt_e4, void* qt_sf,
    double* q_sum_r_f64, double* q_sum_c_f64,
    int N_c, int V, cudaStream_t stream
);

cudaError_t launch_quant_t_mxfp8(
    const void* x_bf, void* xt_e4, void* xt_sf,
    int M, int K, cudaStream_t stream
);

cudaError_t launch_head_dh_and_hscale_mxfp8(
    const float* dh_tail_f32, const void* dh_tail_bf, const void* h_bf, const void* W_bf,
    const int32_t* targets, const float* py_val,
    const int32_t* top1_idx, const float* top1_val, const float* row_s,
    const double* q_sum_r_f64, const double* q_sum_c_f64,
    void* dh_out, void* h_scaled_bf,
    float* rs_r_out, float* rs_c_out,
    int N_c, int D, int V, float inv_N, cudaStream_t stream
);

cudaError_t launch_cublaslt_mxfp8_gemm(
    const void* a_e4, const void* a_sf,
    const void* b_e4, const void* b_sf,
    float host_alpha, void* d_out, bool out_fp32, float host_beta,
    void* bf16_scratch_opt,
    int64_t M, int64_t N, int64_t K, int dev_id, cudaStream_t stream
);

bool query_mxfp8_plan_native_fp32(int64_t M, int64_t N, int64_t K, int dev_id);

cudaError_t launch_head_dw_spike_add_mxfp8(
    const void* h_bf, const int32_t* targets, const float* py_val,
    const int32_t* top1_idx, const float* top1_val,
    float* dW_f32, int N_c, int D, int V, float inv_N, cudaStream_t stream
);

}  // namespace p415_mxfp8
