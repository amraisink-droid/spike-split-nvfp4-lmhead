#pragma once

#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <cmath>

namespace p415 {

struct Top3 {
    float v0, v1, v2;
    int32_t i0, i1, i2;
    __device__ __forceinline__ void insert_hot(float v, int32_t idx) {
        if (v > v0 || (v == v0 && idx < i0)) {
            v2 = v1; i2 = i1;
            v1 = v0; i1 = i0;
            v0 = v;  i0 = idx;
        } else if (v > v1 || (v == v1 && idx < i1)) {
            v2 = v1; i2 = i1;
            v1 = v;  i1 = idx;
        } else if (v > v2 || (v == v2 && idx < i2)) {
            v2 = v;  i2 = idx;
        }
    }
    __device__ __forceinline__ void insert(float v, int32_t idx) {
        if (v >= v2) insert_hot(v, idx);
    }
    __device__ __forceinline__ void merge(const Top3& o) {
        if (o.i0 >= 0) insert(o.v0, o.i0);
        if (o.i1 >= 0) insert(o.v1, o.i1);
        if (o.i2 >= 0) insert(o.v2, o.i2);
    }
};

__global__ void __launch_bounds__(256) p415_head_dw_spike_add_kernel(
    const __nv_bfloat16* __restrict__ h_bf,
    const int32_t*       __restrict__ targets,
    const float*         __restrict__ py_val,
    const int32_t*       __restrict__ top1_idx,
    const float*         __restrict__ top1_val,
    float*               __restrict__ dW_f32,
    int N_c, int D, int V, float inv_N
) {
    const int row = blockIdx.x;
    if (row >= N_c) return;
    const int32_t yr = targets[row];
    const bool valid_y = (yr >= 0 && yr < V);
    const int32_t t1 = top1_idx[row];
    const float cy = valid_y ? ((py_val[row] - 1.0f) * inv_N) : 0.0f;
    const float c1 = (valid_y && t1 >= 0 && t1 < V) ? (top1_val[row] * inv_N) : 0.0f;
    const __nv_bfloat16* hp = h_bf + static_cast<int64_t>(row) * D;
    float* dwy = (cy != 0.0f) ? (dW_f32 + static_cast<int64_t>(yr) * D) : nullptr;
    float* dw1 = (c1 != 0.0f) ? (dW_f32 + static_cast<int64_t>(t1) * D) : nullptr;
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        const float hv = __bfloat162float(hp[d]);
        if (dwy != nullptr) atomicAdd(dwy + d, cy * hv);
        if (dw1 != nullptr) atomicAdd(dw1 + d, c1 * hv);
    }
}


// ============================================================================
// 0. Blackwell `sm_120a` Inline-PTX 1-Cycle NVFP4 Helpers & Unbiased SR!
// ============================================================================

__device__ __forceinline__ uint8_t ptx_cvt_e2m1x2(float v_lo, float v_hi) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
    uint16_t packed16;
    asm(
        "{\n\t"
        ".reg .b8 tmp_b8;\n\t"
        "cvt.rn.satfinite.e2m1x2.f32 tmp_b8, %1, %2;\n\t"
        "cvt.u16.u8 %0, tmp_b8;\n\t"
        "}\n\t"
        : "=h"(packed16) : "f"(v_hi), "f"(v_lo)
    );
    return static_cast<uint8_t>(packed16);
#else
    auto q1 = [](float v) -> uint8_t {
        if (!(v == v)) return 0u;
        uint8_t s = (v < 0.0f) ? 8u : 0u;
        float a = fabsf(v);
        // IEEE-style ties-to-even midpoints for E2M1 {0, 0.5, 1, 1.5, 2, 3, 4, 6}
        uint8_t c = (a <= 0.25f) ? 0u : (a < 0.75f) ? 1u : (a <= 1.25f) ? 2u :
                    (a < 1.75f)  ? 3u : (a <= 2.50f) ? 4u : (a < 3.50f)  ? 5u :
                    (a <= 5.00f) ? 6u : 7u;
        return s | c;
    };
    return (q1(v_lo) & 0xFu) | ((q1(v_hi) & 0xFu) << 4);
#endif
}

__device__ __forceinline__ uint32_t ptx_cvt_e2m1x8(
    float v0, float v1, float v2, float v3, float v4, float v5, float v6, float v7
) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
    uint32_t out32;
    asm(
        "{\n\t"
        ".reg .b8 b0, b1, b2, b3;\n\t"
        "cvt.rn.satfinite.e2m1x2.f32 b0, %2, %1;\n\t"
        "cvt.rn.satfinite.e2m1x2.f32 b1, %4, %3;\n\t"
        "cvt.rn.satfinite.e2m1x2.f32 b2, %6, %5;\n\t"
        "cvt.rn.satfinite.e2m1x2.f32 b3, %8, %7;\n\t"
        "mov.b32 %0, {b0, b1, b2, b3};\n\t"
        "}\n\t"
        : "=r"(out32)
        : "f"(v0), "f"(v1), "f"(v2), "f"(v3), "f"(v4), "f"(v5), "f"(v6), "f"(v7)
    );
    return out32;
#else
    uint32_t b0 = ptx_cvt_e2m1x2(v0, v1);
    uint32_t b1 = ptx_cvt_e2m1x2(v2, v3);
    uint32_t b2 = ptx_cvt_e2m1x2(v4, v5);
    uint32_t b3 = ptx_cvt_e2m1x2(v6, v7);
    return b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
#endif
}

__device__ __forceinline__ uint64_t hash64_sr(uint64_t seed, uint64_t idx) {
    uint64_t x = seed ^ (idx * 0x9E3779B97F4A7C15ULL);
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31);
}

// Unbiased 32-bit Stochastic Rounding for E2M1 -> feeds 1-cycle `cvt.rn.satfinite.e2m1x2`!
// - [0, 1): exact 32-bit threshold compare (zero carry bias at 0.5 / nextafter(1,0); 2^-32 probability resolution)
// - [1, 6]: exact 22-bit mantissa carry across all 20,971,521 binary32 values!
__device__ __forceinline__ float branchless_sr_e2m1(float v, uint32_t r32) {
    const float a = fminf(fabsf(v), 6.0f);
    if (a < 1.0f) {
        const float x = 2.0f * a;
        const float lo = floorf(x);
        const float frac = x - lo;
        const uint32_t thr = __float2uint_rn(frac * 0x1p32f);
        const float q = 0.5f * (lo + ((r32 < thr) ? 1.0f : 0.0f));
        return copysignf(q, v);
    }
    const uint32_t bits = (__float_as_uint(a) + (r32 & 0x3FFFFFu)) & 0xFFC00000u;
    return copysignf(__uint_as_float(bits), v);
}

// In-register 16-point Walsh-Hadamard Transform (0 warp shuffles!)
__device__ __forceinline__ void reg_h16_inplace(float v[16]) {
    #pragma unroll
    for (int i = 0; i < 16; i += 2) { float a = v[i], b = v[i + 1]; v[i] = a + b; v[i + 1] = a - b; }
    #pragma unroll
    for (int i = 0; i < 16; i += 4) {
        float a0 = v[i], a1 = v[i + 1], b0 = v[i + 2], b1 = v[i + 3];
        v[i] = a0 + b0; v[i + 1] = a1 + b1; v[i + 2] = a0 - b0; v[i + 3] = a1 - b1;
    }
    #pragma unroll
    for (int i = 0; i < 16; i += 8) {
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float a = v[i + j], b = v[i + j + 4];
            v[i + j] = a + b; v[i + j + 4] = a - b;
        }
    }
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        float a = v[j], b = v[j + 8];
        v[j] = (a + b) * 0.25f;
        v[j + 8] = (a - b) * 0.25f;
    }
}

// Exact 2x integer sum of 8 non-negative E2M1 nibbles packed in `uint32_t`!
// Codes 0..7 represent {0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0} -> 2x = {0, 1, 2, 3, 4, 6, 8, 12}!
__device__ __forceinline__ uint32_t sum_pos_e2m1x8_x2(uint32_t packed) {
    static constexpr uint8_t kLut[8] = {0, 1, 2, 3, 4, 6, 8, 12};
    uint32_t s = 0u;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        s += kLut[(packed >> (i * 4)) & 7u];
    }
    return s;
}

__device__ __forceinline__ int64_t cu_swizzle_128x4(int row, int kb, int n_kt) {
    const int r_tile = row >> 7;
    const int r_rem  = row & 127;
    const int r_q4   = r_rem >> 5;
    const int r_32   = r_rem & 31;
    const int k_tile = kb >> 2;
    const int k_4    = kb & 3;
    return ((((static_cast<int64_t>(r_tile) * n_kt + k_tile) * 32 + r_32) * 4 + r_q4) * 4 + k_4);
}

// ============================================================================
// 1. Pass 1: Parameterized `C_max` Fast-Reject Top-3 + Online Softmax + `CE - H(P)`
//    - c_max = 384.0f  for FP8 E4M3 Spike-Split
//    - c_max = 2048.0f for NVFP4 (E2M1 * UE4M3, max 2688.0 -> 5.3x deeper tail reach!)
// ============================================================================
__global__ void __launch_bounds__(256, 4) p415_ce_row_stats_cmax_kernel(
    const __nv_bfloat16* __restrict__ logits,     // [N_c, V]
    const int32_t*       __restrict__ targets,    // [N_c]
    float*               __restrict__ row_loss,   // [N_c]
    float*               __restrict__ row_dlog_a, // [N_c]: exact CE - H(P) = E_p[z] - z_y
    float*               __restrict__ py_out,     // [N_c]
    int32_t*             __restrict__ top1_idx,   // [N_c]
    float*               __restrict__ top1_val,   // [N_c]
    float*               __restrict__ row_s_out,       // [N_c]
    float*               __restrict__ shift_out,       // [N_c]
    unsigned long long*  __restrict__ rng_counter_dev, // [1] optional device atomic step counter
    unsigned long long*  __restrict__ rng_ticket_out,  // [1] private per-stream launch ticket (zero cross-stream race!)
    int N_c, int V, float c_max
) {
    constexpr float kLog2E = 1.44269504088896340736f;
    __shared__ float   s_t3v[8][3];
    __shared__ int32_t s_t3i[8][3];
    __shared__ float   s_se[8];
    __shared__ float   s_ez[8];
    __shared__ float   s_rmax[8];

    const int row = blockIdx.x;
    if (row >= N_c) return;
    const int tid = threadIdx.x;
    if (row == 0 && tid == 0 && rng_counter_dev != nullptr && rng_ticket_out != nullptr) {
        *rng_ticket_out = atomicAdd(rng_counter_dev, 1ULL) + 1ULL;
    }
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const __nv_bfloat16* rp = logits + static_cast<int64_t>(row) * V;

    Top3 t3{-1e30f, -1e30f, -1e30f, -1, -1, -1};
    float loc_m = -1e30f, loc_s = 0.0f, loc_ez = 0.0f;

    const int n_vec16 = V >> 4;
    for (int vi = tid; vi < n_vec16; vi += 256) {
        const int c0 = vi << 4;
        const uint4 raw0 = *reinterpret_cast<const uint4*>(rp + c0);
        const uint4 raw1 = *reinterpret_cast<const uint4*>(rp + c0 + 8);
        const __nv_bfloat16* p0 = reinterpret_cast<const __nv_bfloat16*>(&raw0);
        const __nv_bfloat16* p1 = reinterpret_cast<const __nv_bfloat16*>(&raw1);
        float vals[16];
        float m0 = -1e30f, m1 = -1e30f;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const float a = __bfloat162float(p0[j]);
            const float b = __bfloat162float(p1[j]);
            vals[j] = a; vals[8 + j] = b;
            m0 = fmaxf(m0, a); m1 = fmaxf(m1, b);
        }
        const float vmax = fmaxf(m0, m1);
        if (__builtin_expect(vmax >= t3.v2, 0)) {
            #pragma unroll
            for (int j = 0; j < 16; ++j) {
                if (vals[j] >= t3.v2) t3.insert_hot(vals[j], c0 + j);
            }
        }
        if (vmax > loc_m) {
            const float rf = exp2f((loc_m - vmax) * kLog2E);
            loc_s *= rf; loc_ez *= rf; loc_m = vmax;
        }
        float ds = 0.0f, dez = 0.0f;
        #pragma unroll
        for (int j = 0; j < 16; ++j) {
            // Subtract BEFORE multiplying by kLog2E so vals[j]==loc_m gives exact exp2f(0.0f)==1.0f (never negative CE!)
            const float ev = exp2f((vals[j] - loc_m) * kLog2E);
            ds += ev; dez = fmaf(ev, vals[j], dez);
        }
        loc_s += ds; loc_ez += dez;
    }

    #pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) {
        Top3 o;
        o.v0 = __shfl_xor_sync(0xFFFFFFFFu, t3.v0, mask);
        o.v1 = __shfl_xor_sync(0xFFFFFFFFu, t3.v1, mask);
        o.v2 = __shfl_xor_sync(0xFFFFFFFFu, t3.v2, mask);
        o.i0 = __shfl_xor_sync(0xFFFFFFFFu, t3.i0, mask);
        o.i1 = __shfl_xor_sync(0xFFFFFFFFu, t3.i1, mask);
        o.i2 = __shfl_xor_sync(0xFFFFFFFFu, t3.i2, mask);
        t3.merge(o);

        const float om  = __shfl_xor_sync(0xFFFFFFFFu, loc_m, mask);
        const float os  = __shfl_xor_sync(0xFFFFFFFFu, loc_s, mask);
        const float oez = __shfl_xor_sync(0xFFFFFFFFu, loc_ez, mask);
        const float nm  = fmaxf(loc_m, om);
        const float r0  = exp2f((loc_m - nm) * kLog2E);
        const float r1  = exp2f((om - nm) * kLog2E);
        loc_s = loc_s * r0 + os * r1;
        loc_ez = loc_ez * r0 + oez * r1;
        loc_m = nm;
    }
    if (lane == 0) {
        s_t3v[warp][0] = t3.v0; s_t3v[warp][1] = t3.v1; s_t3v[warp][2] = t3.v2;
        s_t3i[warp][0] = t3.i0; s_t3i[warp][1] = t3.i1; s_t3i[warp][2] = t3.i2;
        s_rmax[warp] = loc_m; s_se[warp] = loc_s; s_ez[warp] = loc_ez;
    }
    __syncthreads();

    if (warp == 0) {
        Top3 fin{-1e30f, -1e30f, -1e30f, -1, -1, -1};
        float rm = -1e30f, se = 0.0f, ez = 0.0f;
        if (lane < 8) {
            fin = Top3{s_t3v[lane][0], s_t3v[lane][1], s_t3v[lane][2], s_t3i[lane][0], s_t3i[lane][1], s_t3i[lane][2]};
            rm = s_rmax[lane]; se = s_se[lane]; ez = s_ez[lane];
        }
        #pragma unroll
        for (int mask = 4; mask > 0; mask >>= 1) {
            Top3 o;
            o.v0 = __shfl_xor_sync(0xFFFFFFFFu, fin.v0, mask);
            o.v1 = __shfl_xor_sync(0xFFFFFFFFu, fin.v1, mask);
            o.v2 = __shfl_xor_sync(0xFFFFFFFFu, fin.v2, mask);
            o.i0 = __shfl_xor_sync(0xFFFFFFFFu, fin.i0, mask);
            o.i1 = __shfl_xor_sync(0xFFFFFFFFu, fin.i1, mask);
            o.i2 = __shfl_xor_sync(0xFFFFFFFFu, fin.i2, mask);
            fin.merge(o);

            const float om  = __shfl_xor_sync(0xFFFFFFFFu, rm, mask);
            const float os  = __shfl_xor_sync(0xFFFFFFFFu, se, mask);
            const float oez = __shfl_xor_sync(0xFFFFFFFFu, ez, mask);
            const float nm  = fmaxf(rm, om);
            const float r0  = exp2f((rm - nm) * kLog2E);
            const float r1  = exp2f((om - nm) * kLog2E);
            se = se * r0 + os * r1;
            ez = ez * r0 + oez * r1;
            rm = nm;
        }
        if (lane == 0) {
            const int32_t y = targets[row];
            const bool valid_y = (y >= 0 && y < V);
            // Mathematical invariant: se includes exp(rm - rm) == 1.0f, so se >= 1.0f guarantees CE >= 0 and py <= 1!
            const float se_safe = fmaxf(se, 1.0f);
            if (valid_y) {
                const float ly = __bfloat162float(rp[y]);
                const float log_se = logf(se_safe);
                row_loss[row] = fmaxf((rm - ly) + log_se, 0.0f);
                if (row_dlog_a != nullptr) {
                    row_dlog_a[row] = (ez / se_safe) - ly;
                }
                const double inv_se_d = 1.0 / static_cast<double>(se_safe);
                const float py = fminf(static_cast<float>(
                    exp(static_cast<double>(ly) - static_cast<double>(rm)) * inv_se_d
                ), 1.0f);
                float p1 = (fin.i0 != y)
                    ? static_cast<float>(exp(static_cast<double>(fin.v0) - static_cast<double>(rm)) * inv_se_d)
                    : 0.0f;
                if (fin.i0 != y && (static_cast<double>(py) + static_cast<double>(p1) > 1.0)) {
                    p1 = fmaxf(1.0f - py, 0.0f);
                }
                py_out[row] = py;
                top1_idx[row] = fin.i0;
                top1_val[row] = p1;

                // Exact Z_i-cancellation identity: p_ij / s_i = c_max * exp(z_ij - m_i)!
                const float tail_lmax = (y == fin.i1) ? fin.v2 : fin.v1;
                const float p_tail_max = static_cast<float>(
                    exp(static_cast<double>(tail_lmax) - static_cast<double>(rm)) * inv_se_d
                );
                row_s_out[row] = fmaxf(p_tail_max / c_max, 1e-24f);
                shift_out[row] = tail_lmax * kLog2E - log2f(c_max);
            } else {
                row_loss[row] = 0.0f;
                if (row_dlog_a != nullptr) row_dlog_a[row] = 0.0f;
                py_out[row] = 0.0f;
                top1_idx[row] = -1;
                top1_val[row] = 0.0f;
                row_s_out[row] = 0.0f;
                shift_out[row] = 1e30f;
            }
        }
    }
}

// ============================================================================
// 2. Pass 2 (BLACKWELL sm_120a BREAKTHROUGH!):
//    1-Pass Dual-NVFP4 Spike-Split Tail Quantizer + Direct 128x4 Swizzle +
//    Unbiased Branchless SR + Exact Bit-Deterministic uint64_t *1024 Zero-Sum!
//    - Grid: (V / 64, N_c / 64), Block: 256 threads (64x64 tile, 9.0 KiB SMEM!)
//    - Reads BF16 logits ONCE -> emits BOTH Q_nvfp4 [N_c, V/2] + Q_sf
//      AND transposed QT_nvfp4 [V, N_c/2] + QT_sf!
// ============================================================================
template<bool UseSR, bool ApplyH16>
__global__ void __launch_bounds__(256, 4) p415_ce_dual_nvfp4_64x64_kernel(
    const __nv_bfloat16* __restrict__ logits,          // [N_c, V]
    const int32_t*       __restrict__ targets,         // [N_c]
    const int32_t*       __restrict__ top1_idx,        // [N_c]
    const float*         __restrict__ shift_in,        // [N_c]
    uint32_t*            __restrict__ q_u32,           // [N_c, V/8] (NVFP4 packed, 2 uint32 = 16 nibbles!)
    uint8_t*             __restrict__ q_sf,            // [N_c, V/16] 128x4 swizzled UE4M3
    uint32_t*            __restrict__ qt_u32,          // [V, N_c/8]
    uint8_t*             __restrict__ qt_sf,           // [V, N_c/16] 128x4 swizzled UE4M3
    unsigned long long*  __restrict__ q_sum_r_u64,     // [N_c] exact *1024 integer mass for Q (dH layout!)
    unsigned long long*  __restrict__ q_sum_c_u64,     // [N_c] exact *1024 integer mass for QT (dW layout!)
    const unsigned long long* __restrict__ rng_ticket_in, // [1] private per-stream ticket from Pass 1
    int N_c, int V, uint64_t rng_seed
) {
    constexpr float kLog2E = 1.44269504088896340736f;
    // [64][64] FP16 = 8,192 B (16B-aligned + 3-bit XOR chunk swizzle -> ZERO bank conflicts on STS.128 & transpose!)
    __shared__ __align__(16) __half sm_q[64][64];
    __shared__ uint32_t sm_c_mass[64]; // 256 B: exact *1024 mass per row in this 64-col tile (max 1.76e8 < 2^32!)
    __shared__ float    s_sh[64];
    __shared__ int32_t  s_y[64];
    __shared__ int32_t  s_t1[64];

    const int tx = threadIdx.x;
    const int c0 = blockIdx.x * 64;
    const int r0 = blockIdx.y * 64;
    // Domain-separated double splitmix64 mixing: zero XOR cancellation even when rng_seed & ticket co-increment!
    const uint64_t eff_seed = (rng_ticket_in != nullptr)
        ? hash64_sr(rng_seed ^ 0xE7037ED1A0B428DBULL, hash64_sr(0xA0761D6478BD642FULL, static_cast<uint64_t>(*rng_ticket_in)))
        : rng_seed;

    if (tx < 64) {
        const int r = r0 + tx;
        s_sh[tx] = shift_in[r];
        s_y[tx]  = targets[r];
        s_t1[tx] = top1_idx[r];
        sm_c_mass[tx] = 0u;
    }
    __syncthreads();

    // ---- Phase 1: Row-Major Q_nvfp4 (each thread owns 1 exact block of 16 vocab cols!) ----
    const int rl   = tx >> 2;        // 0..63
    const int kb_l = tx & 3;         // 0..3
    const int r    = r0 + rl;
    const int col  = c0 + (kb_l << 4);
    const int64_t row_off = static_cast<int64_t>(r) * V + col;

    const int32_t yr = s_y[rl];
    const int32_t t1 = s_t1[rl];
    const bool valid_y = (yr >= 0 && yr < V);

    float qv[16];
    if (__builtin_expect(valid_y, 1)) {
        const uint4 raw0 = *reinterpret_cast<const uint4*>(logits + row_off);
        const uint4 raw1 = *reinterpret_cast<const uint4*>(logits + row_off + 8);
        const __nv_bfloat16* p0 = reinterpret_cast<const __nv_bfloat16*>(&raw0);
        const __nv_bfloat16* p1 = reinterpret_cast<const __nv_bfloat16*>(&raw1);
        const float neg_sh = -s_sh[rl];
        const bool no_spike = ((yr < col || yr >= col + 16) && (t1 < col || t1 >= col + 16));
        if (__builtin_expect(no_spike, 1)) {
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                qv[j]     = exp2f(fmaf(__bfloat162float(p0[j]), kLog2E, neg_sh));
                qv[8 + j] = exp2f(fmaf(__bfloat162float(p1[j]), kLog2E, neg_sh));
            }
        } else {
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                const int c_a = col + j;
                const int c_b = col + 8 + j;
                qv[j]     = (c_a == yr || c_a == t1) ? 0.0f : exp2f(fmaf(__bfloat162float(p0[j]), kLog2E, neg_sh));
                qv[8 + j] = (c_b == yr || c_b == t1) ? 0.0f : exp2f(fmaf(__bfloat162float(p1[j]), kLog2E, neg_sh));
            }
        }
    } else {
        #pragma unroll
        for (int j = 0; j < 16; ++j) qv[j] = 0.0f;
    }

    // Stage exact positive Q (range [0, 2048]) into FP16 SMEM via conflict-free XOR-swizzled STS.128!
    {
        const int sw_row = (rl & 7) ^ ((rl >> 4) & 3);
        const int ch0 = (kb_l << 1) ^ sw_row;
        const int ch1 = ((kb_l << 1) + 1) ^ sw_row;
        uint4 h0, h1;
        __half* hp0 = reinterpret_cast<__half*>(&h0);
        __half* hp1 = reinterpret_cast<__half*>(&h1);
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            hp0[j] = __float2half_rn(qv[j]);
            hp1[j] = __float2half_rn(qv[8 + j]);
        }
        *reinterpret_cast<uint4*>(&sm_q[rl][ch0 << 3]) = h0;
        *reinterpret_cast<uint4*>(&sm_q[rl][ch1 << 3]) = h1;
    }

    if constexpr (ApplyH16) {
        reg_h16_inplace(qv);
    }

    float amax = 0.0f;
    #pragma unroll
    for (int j = 0; j < 16; ++j) amax = fmaxf(amax, fabsf(qv[j]));

    const __nv_fp8_e4m3 sc_fp8 = __nv_fp8_e4m3(fminf(amax * (1.0f / 6.0f), 448.0f));
    const float eff_sc  = static_cast<float>(sc_fp8);
    const float eff_inv = (eff_sc > 1e-30f) ? (1.0f / eff_sc) : 0.0f;

    float s[16];
    if constexpr (UseSR) {
        const uint64_t base_id = (static_cast<uint64_t>(r) * V + col) >> 1;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const uint64_t h = hash64_sr(eff_seed, base_id + j);
            s[2 * j]     = branchless_sr_e2m1(qv[2 * j]     * eff_inv, static_cast<uint32_t>(h));
            s[2 * j + 1] = branchless_sr_e2m1(qv[2 * j + 1] * eff_inv, static_cast<uint32_t>(h >> 32));
        }
    } else {
        #pragma unroll
        for (int j = 0; j < 16; ++j) s[j] = qv[j] * eff_inv;
    }

    const uint32_t pk0 = ptx_cvt_e2m1x8(s[0], s[1], s[2], s[3], s[4], s[5], s[6], s[7]);
    const uint32_t pk1 = ptx_cvt_e2m1x8(s[8], s[9], s[10], s[11], s[12], s[13], s[14], s[15]);
    *reinterpret_cast<uint2*>(q_u32 + static_cast<int64_t>(r) * (V >> 3) + (col >> 3)) = make_uint2(pk0, pk1);
    q_sf[cu_swizzle_128x4(r, col >> 4, V >> 6)] = sc_fp8.__x;

    // Exact bit-deterministic uint64_t *1024 Astra Zero-Sum mass for Q (dH layout)!
    if (q_sum_r_u64 != nullptr && !ApplyH16) {
        const uint32_t sum_x2 = sum_pos_e2m1x8_x2(pk0) + sum_pos_e2m1x8_x2(pk1);
        const uint32_t sc_x512 = __float2uint_rn(eff_sc * 512.0f);
        unsigned long long mass = static_cast<unsigned long long>(sum_x2) * static_cast<unsigned long long>(sc_x512);
        mass += __shfl_xor_sync(0xFFFFFFFFu, mass, 1);
        mass += __shfl_xor_sync(0xFFFFFFFFu, mass, 2);
        if ((tx & 3) == 0 && mass > 0ULL) atomicAdd(q_sum_r_u64 + r, mass);
    }

    __syncthreads();

    // ---- Phase 2: Transposed QT_nvfp4 [V, N_c/2] (each thread owns 16 consecutive tokens along N_c!) ----
    const int cl       = tx >> 2;    // 0..63 vocab col -> row of QT
    const int rb_l     = tx & 3;     // 0..3 16-token block along N_c
    const int c_gl     = c0 + cl;
    const int r_gl     = r0 + (rb_l << 4);
    const int cl_chunk = cl >> 3;
    const int cl_sub   = cl & 7;

    float tv[16];
    #pragma unroll
    for (int j = 0; j < 16; ++j) {
        const int rr = (rb_l << 4) + j;
        const int sw_c = ((cl_chunk ^ (rr & 7) ^ (rb_l & 3)) << 3) | cl_sub;
        tv[j] = __half2float(sm_q[rr][sw_c]);
    }
    if constexpr (ApplyH16) {
        reg_h16_inplace(tv);
    }

    float tamax = 0.0f;
    #pragma unroll
    for (int j = 0; j < 16; ++j) tamax = fmaxf(tamax, fabsf(tv[j]));

    const __nv_fp8_e4m3 tsc_fp8 = __nv_fp8_e4m3(fminf(tamax * (1.0f / 6.0f), 448.0f));
    const float teff_sc  = static_cast<float>(tsc_fp8);
    const float teff_inv = (teff_sc > 1e-30f) ? (1.0f / teff_sc) : 0.0f;

    float ts[16];
    if constexpr (UseSR) {
        const uint64_t tseed = eff_seed ^ 0xD1B54A32D192ED03ULL;
        const uint64_t base_id = (static_cast<uint64_t>(c_gl) * N_c + r_gl) >> 1;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const uint64_t h = hash64_sr(tseed, base_id + j);
            ts[2 * j]     = branchless_sr_e2m1(tv[2 * j]     * teff_inv, static_cast<uint32_t>(h));
            ts[2 * j + 1] = branchless_sr_e2m1(tv[2 * j + 1] * teff_inv, static_cast<uint32_t>(h >> 32));
        }
    } else {
        #pragma unroll
        for (int j = 0; j < 16; ++j) ts[j] = tv[j] * teff_inv;
    }

    const uint32_t tpk0 = ptx_cvt_e2m1x8(ts[0], ts[1], ts[2], ts[3], ts[4], ts[5], ts[6], ts[7]);
    const uint32_t tpk1 = ptx_cvt_e2m1x8(ts[8], ts[9], ts[10], ts[11], ts[12], ts[13], ts[14], ts[15]);
    *reinterpret_cast<uint2*>(qt_u32 + static_cast<int64_t>(c_gl) * (N_c >> 3) + (r_gl >> 3)) = make_uint2(tpk0, tpk1);
    qt_sf[cu_swizzle_128x4(c_gl, r_gl >> 4, N_c >> 6)] = tsc_fp8.__x;

    // Exact bit-deterministic uint64_t *1024 Astra Zero-Sum mass for QT (dW layout)!
    // Warp-reduce across the 8 columns sharing the same `rb_l` (lanes spaced by 4/8/16),
    // accumulate in 256B SMEM `sm_c_mass[64]`, then 1 coalesced global atomicAdd per row!
    if (q_sum_c_u64 != nullptr && !ApplyH16) {
        static constexpr uint8_t kLut[8] = {0, 1, 2, 3, 4, 6, 8, 12};
        const uint32_t tsc_x512 = __float2uint_rn(teff_sc * 512.0f);
        const int row_grp = rb_l << 4;
        const bool is_grp_leader = ((tx & 28) == 0);  // lane 0,1,2,3 of each warp!
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            uint32_t m0 = static_cast<uint32_t>(kLut[(tpk0 >> (j * 4)) & 7u]) * tsc_x512;
            uint32_t m1 = static_cast<uint32_t>(kLut[(tpk1 >> (j * 4)) & 7u]) * tsc_x512;
            m0 += __shfl_xor_sync(0xFFFFFFFFu, m0, 4);
            m0 += __shfl_xor_sync(0xFFFFFFFFu, m0, 8);
            m0 += __shfl_xor_sync(0xFFFFFFFFu, m0, 16);
            m1 += __shfl_xor_sync(0xFFFFFFFFu, m1, 4);
            m1 += __shfl_xor_sync(0xFFFFFFFFu, m1, 8);
            m1 += __shfl_xor_sync(0xFFFFFFFFu, m1, 16);
            if (is_grp_leader) {
                if (m0 > 0u) atomicAdd(&sm_c_mass[row_grp + j], m0);
                if (m1 > 0u) atomicAdd(&sm_c_mass[row_grp + 8 + j], m1);
            }
        }
        __syncthreads();
        if (tx < 64) {
            const uint32_t tile_m = sm_c_mass[tx];
            if (tile_m > 0u) atomicAdd(q_sum_c_u64 + r0 + tx, static_cast<unsigned long long>(tile_m));
        }
    }
}

// ============================================================================
// 3. Fast [64x64] SMEM Transpose + NVFP4 Quantizer with DEVICE-POINTER `g_scale`!
//    - Converts BF16 X [M, K] -> transposed XT_nvfp4 [K, M/2] + 128x4 swizzled XT_sf [K, M/16]
//    - Used for BOTH step-cached W^T [D, V] AND dynamic Row-Absorbed (S H)^T [D, N_c] (0 host sync!)
// ============================================================================
template<bool ApplyH16>
__global__ void __launch_bounds__(256, 4) p415_quant_t_nvfp4_64x64_kernel(
    const __nv_bfloat16* __restrict__ X,       // [M, K] (M%128==0, K%128==0)
    const float*         __restrict__ g_scale, // [1] device global scale (amax / 2048)
    uint32_t*            __restrict__ xt_u32,  // [K, M/8]
    uint8_t*             __restrict__ xt_sf,   // [K, M/16] 128x4 swizzled
    int M, int K
) {
    // [64][64] BF16 = 8,192 B (16B-aligned + 3-bit XOR chunk swizzle -> ZERO bank conflicts on STS.128 & transpose!)
    __shared__ __align__(16) __nv_bfloat16 sm_x[64][64];
    const int tx = threadIdx.x;
    const int k0 = blockIdx.x * 64;
    const int m0 = blockIdx.y * 64;
    const float gsc = fmaxf(g_scale[0], 1e-30f);

    // Coalesced load 64x64 BF16 into SMEM via conflict-free XOR-swizzled STS.128!
    const int rl   = tx >> 2;
    const int kb_l = tx & 3;
    const int cl   = kb_l << 4;
    const int64_t src_off = static_cast<int64_t>(m0 + rl) * K + k0 + cl;
    const int sw_row = (rl & 7) ^ ((rl >> 4) & 3);
    const int ch0 = (kb_l << 1) ^ sw_row;
    const int ch1 = ((kb_l << 1) + 1) ^ sw_row;
    *reinterpret_cast<uint4*>(&sm_x[rl][ch0 << 3]) = *reinterpret_cast<const uint4*>(X + src_off);
    *reinterpret_cast<uint4*>(&sm_x[rl][ch1 << 3]) = *reinterpret_cast<const uint4*>(X + src_off + 8);
    __syncthreads();

    // Transpose quantize: each thread owns 16 consecutive M-elements for 1 K-row!
    const int k_loc   = tx >> 2;     // 0..63
    const int mb_l    = tx & 3;      // 0..3
    const int k_gl    = k0 + k_loc;
    const int m_gl    = m0 + (mb_l << 4);
    const int k_chunk = k_loc >> 3;
    const int k_sub   = k_loc & 7;

    float v[16];
    #pragma unroll
    for (int j = 0; j < 16; ++j) {
        const int rr = (mb_l << 4) + j;
        const int sw_c = ((k_chunk ^ (rr & 7) ^ (mb_l & 3)) << 3) | k_sub;
        v[j] = __bfloat162float(sm_x[rr][sw_c]);
    }
    if constexpr (ApplyH16) {
        reg_h16_inplace(v);
    }

    float amax = 0.0f;
    #pragma unroll
    for (int j = 0; j < 16; ++j) amax = fmaxf(amax, fabsf(v[j]));
    const __nv_fp8_e4m3 sc_fp8 = __nv_fp8_e4m3(fminf((amax * (1.0f / 6.0f)) / gsc, 448.0f));
    const float eff_sc  = static_cast<float>(sc_fp8) * gsc;
    const float eff_inv = (eff_sc > 1e-30f) ? (1.0f / eff_sc) : 0.0f;

    const uint32_t pk0 = ptx_cvt_e2m1x8(
        v[0]*eff_inv, v[1]*eff_inv, v[2]*eff_inv, v[3]*eff_inv,
        v[4]*eff_inv, v[5]*eff_inv, v[6]*eff_inv, v[7]*eff_inv
    );
    const uint32_t pk1 = ptx_cvt_e2m1x8(
        v[8]*eff_inv, v[9]*eff_inv, v[10]*eff_inv, v[11]*eff_inv,
        v[12]*eff_inv, v[13]*eff_inv, v[14]*eff_inv, v[15]*eff_inv
    );
    *reinterpret_cast<uint2*>(xt_u32 + static_cast<int64_t>(k_gl) * (M >> 3) + (m_gl >> 3)) = make_uint2(pk0, pk1);
    xt_sf[cu_swizzle_128x4(k_gl, m_gl >> 4, M >> 6)] = sc_fp8.__x;
}

// ============================================================================
// 3b. Fast [64x64] GPU NVFP4^T Dequantizer & Residual Emitter (`W_res = W - W_0`)
//     - Decodes exact Stage-0 NVFP4^T `(wt_u32 [K, M/8], wt_sf [K, M/16], g_scale0 [1])`
//       using exact E2M1 LUT + 128x4 swizzled UE4M3 scales
//     - Emits BF16 residual `W_res [M, K] = BF16(W_bf - W_0)` and reduces
//       `gw1_out = max(amax(BF16(W_res)) / 2048.0f, 1e-24f)` directly on GPU (0 host sync!)
// ============================================================================
__global__ void __launch_bounds__(256, 2) p415_nvfp4_t_residual_bf16_kernel(
    const __nv_bfloat16* __restrict__ W_bf,     // [M, K] (M%128==0, K%128==0)
    const uint32_t*      __restrict__ wt_u32,   // [K, M/8] Stage-0 NVFP4^T packed nibbles
    const uint8_t*       __restrict__ wt_sf,    // [K, M/16] 128x4 swizzled UE4M3 scales
    const float*         __restrict__ g_scale0, // [1] Stage-0 device global scale
    __nv_bfloat16*       __restrict__ W_res_bf, // [M, K] output BF16 residual
    float*               __restrict__ gw1_out,  // [1] output Stage-1 device global scale
    int M, int K
) {
    static constexpr float kE2M1[16] = {
        0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
       -0.0f,-0.5f,-1.0f,-1.5f,-2.0f,-3.0f,-4.0f,-6.0f
    };
    __shared__ float sm_w0[64][65];
    const int tx = threadIdx.x;
    const int k0 = blockIdx.x * 64;
    const int m0 = blockIdx.y * 64;
    const float gsc = fmaxf(g_scale0[0], 1e-30f);

    // Phase 1: Coalesced load Stage-0 NVFP4^T (16 M-elements per thread) & decode into SMEM
    const int k_loc = tx >> 2;        // 0..63
    const int mb_l  = tx & 3;         // 0..3
    const int k_gl  = k0 + k_loc;
    const int m_gl  = m0 + (mb_l << 4);

    const uint2 pk = *reinterpret_cast<const uint2*>(
        wt_u32 + static_cast<int64_t>(k_gl) * (M >> 3) + (m_gl >> 3)
    );
    __nv_fp8_e4m3 sc_fp8;
    sc_fp8.__x = wt_sf[cu_swizzle_128x4(k_gl, m_gl >> 4, M >> 6)];
    const float eff_sc = static_cast<float>(sc_fp8) * gsc;

    const int rr0 = mb_l << 4;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        sm_w0[rr0 + j][k_loc]     = kE2M1[(pk.x >> (j * 4)) & 0xFu] * eff_sc;
        sm_w0[rr0 + 8 + j][k_loc] = kE2M1[(pk.y >> (j * 4)) & 0xFu] * eff_sc;
    }
    __syncthreads();

    // Phase 2: Coalesced load W_bf [64x64], subtract W_0 in FP32, store BF16 residual & amax
    const int rl   = tx >> 2;
    const int kb_l = tx & 3;
    const int cl   = kb_l << 4;
    const int64_t off = static_cast<int64_t>(m0 + rl) * K + k0 + cl;
    const uint4 w0_raw = *reinterpret_cast<const uint4*>(W_bf + off);
    const uint4 w1_raw = *reinterpret_cast<const uint4*>(W_bf + off + 8);
    const __nv_bfloat16* p0 = reinterpret_cast<const __nv_bfloat16*>(&w0_raw);
    const __nv_bfloat16* p1 = reinterpret_cast<const __nv_bfloat16*>(&w1_raw);

    uint4 o0_raw, o1_raw;
    __nv_bfloat16* o0 = reinterpret_cast<__nv_bfloat16*>(&o0_raw);
    __nv_bfloat16* o1 = reinterpret_cast<__nv_bfloat16*>(&o1_raw);
    float vmax = 0.0f;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        const __nv_bfloat16 r0 = __float2bfloat16(__bfloat162float(p0[j]) - sm_w0[rl][cl + j]);
        const __nv_bfloat16 r1 = __float2bfloat16(__bfloat162float(p1[j]) - sm_w0[rl][cl + 8 + j]);
        o0[j] = r0;
        o1[j] = r1;
        vmax = fmaxf(vmax, fmaxf(fabsf(__bfloat162float(r0)), fabsf(__bfloat162float(r1))));
    }
    *reinterpret_cast<uint4*>(W_res_bf + off)     = o0_raw;
    *reinterpret_cast<uint4*>(W_res_bf + off + 8) = o1_raw;

    if (gw1_out != nullptr) {
        #pragma unroll
        for (int mask = 16; mask > 0; mask >>= 1) {
            vmax = fmaxf(vmax, __shfl_down_sync(0xFFFFFFFFu, vmax, mask));
        }
        __shared__ float sm_red[8];
        const int lane = tx & 31;
        const int wid  = tx >> 5;
        if (lane == 0) sm_red[wid] = vmax;
        __syncthreads();
        if (wid == 0) {
            float val = (lane < 8) ? sm_red[lane] : 0.0f;
            #pragma unroll
            for (int mask = 4; mask > 0; mask >>= 1) {
                val = fmaxf(val, __shfl_down_sync(0xFFFFFFFFu, val, mask));
            }
            if (lane == 0) {
                const float sc = isfinite(val) ? fmaxf(val * (1.0f / 2048.0f), 1e-24f) : 1.0f;
                atomicMax(reinterpret_cast<unsigned int*>(gw1_out), __float_as_uint(sc));
            }
        }
    }
}

// ============================================================================
// 4. Fused `dH` Spike Finalizer + `H_scaled` Row-Absorption for NVFP4!
//    - Uses INDEPENDENT exact *1024 Astra Zero-Sum scales:
//        * `rs_R = T / s_R` from `q_sum_r_u64` -> drives `dh_out` (`dH` row-sum == 0!)
//        * `rs_C = T / s_C` from `q_sum_c_u64` -> drives `h_scaled_bf` (`dW` row-sum == 0!)
//      (Falls back to shared `rs_C = rs_R` if `q_sum_c_u64 == nullptr` for clean A/B!)
//    - Emits `g_hs_out = amax(BF16(H_scaled)) / 2048.0f` directly on GPU (ZERO host sync!)
//    - Supports BOTH fused (dh_out != nullptr) and need_w-only (dh_out == nullptr) with 100% identical math!
//    - Supports arbitrary D % 8 == 0 (including D > 2048) and optional debug rs_r_out / rs_c_out!
// ============================================================================
__global__ void __launch_bounds__(256) p415_head_dh_and_hscale_nvfp4_kernel(
    const __nv_bfloat16* __restrict__ dh_tail_bf,       // [N_c, D] (optional if dh_out == nullptr)
    const __nv_bfloat16* __restrict__ h_bf,             // [N_c, D]
    const __nv_bfloat16* __restrict__ W_bf,             // [V, D]
    const int32_t*       __restrict__ targets,          // [N_c]
    const float*         __restrict__ py_val,           // [N_c]
    const int32_t*       __restrict__ top1_idx,         // [N_c]
    const float*         __restrict__ top1_val,         // [N_c]
    const float*         __restrict__ row_s,            // [N_c]
    const unsigned long long* __restrict__ q_sum_r_u64, // [N_c] exact *1024 mass for Q (dH)
    const unsigned long long* __restrict__ q_sum_c_u64, // [N_c] optional exact *1024 mass for QT (dW)
    __nv_bfloat16*       __restrict__ dh_out,           // [N_c, D] (optional)
    __nv_bfloat16*       __restrict__ h_scaled_bf,      // [N_c, D] (optional)
    float*               __restrict__ ghs_out,          // [1] amax(BF16(h_scaled)) / 2048.0f
    float*               __restrict__ rs_r_out,         // [N_c] optional debug actual rs_r
    float*               __restrict__ rs_c_out,         // [N_c] optional debug actual rs_c
    int N_c, int D, int V, float inv_N, float q_sum_inv_unit
) {
    const int row = blockIdx.x;
    if (row >= N_c) return;

    const int32_t yr = targets[row];
    const bool valid_y = (yr >= 0 && yr < V);
    const int32_t t1 = top1_idx[row];
    const float py_v = valid_y ? py_val[row] : 0.0f;
    const float cy = valid_y ? (py_v - 1.0f) : 0.0f;
    const float c1 = (valid_y && t1 >= 0 && t1 < V) ? top1_val[row] : 0.0f;
    const float rs_raw = valid_y ? row_s[row] : 0.0f;
    // Exact negative of executed FP32 spike sum -> 0 tail injected when tail_mass <= 0 or invalid target!
    const double tail_mass_d = -(static_cast<double>(cy) + static_cast<double>(c1));
    float rs_r = 0.0f;
    float rs_c = 0.0f;
    if (valid_y && tail_mass_d > 0.0) {
        const double raw_d = static_cast<double>(rs_raw);
        rs_r = rs_raw;
        if (q_sum_r_u64 != nullptr) {
            const uint64_t mr = static_cast<uint64_t>(q_sum_r_u64[row]);
            if (mr > 0ULL) {
                const double qs_r = static_cast<double>(mr) * static_cast<double>(q_sum_inv_unit);
                rs_r = static_cast<float>(fmin(fmax(tail_mass_d / qs_r, raw_d * 0.1), raw_d * 10.0));
            }
        }
        if (q_sum_c_u64 != nullptr) {
            rs_c = rs_raw;
            const uint64_t mc = static_cast<uint64_t>(q_sum_c_u64[row]);
            if (mc > 0ULL) {
                const double qs_c = static_cast<double>(mc) * static_cast<double>(q_sum_inv_unit);
                rs_c = static_cast<float>(fmin(fmax(tail_mass_d / qs_c, raw_d * 0.1), raw_d * 10.0));
            }
        } else {
            rs_c = rs_r;
        }
    }
    if (threadIdx.x == 0) {
        if (rs_r_out != nullptr) rs_r_out[row] = rs_r;
        if (rs_c_out != nullptr) rs_c_out[row] = rs_c;
    }

    const bool do_dh = (dh_out != nullptr && dh_tail_bf != nullptr);
    const bool do_hs = (h_scaled_bf != nullptr);
    float vmax_hs = 0.0f;
    const int stride_col = blockDim.x << 3;
    for (int col = threadIdx.x << 3; col + 8 <= D; col += stride_col) {
        const int64_t off = static_cast<int64_t>(row) * D + col;
        if (do_dh) {
            if (valid_y) {
                const uint4 dt_r = *reinterpret_cast<const uint4*>(dh_tail_bf + off);
                const __nv_bfloat16* dtp = reinterpret_cast<const __nv_bfloat16*>(&dt_r);
                const uint4 wy_r = *reinterpret_cast<const uint4*>(W_bf + static_cast<int64_t>(yr) * D + col);
                uint4 w1_r = make_uint4(0u, 0u, 0u, 0u);
                if (c1 != 0.0f && t1 >= 0 && t1 < V) {
                    w1_r = *reinterpret_cast<const uint4*>(W_bf + static_cast<int64_t>(t1) * D + col);
                }
                const __nv_bfloat16* wyp = reinterpret_cast<const __nv_bfloat16*>(&wy_r);
                const __nv_bfloat16* w1p = reinterpret_cast<const __nv_bfloat16*>(&w1_r);

                uint4 dh_v;
                __nv_bfloat16* dho = reinterpret_cast<__nv_bfloat16*>(&dh_v);
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const float v = __bfloat162float(dtp[j]) * rs_r
                                  + cy * __bfloat162float(wyp[j])
                                  + c1 * __bfloat162float(w1p[j]);
                    dho[j] = __float2bfloat16(v * inv_N);
                }
                *reinterpret_cast<uint4*>(dh_out + off) = dh_v;
            } else {
                *reinterpret_cast<uint4*>(dh_out + off) = make_uint4(0u, 0u, 0u, 0u);
            }
        }

        if (do_hs) {
            if (valid_y && rs_c != 0.0f) {
                const uint4 h_r = *reinterpret_cast<const uint4*>(h_bf + off);
                const __nv_bfloat16* hp = reinterpret_cast<const __nv_bfloat16*>(&h_r);
                uint4 hs_v;
                __nv_bfloat16* hso = reinterpret_cast<__nv_bfloat16*>(&hs_v);
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const __nv_bfloat16 hsb = __float2bfloat16(__bfloat162float(hp[j]) * rs_c);
                    hso[j] = hsb;
                    vmax_hs = fmaxf(vmax_hs, fabsf(__bfloat162float(hsb)));
                }
                *reinterpret_cast<uint4*>(h_scaled_bf + off) = hs_v;
            } else {
                *reinterpret_cast<uint4*>(h_scaled_bf + off) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
    }
    if (ghs_out != nullptr && h_scaled_bf != nullptr) {
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            vmax_hs = fmaxf(vmax_hs, __shfl_down_sync(0xFFFFFFFFu, vmax_hs, off));
        }
        __shared__ float sm_hs[8];
        const int lane = threadIdx.x & 31;
        const int wid  = threadIdx.x >> 5;
        if (lane == 0) sm_hs[wid] = vmax_hs;
        __syncthreads();
        if (wid == 0) {
            float val = (lane < (blockDim.x >> 5)) ? sm_hs[lane] : 0.0f;
            #pragma unroll
            for (int off = 4; off > 0; off >>= 1) {
                val = fmaxf(val, __shfl_down_sync(0xFFFFFFFFu, val, off));
            }
            if (lane == 0) {
                const float sc = isfinite(val) ? fmaxf(val * (1.0f / 2048.0f), 1e-24f) : 1.0f;
                atomicMax(reinterpret_cast<unsigned int*>(ghs_out), __float_as_uint(sc));
            }
        }
    }
}

// Coalesced BF16 -> FP32 scaled accumulate helper (fallback if cuBLASLt NVFP4 requires BF16 output)
__global__ void __launch_bounds__(256) p415_bf16_scale_accum_f32_kernel(
    const __nv_bfloat16* __restrict__ src_bf,
    float*               __restrict__ dst_f32,
    int64_t n_elems, float scale, bool accum
) {
    const int64_t idx8 = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t base = idx8 << 3;
    if (base + 8 > n_elems) return;
    const uint4 r = *reinterpret_cast<const uint4*>(src_bf + base);
    const __nv_bfloat16* p = reinterpret_cast<const __nv_bfloat16*>(&r);
    float4* d0 = reinterpret_cast<float4*>(dst_f32 + base);
    float4* d1 = reinterpret_cast<float4*>(dst_f32 + base + 4);
    if (accum) {
        const float4 a0 = *d0, a1 = *d1;
        *d0 = make_float4(fmaf(__bfloat162float(p[0]), scale, a0.x),
                          fmaf(__bfloat162float(p[1]), scale, a0.y),
                          fmaf(__bfloat162float(p[2]), scale, a0.z),
                          fmaf(__bfloat162float(p[3]), scale, a0.w));
        *d1 = make_float4(fmaf(__bfloat162float(p[4]), scale, a1.x),
                          fmaf(__bfloat162float(p[5]), scale, a1.y),
                          fmaf(__bfloat162float(p[6]), scale, a1.z),
                          fmaf(__bfloat162float(p[7]), scale, a1.w));
    } else {
        *d0 = make_float4(__bfloat162float(p[0]) * scale,
                          __bfloat162float(p[1]) * scale,
                          __bfloat162float(p[2]) * scale,
                          __bfloat162float(p[3]) * scale);
        *d1 = make_float4(__bfloat162float(p[4]) * scale,
                          __bfloat162float(p[5]) * scale,
                          __bfloat162float(p[6]) * scale,
                          __bfloat162float(p[7]) * scale);
    }
}

__global__ void p415_scale_dev_scalar_kernel(const float* __restrict__ in_s, float mult, float* __restrict__ out_s) {
    if (threadIdx.x == 0 && blockIdx.x == 0) out_s[0] = in_s[0] * mult;
}

// ============================================================================
// 5. Global-Scale E5M2 Baseline (modded-nanoGPT style, NO spike-split, NO row-scale!)
//    Used ONLY as a fair scientific ablation baseline against our Spike-Split E4M3 & NVFP4!
// ============================================================================
__device__ __forceinline__ uint16_t cvt_f32x2_to_e5m2x2(float lo, float hi) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
    uint16_t out;
    asm volatile("cvt.rn.satfinite.e5m2x2.f32 %0, %1, %2;" : "=h"(out) : "f"(hi), "f"(lo));
    return out;
#else
    return 0;
#endif
}

__global__ void __launch_bounds__(256) p415_ce_global_e5m2_dual_128x64_kernel(
    const __nv_bfloat16* __restrict__ logits,   // [N_c, V]
    const int32_t*       __restrict__ targets,  // [N_c]
    const float*         __restrict__ row_lse,  // [N_c] (from Pass 1: row_loss + ly!)
    uint8_t*             __restrict__ g_e5,     // [N_c, V] (float8_e5m2, scaled by grad_scale)
    uint8_t*             __restrict__ g_e5_t,   // [V, N_c]
    int N_c, int V, float grad_scale
) {
    constexpr float kLog2E = 1.44269504088896340736f;
    __shared__ uint32_t sm_u32[128 * 16];
    __shared__ float    s_lse[128];
    __shared__ int32_t  s_y[128];

    const int tx = threadIdx.x;
    const int c0 = blockIdx.x * 64;
    const int r0 = blockIdx.y * 128;
    if (tx < 128) {
        const int r = r0 + tx;
        if (r < N_c) { s_lse[tx] = row_lse[r]; s_y[tx] = targets[r]; }
        else         { s_lse[tx] = 1e30f;      s_y[tx] = -1; }
    }
    __syncthreads();

    const int lrow = tx >> 2;
    const int lcol = (tx & 3) * 16;
    const int w0   = lcol >> 2;
    const int col  = c0 + lcol;

    #pragma unroll
    for (int half = 0; half < 2; ++half) {
        const int rl = lrow + half * 64;
        const int r  = r0 + rl;
        uint4 q = make_uint4(0u, 0u, 0u, 0u);
        if (r < N_c && (col + 16) <= V) {
            const int32_t yr = s_y[rl];
            if (yr >= 0 && yr < V) {
                const float lse_r = s_lse[rl];
                const __nv_bfloat16* src = logits + static_cast<int64_t>(r) * V + col;
                const uint4 raw0 = *reinterpret_cast<const uint4*>(src);
                const uint4 raw1 = *reinterpret_cast<const uint4*>(src + 8);
                const __nv_bfloat16* b0 = reinterpret_cast<const __nv_bfloat16*>(&raw0);
                const __nv_bfloat16* b1 = reinterpret_cast<const __nv_bfloat16*>(&raw1);
                uint16_t* qp = reinterpret_cast<uint16_t*>(&q);
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int cc0 = col + 2 * j, cc1 = cc0 + 1;
                    float v0 = exp2f((__bfloat162float(b0[2 * j])     - lse_r) * kLog2E) - (cc0 == yr ? 1.0f : 0.0f);
                    float v1 = exp2f((__bfloat162float(b0[2 * j + 1]) - lse_r) * kLog2E) - (cc1 == yr ? 1.0f : 0.0f);
                    qp[j] = cvt_f32x2_to_e5m2x2(v0 * grad_scale, v1 * grad_scale);
                }
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int cc0 = col + 8 + 2 * j, cc1 = cc0 + 1;
                    float v0 = exp2f((__bfloat162float(b1[2 * j])     - lse_r) * kLog2E) - (cc0 == yr ? 1.0f : 0.0f);
                    float v1 = exp2f((__bfloat162float(b1[2 * j + 1]) - lse_r) * kLog2E) - (cc1 == yr ? 1.0f : 0.0f);
                    qp[4 + j] = cvt_f32x2_to_e5m2x2(v0 * grad_scale, v1 * grad_scale);
                }
            }
            *reinterpret_cast<uint4*>(g_e5 + static_cast<int64_t>(r) * V + col) = q;
        }
        const int sw = ((rl >> 4) & 7) ^ ((rl >> 1) & 3);
        uint32_t* row_p = &sm_u32[rl * 16];
        row_p[(w0 + 0) ^ sw] = q.x;
        row_p[(w0 + 1) ^ sw] = q.y;
        row_p[(w0 + 2) ^ sw] = q.z;
        row_p[(w0 + 3) ^ sw] = q.w;
    }
    __syncthreads();

    const int lk0 = tx >> 3;
    const int lm  = (tx & 7) * 16;
    #pragma unroll
    for (int kh = 0; kh < 2; ++kh) {
        const int lk = lk0 + kh * 32;
        const int c = c0 + lk;
        if (c < V && (r0 + lm + 16) <= N_c) {
            const int w = lk >> 2;
            const int bo = lk & 3;
            const uint32_t sel_bo = static_cast<uint32_t>(bo | ((4 + bo) << 4));
            uint4 q;
            uint32_t* qw = reinterpret_cast<uint32_t*>(&q);
            #pragma unroll
            for (int g = 0; g < 4; ++g) {
                const int r_g = lm + g * 4;
                const uint32_t u0 = sm_u32[(r_g + 0) * 16 + (w ^ (((r_g + 0) >> 4) & 7) ^ (((r_g + 0) >> 1) & 3))];
                const uint32_t u1 = sm_u32[(r_g + 1) * 16 + (w ^ (((r_g + 1) >> 4) & 7) ^ (((r_g + 1) >> 1) & 3))];
                const uint32_t u2 = sm_u32[(r_g + 2) * 16 + (w ^ (((r_g + 2) >> 4) & 7) ^ (((r_g + 2) >> 1) & 3))];
                const uint32_t u3 = sm_u32[(r_g + 3) * 16 + (w ^ (((r_g + 3) >> 4) & 7) ^ (((r_g + 3) >> 1) & 3))];
                const uint32_t p01 = __byte_perm(u0, u1, sel_bo);
                const uint32_t p23 = __byte_perm(u2, u3, sel_bo);
                qw[g] = __byte_perm(p01, p23, 0x5410u);
            }
            *reinterpret_cast<uint4*>(g_e5_t + static_cast<int64_t>(c) * N_c + r0 + lm) = q;
        }
    }
}

// Compute exact row_lse [N_c] + row_loss [N_c] for Global E5M2 baseline
__global__ void __launch_bounds__(256, 4) p415_ce_lse_only_kernel(
    const __nv_bfloat16* __restrict__ logits,
    const int32_t*       __restrict__ targets,
    float*               __restrict__ row_loss,
    float*               __restrict__ row_lse,
    int N_c, int V
) {
    constexpr float kLog2E = 1.44269504088896340736f;
    __shared__ float s_rm[8], s_se[8];
    const int row = blockIdx.x;
    if (row >= N_c) return;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const __nv_bfloat16* rp = logits + static_cast<int64_t>(row) * V;
    float loc_m = -1e30f, loc_s = 0.0f;
    const int n_vec16 = V >> 4;
    for (int vi = tid; vi < n_vec16; vi += 256) {
        const int c0 = vi << 4;
        const uint4 raw0 = *reinterpret_cast<const uint4*>(rp + c0);
        const uint4 raw1 = *reinterpret_cast<const uint4*>(rp + c0 + 8);
        const __nv_bfloat16* p0 = reinterpret_cast<const __nv_bfloat16*>(&raw0);
        const __nv_bfloat16* p1 = reinterpret_cast<const __nv_bfloat16*>(&raw1);
        float vals[16], vmax = -1e30f;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            vals[j] = __bfloat162float(p0[j]);
            vals[8 + j] = __bfloat162float(p1[j]);
            vmax = fmaxf(vmax, fmaxf(vals[j], vals[8 + j]));
        }
        if (vmax > loc_m) { loc_s *= exp2f((loc_m - vmax) * kLog2E); loc_m = vmax; }
        float ds = 0.0f;
        #pragma unroll
        for (int j = 0; j < 16; ++j) ds += exp2f((vals[j] - loc_m) * kLog2E);
        loc_s += ds;
    }
    #pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) {
        const float om = __shfl_xor_sync(0xFFFFFFFFu, loc_m, mask);
        const float os = __shfl_xor_sync(0xFFFFFFFFu, loc_s, mask);
        const float nm = fmaxf(loc_m, om);
        loc_s = loc_s * exp2f((loc_m - nm) * kLog2E) + os * exp2f((om - nm) * kLog2E);
        loc_m = nm;
    }
    if (lane == 0) { s_rm[warp] = loc_m; s_se[warp] = loc_s; }
    __syncthreads();
    if (warp == 0) {
        float rm = (lane < 8) ? s_rm[lane] : -1e30f;
        float se = (lane < 8) ? s_se[lane] : 0.0f;
        #pragma unroll
        for (int mask = 4; mask > 0; mask >>= 1) {
            const float om = __shfl_xor_sync(0xFFFFFFFFu, rm, mask);
            const float os = __shfl_xor_sync(0xFFFFFFFFu, se, mask);
            const float nm = fmaxf(rm, om);
            se = se * exp2f((rm - nm) * kLog2E) + os * exp2f((om - nm) * kLog2E);
            rm = nm;
        }
        if (lane == 0) {
            const int32_t y = targets[row];
            const bool valid_y = (y >= 0 && y < V);
            const float log_se = logf(fmaxf(se, 1.0f));
            if (valid_y) {
                const float ly = __bfloat162float(rp[y]);
                row_lse[row] = rm + log_se;
                row_loss[row] = fmaxf((rm - ly) + log_se, 0.0f);
            } else {
                row_lse[row] = 1e30f;
                row_loss[row] = 0.0f;
            }
        }
    }
}

}  // namespace p415
