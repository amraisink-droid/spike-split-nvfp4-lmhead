#pragma once

#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <cmath>

namespace p415_mxfp8 {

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
// 0. Blackwell `sm_120a` Inline-PTX E4M3 + Power-of-Two `UE8M0` Scale Helpers
//    Exact round-up power-of-two scale d = 2^(e - 127) satisfying:
//      224 * d < max(amax, 2^-126 * 448) <= 448 * d
//    with e clamped to [1, 253] so both `scale` and `inv_scale` are normal
//    exact FP32 powers of two (`scale * inv_scale == 1.0f`, zero overflow/NaN).
// ============================================================================

__device__ __forceinline__ void ue8m0_scale_from_amax(
    float amax, uint8_t& e_u8, float& scale, float& inv_scale
) {
    if (!(amax > 1e-35f)) {
        e_u8 = 127u;
        scale = 1.0f;
        inv_scale = 0.0f;
        return;
    }
    const float need = fmaxf(amax * (1.0f / 448.0f), 0x1p-126f);
    const uint32_t bits = __float_as_uint(need);
    uint32_t e = (bits + 0x7FFFFFu) >> 23;
    if (e < 1u) e = 1u;
    if (e > 253u) e = 253u;
    e_u8 = static_cast<uint8_t>(e);
    scale = __uint_as_float(e << 23);
    inv_scale = __uint_as_float((254u - e) << 23);
}

__device__ __forceinline__ uint16_t ptx_cvt_e4m3x2(float lo, float hi) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
    uint16_t out;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(out) : "f"(hi), "f"(lo));
    return out;
#else
    __nv_fp8_e4m3 a(lo), b(hi);
    return static_cast<uint16_t>(a.__x) | (static_cast<uint16_t>(b.__x) << 8);
#endif
}

__device__ __forceinline__ float2 ptx_e4m3x2_to_f32x2(uint16_t packed) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
    uint32_t h2_u32;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h2_u32) : "h"(packed));
    __half2 h2 = *reinterpret_cast<__half2*>(&h2_u32);
    return __half22float2(h2);
#else
    __nv_fp8_e4m3 a, b;
    a.__x = static_cast<uint8_t>(packed & 0xFFu);
    b.__x = static_cast<uint8_t>(packed >> 8);
    return make_float2(static_cast<float>(a), static_cast<float>(b));
#endif
}

// ============================================================================
// 1. Pass 1: Fast-Reject Top-3 + Online Softmax + `CE - H(P)` (`c_max = 384.0f`)
// ============================================================================
__global__ void __launch_bounds__(256, 4) mxfp8_ce_row_stats_kernel(
    const __nv_bfloat16* __restrict__ logits,     // [N_c, V]
    const int32_t*       __restrict__ targets,    // [N_c]
    float*               __restrict__ row_loss,   // [N_c]
    float*               __restrict__ row_dlog_a, // [N_c]
    float*               __restrict__ py_out,     // [N_c]
    int32_t*             __restrict__ top1_idx,   // [N_c]
    float*               __restrict__ top1_val,   // [N_c]
    float*               __restrict__ row_s_out,  // [N_c]
    float*               __restrict__ shift_out,  // [N_c]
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

                const float tail_lmax = (y == fin.i1) ? fin.v2 : fin.v1;
                const float p_tail_max = static_cast<float>(
                    exp(static_cast<double>(tail_lmax) - static_cast<double>(rm)) * inv_se_d
                );
                row_s_out[row] = fmaxf(p_tail_max / c_max, 1e-30f);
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
// 2. Pass 2: 1-Pass Dual-Layout `1x32 UE8M0-MXFP8` Tail Quantizer +
//    Direct `128x4` Scale Swizzle + Dual FP64 Zero-Sum Mass Accumulators!
//    - Grid: (V / 64, N_c / 64), Block: 128 threads (4 warps).
//    - Each thread owns 1 exact 32-element block in Phase 1 (Q) and Phase 2 (Q^T).
//    - Stages exact FP32 tail in SMEM `sm_q[64][65]` (16.6 KiB) -> ZERO FP16 underflow!
// ============================================================================
__global__ void __launch_bounds__(128, 4) mxfp8_ce_dual_64x64_kernel(
    const __nv_bfloat16* __restrict__ logits,      // [N_c, V]
    const int32_t*       __restrict__ targets,     // [N_c]
    const int32_t*       __restrict__ top1_idx,    // [N_c]
    const float*         __restrict__ shift_in,    // [N_c]
    uint8_t*             __restrict__ q_e4,        // [N_c, V] (E4M3)
    uint8_t*             __restrict__ q_sf,        // [N_c, V/32] 128x4 swizzled UE8M0
    uint8_t*             __restrict__ qt_e4,       // [V, N_c] (E4M3)
    uint8_t*             __restrict__ qt_sf,       // [V, N_c/32] 128x4 swizzled UE8M0
    double*              __restrict__ q_sum_r_f64, // [N_c] optional FP64 mass for Q (dH)
    double*              __restrict__ q_sum_c_f64, // [N_c] optional FP64 mass for QT (dW)
    int N_c, int V
) {
    constexpr float kLog2E = 1.44269504088896340736f;
    __shared__ float   sm_q[64][65];
    __shared__ double  sm_c_warp[4][64];
    __shared__ float   s_sh[64];
    __shared__ int32_t s_y[64];
    __shared__ int32_t s_t1[64];

    const int tx = threadIdx.x;
    const int c0 = blockIdx.x * 64;
    const int r0 = blockIdx.y * 64;

    if (tx < 64) {
        const int r = r0 + tx;
        s_sh[tx] = shift_in[r];
        s_y[tx]  = targets[r];
        s_t1[tx] = top1_idx[r];
    }
    __syncthreads();

    // ---- Phase 1: Row-Major Q [N_c, V] (1x32 UE8M0 blocks along V) ----
    const int rl   = tx >> 1;          // 0..63
    const int kb_l = tx & 1;           // 0..1
    const int r    = r0 + rl;
    const int col  = c0 + (kb_l << 5); // c0 + 0 or c0 + 32
    const int64_t row_off = static_cast<int64_t>(r) * V + col;

    const int32_t yr = s_y[rl];
    const int32_t t1 = s_t1[rl];
    const bool valid_y = (yr >= 0 && yr < V);

    float qv[32];
    if (__builtin_expect(valid_y, 1)) {
        const float neg_sh = -s_sh[rl];
        const bool no_spike = ((yr < col || yr >= col + 32) && (t1 < col || t1 >= col + 32));
        #pragma unroll
        for (int g = 0; g < 4; ++g) {
            const uint4 raw = *reinterpret_cast<const uint4*>(logits + row_off + g * 8);
            const __nv_bfloat16* p = reinterpret_cast<const __nv_bfloat16*>(&raw);
            if (__builtin_expect(no_spike, 1)) {
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    qv[g * 8 + j] = exp2f(fmaf(__bfloat162float(p[j]), kLog2E, neg_sh));
                }
            } else {
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const int cc = col + g * 8 + j;
                    qv[g * 8 + j] = (cc == yr || cc == t1) ? 0.0f : exp2f(fmaf(__bfloat162float(p[j]), kLog2E, neg_sh));
                }
            }
        }
    } else {
        #pragma unroll
        for (int j = 0; j < 32; ++j) qv[j] = 0.0f;
    }

    // Stage exact FP32 tail into SMEM for Phase 2 transpose
    const int sm_col0 = kb_l << 5;
    #pragma unroll
    for (int j = 0; j < 32; ++j) {
        sm_q[rl][sm_col0 + j] = qv[j];
    }

    float amax = 0.0f;
    #pragma unroll
    for (int j = 0; j < 32; ++j) amax = fmaxf(amax, qv[j]);

    uint8_t e_u8;
    float sc, inv_sc;
    ue8m0_scale_from_amax(amax, e_u8, sc, inv_sc);

    uint4 out0, out1;
    uint16_t* p0 = reinterpret_cast<uint16_t*>(&out0);
    uint16_t* p1 = reinterpret_cast<uint16_t*>(&out1);
    float bsum = 0.0f;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        const uint16_t h0 = ptx_cvt_e4m3x2(qv[2 * j] * inv_sc, qv[2 * j + 1] * inv_sc);
        const uint16_t h1 = ptx_cvt_e4m3x2(qv[16 + 2 * j] * inv_sc, qv[16 + 2 * j + 1] * inv_sc);
        p0[j] = h0;
        p1[j] = h1;
        if (q_sum_r_f64 != nullptr) {
            const float2 f0 = ptx_e4m3x2_to_f32x2(h0);
            const float2 f1 = ptx_e4m3x2_to_f32x2(h1);
            bsum += (f0.x + f0.y) + (f1.x + f1.y);
        }
    }
    *reinterpret_cast<uint4*>(q_e4 + row_off)      = out0;
    *reinterpret_cast<uint4*>(q_e4 + row_off + 16) = out1;
    q_sf[cu_swizzle_128x4(r, col >> 5, V >> 7)] = e_u8;

    if (q_sum_r_f64 != nullptr) {
        double mass_r = static_cast<double>(bsum) * static_cast<double>(sc);
        mass_r += __shfl_xor_sync(0xFFFFFFFFu, mass_r, 1);
        if ((tx & 1) == 0 && mass_r > 0.0) {
            atomicAdd(q_sum_r_f64 + r, mass_r);
        }
    }

    __syncthreads();

    // ---- Phase 2: Transposed QT [V, N_c] (1x32 UE8M0 blocks along N_c) ----
    const int cl   = tx >> 1;          // 0..63 vocab col -> row of QT
    const int rb_l = tx & 1;           // 0..1  32-token block along N_c
    const int c_gl = c0 + cl;
    const int r_gl = r0 + (rb_l << 5);
    const int rr0  = rb_l << 5;

    float tv[32];
    float tamax = 0.0f;
    #pragma unroll
    for (int j = 0; j < 32; ++j) {
        const float v = sm_q[rr0 + j][cl];
        tv[j] = v;
        tamax = fmaxf(tamax, v);
    }

    uint8_t te_u8;
    float tsc, tinv_sc;
    ue8m0_scale_from_amax(tamax, te_u8, tsc, tinv_sc);

    uint4 tout0, tout1;
    uint16_t* tp0 = reinterpret_cast<uint16_t*>(&tout0);
    uint16_t* tp1 = reinterpret_cast<uint16_t*>(&tout1);
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        tp0[j] = ptx_cvt_e4m3x2(tv[2 * j] * tinv_sc, tv[2 * j + 1] * tinv_sc);
        tp1[j] = ptx_cvt_e4m3x2(tv[16 + 2 * j] * tinv_sc, tv[16 + 2 * j + 1] * tinv_sc);
    }
    const int64_t qt_off = static_cast<int64_t>(c_gl) * N_c + r_gl;
    *reinterpret_cast<uint4*>(qt_e4 + qt_off)      = tout0;
    *reinterpret_cast<uint4*>(qt_e4 + qt_off + 16) = tout1;
    qt_sf[cu_swizzle_128x4(c_gl, r_gl >> 5, N_c >> 7)] = te_u8;

    // Exact FP64 per-row mass for QT (dW layout) — ZERO shared atomics!
    if (q_sum_c_f64 != nullptr) {
        const int wid  = tx >> 5;  // 0..3
        const int lane = tx & 31;
        const double tsc_d = static_cast<double>(tsc);
        #pragma unroll
        for (int p = 0; p < 16; ++p) {
            const uint16_t pk = (p < 8) ? tp0[p] : tp1[p - 8];
            const float2 f2 = ptx_e4m3x2_to_f32x2(pk);
            double v0 = static_cast<double>(f2.x) * tsc_d;
            double v1 = static_cast<double>(f2.y) * tsc_d;
            v0 += __shfl_xor_sync(0xFFFFFFFFu, v0, 2);
            v0 += __shfl_xor_sync(0xFFFFFFFFu, v0, 4);
            v0 += __shfl_xor_sync(0xFFFFFFFFu, v0, 8);
            v0 += __shfl_xor_sync(0xFFFFFFFFu, v0, 16);
            v1 += __shfl_xor_sync(0xFFFFFFFFu, v1, 2);
            v1 += __shfl_xor_sync(0xFFFFFFFFu, v1, 4);
            v1 += __shfl_xor_sync(0xFFFFFFFFu, v1, 8);
            v1 += __shfl_xor_sync(0xFFFFFFFFu, v1, 16);
            if (lane < 2) {
                sm_c_warp[wid][rr0 + 2 * p]     = v0;
                sm_c_warp[wid][rr0 + 2 * p + 1] = v1;
            }
        }
        __syncthreads();
        if (tx < 64) {
            const double tot = sm_c_warp[0][tx] + sm_c_warp[1][tx] + sm_c_warp[2][tx] + sm_c_warp[3][tx];
            if (tot > 0.0) {
                atomicAdd(q_sum_c_f64 + r0 + tx, tot);
            }
        }
    }
}

// ============================================================================
// 3. Fast [64x64] SMEM Transpose + `1x32 UE8M0-MXFP8` Quantizer (ZERO global scale!)
//    - Converts BF16 X [M, K] -> transposed XT_e4 [K, M] + 128x4 swizzled XT_sf [K, M/32]
//    - Used for BOTH cached W^T [D, V] and dynamic Row-Absorbed (S H)^T [D, N_c].
//    - Zero SMEM bank conflicts on BOTH load and transpose phases!
// ============================================================================
__global__ void __launch_bounds__(128, 4) mxfp8_quant_t_64x64_kernel(
    const __nv_bfloat16* __restrict__ X,     // [M, K] (M%128==0, K%128==0)
    uint8_t*             __restrict__ xt_e4, // [K, M] (E4M3)
    uint8_t*             __restrict__ xt_sf, // [K, M/32] 128x4 swizzled UE8M0
    int M, int K
) {
    __shared__ float sm_x[64][65];
    const int tx = threadIdx.x;
    const int k0 = blockIdx.x * 64;
    const int m0 = blockIdx.y * 64;

    // Phase 1: Coalesced load 32 BF16 per thread into sm_x[64][65] (0 bank conflicts)
    const int kb_l = tx >> 6;          // 0 or 1
    const int rl   = tx & 63;          // 0..63
    const int cl   = kb_l << 5;        // 0 or 32
    const int64_t src_off = static_cast<int64_t>(m0 + rl) * K + k0 + cl;
    #pragma unroll
    for (int g = 0; g < 4; ++g) {
        const uint4 raw = *reinterpret_cast<const uint4*>(X + src_off + g * 8);
        const __nv_bfloat16* p = reinterpret_cast<const __nv_bfloat16*>(&raw);
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            sm_x[rl][cl + g * 8 + j] = __bfloat162float(p[j]);
        }
    }
    __syncthreads();

    // Phase 2: Transpose quantize 32 M-elements per thread along M (0 bank conflicts)
    const int mb_l  = tx >> 6;         // 0 or 1
    const int k_loc = tx & 63;         // 0..63
    const int k_gl  = k0 + k_loc;
    const int m_gl  = m0 + (mb_l << 5);
    const int rr0   = mb_l << 5;

    float v[32];
    float amax = 0.0f;
    #pragma unroll
    for (int j = 0; j < 32; ++j) {
        const float val = sm_x[rr0 + j][k_loc];
        v[j] = val;
        amax = fmaxf(amax, fabsf(val));
    }

    uint8_t e_u8;
    float sc, inv_sc;
    ue8m0_scale_from_amax(amax, e_u8, sc, inv_sc);

    uint4 o0, o1;
    uint16_t* p0 = reinterpret_cast<uint16_t*>(&o0);
    uint16_t* p1 = reinterpret_cast<uint16_t*>(&o1);
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        p0[j] = ptx_cvt_e4m3x2(v[2 * j] * inv_sc, v[2 * j + 1] * inv_sc);
        p1[j] = ptx_cvt_e4m3x2(v[16 + 2 * j] * inv_sc, v[16 + 2 * j + 1] * inv_sc);
    }
    const int64_t dst_off = static_cast<int64_t>(k_gl) * M + m_gl;
    *reinterpret_cast<uint4*>(xt_e4 + dst_off)      = o0;
    *reinterpret_cast<uint4*>(xt_e4 + dst_off + 16) = o1;
    xt_sf[cu_swizzle_128x4(k_gl, m_gl >> 5, M >> 7)] = e_u8;
}

// ============================================================================
// 4. Fused `dH` Spike Finalizer + `H_scaled` Row-Absorption for `UE8M0-MXFP8`!
//    - Consumes FP32 `dh_tail_f32` directly (0 intermediate BF16 truncation!) OR
//      optional BF16 `dh_tail_bf` fallback.
//    - Uses INDEPENDENT exact FP64 Dual-Zero-Sum (`rs_R` for dH, `rs_C` for dW).
//    - Emits `h_scaled_bf` (ZERO global scale `ghs` reduction needed!).
// ============================================================================
__global__ void __launch_bounds__(256) mxfp8_head_dh_and_hscale_kernel(
    const float*         __restrict__ dh_tail_f32,  // [N_c, D] optional FP32 tail
    const __nv_bfloat16* __restrict__ dh_tail_bf,   // [N_c, D] optional BF16 tail
    const __nv_bfloat16* __restrict__ h_bf,         // [N_c, D]
    const __nv_bfloat16* __restrict__ W_bf,         // [V, D]
    const int32_t*       __restrict__ targets,      // [N_c]
    const float*         __restrict__ py_val,       // [N_c]
    const int32_t*       __restrict__ top1_idx,     // [N_c]
    const float*         __restrict__ top1_val,     // [N_c]
    const float*         __restrict__ row_s,        // [N_c]
    const double*        __restrict__ q_sum_r_f64,  // [N_c] optional exact FP64 mass (Q)
    const double*        __restrict__ q_sum_c_f64,  // [N_c] optional exact FP64 mass (QT)
    __nv_bfloat16*       __restrict__ dh_out,       // [N_c, D] optional
    __nv_bfloat16*       __restrict__ h_scaled_bf,  // [N_c, D] optional
    float*               __restrict__ rs_r_out,     // [N_c] optional debug
    float*               __restrict__ rs_c_out,     // [N_c] optional debug
    int N_c, int D, int V, float inv_N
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
    const double tail_mass_d = -(static_cast<double>(cy) + static_cast<double>(c1));

    float rs_r = 0.0f;
    float rs_c = 0.0f;
    if (valid_y && tail_mass_d > 0.0) {
        const double raw_d = static_cast<double>(rs_raw);
        rs_r = rs_raw;
        if (q_sum_r_f64 != nullptr) {
            const double qs_r = q_sum_r_f64[row];
            if (qs_r > 0.0) {
                rs_r = static_cast<float>(fmin(fmax(tail_mass_d / qs_r, raw_d * 0.1), raw_d * 10.0));
            }
        }
        if (q_sum_c_f64 != nullptr) {
            rs_c = rs_raw;
            const double qs_c = q_sum_c_f64[row];
            if (qs_c > 0.0) {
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

    const bool do_dh = (dh_out != nullptr && (dh_tail_f32 != nullptr || dh_tail_bf != nullptr));
    const bool do_hs = (h_scaled_bf != nullptr);
    const int stride_col = blockDim.x << 3;
    for (int col = threadIdx.x << 3; col + 8 <= D; col += stride_col) {
        const int64_t off = static_cast<int64_t>(row) * D + col;
        if (do_dh) {
            if (valid_y) {
                float dtv[8];
                if (dh_tail_f32 != nullptr) {
                    const float4 f0 = *reinterpret_cast<const float4*>(dh_tail_f32 + off);
                    const float4 f1 = *reinterpret_cast<const float4*>(dh_tail_f32 + off + 4);
                    dtv[0] = f0.x; dtv[1] = f0.y; dtv[2] = f0.z; dtv[3] = f0.w;
                    dtv[4] = f1.x; dtv[5] = f1.y; dtv[6] = f1.z; dtv[7] = f1.w;
                } else {
                    const uint4 dt_r = *reinterpret_cast<const uint4*>(dh_tail_bf + off);
                    const __nv_bfloat16* dtp = reinterpret_cast<const __nv_bfloat16*>(&dt_r);
                    #pragma unroll
                    for (int j = 0; j < 8; ++j) dtv[j] = __bfloat162float(dtp[j]);
                }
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
                    const float v = dtv[j] * rs_r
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
                    hso[j] = __float2bfloat16(__bfloat162float(hp[j]) * rs_c);
                }
                *reinterpret_cast<uint4*>(h_scaled_bf + off) = hs_v;
            } else {
                *reinterpret_cast<uint4*>(h_scaled_bf + off) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
    }
}

__global__ void __launch_bounds__(256) mxfp8_head_dw_spike_add_kernel(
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

__global__ void __launch_bounds__(256) mxfp8_bf16_scale_accum_f32_kernel(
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

}  // namespace p415_mxfp8
