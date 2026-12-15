#!/usr/bin/env python3
"""
Standalone Blackwell `sm_120a` Native `UE8M0-MXFP8` (`1x32 VEC32_UE8M0`) Spike-Split LM-Head (`mxfp8_ops.py`).

Additive companion to `spike_split_lmhead/ops.py` (leaves all sealed v0.4 files byte-for-byte untouched).
Implements:
  - Exact BF16 forward logits (`F.linear`)
  - Exact FP32 `(y, top1)` spike bypass into `dH` and `dW`
  - 1-pass `64x64` SMEM Dual-Layout `E4M3 + 1x32 UE8M0` tail quantization (`c_max = 384.0f`, zero overflow)
  - Independent FP64 (`double`) Dual-Zero-Sum mass conservation (`rs_R` for `dH`, `rs_C` for `dW`)
  - Single-stage `1x32 UE8M0-MXFP8` transposed weight `W^T` (ONLY 1 `dH` GEMM + 1 `dW` GEMM per chunk!)
  - Native Blackwell cuBLASLt `CUBLASLT_MATMUL_MATRIX_SCALE_VEC32_UE8M0` with direct FP32 `dH_tail` & `dW` output
  - Unforgeable in-memory dispatch receipt proxy (`MXFP8InstrumentedProxy`) matching v0.4's contract.
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F

from . import ops as base_ops

_MXFP8_EXT: Any = None


def get_mxfp8_spike_split_ext(verbose: bool = False) -> Any:
    global _MXFP8_EXT
    if _MXFP8_EXT is not None:
        return _MXFP8_EXT
    if not torch.cuda.is_available():
        raise RuntimeError("spike_split_lmhead.mxfp8_ops requires a CUDA GPU (Blackwell sm_120a)")
    cap = torch.cuda.get_device_capability()
    if cap[0] < 12:
        raise RuntimeError(f"Native UE8M0-MXFP8 Spike-Split requires Blackwell sm_120a (cap >= 12.0), got {cap}")
    from torch.utils.cpp_extension import load

    csrc_dir = Path(__file__).resolve().parent.parent / "csrc"
    bdir = Path(os.environ.get("SPIKE_SPLIT_MXFP8_BUILD_DIR", "/tmp/spike_split_mxfp8_ue8m0_sm120a_build"))
    bdir.mkdir(parents=True, exist_ok=True)
    _MXFP8_EXT = load(
        name="spike_split_mxfp8_ue8m0_sm120a_ext",
        sources=[str(csrc_dir / "mxfp8_bindings.cpp"), str(csrc_dir / "mxfp8_launch.cu")],
        extra_include_paths=[str(csrc_dir)],
        extra_cflags=["-O3", "-std=c++20"],
        extra_cuda_cflags=[
            "-O3",
            "--use_fast_math",
            "-std=c++20",
            "-gencode=arch=compute_120a,code=sm_120a",
            "--ptxas-options=-v",
        ],
        extra_ldflags=["-lcuda", "-lcublasLt"],
        build_directory=str(bdir),
        verbose=verbose,
    )
    return _MXFP8_EXT


class MXFP8WeightCache:
    """Step-cached BF16 and single-stage `1x32 UE8M0-MXFP8` transposed views of LM-Head weight `W [V, D]`."""

    def __init__(self, ext: Optional[Any] = None):
        self._ext = ext
        self.w_bf: Optional[torch.Tensor] = None
        self.w_mxfp8_t: Optional[torch.Tensor] = None
        self.w_mxfp8_sf_t: Optional[torch.Tensor] = None
        self._dw_bf16_scratches: Dict[tuple, torch.Tensor] = {}

    def refresh(self, W: torch.Tensor) -> None:
        with torch.no_grad():
            wb = W.detach().to(torch.bfloat16).contiguous()
            self.w_bf = wb
            if not wb.is_cuda:
                return
            ext = self._ext if self._ext is not None else get_mxfp8_spike_split_ext()
            wt_e4, wt_sf = ext.quant_t_mxfp8(wb)
            self.w_mxfp8_t = wt_e4
            self.w_mxfp8_sf_t = wt_sf

    def get_dw_scratch(self, V: int, D: int, dev: torch.device) -> torch.Tensor:
        stream_ptr = int(torch.cuda.current_stream(dev).cuda_stream) if dev.type == "cuda" else 0
        key = (int(V), int(D), dev, stream_ptr)
        buf = self._dw_bf16_scratches.get(key)
        if buf is None:
            buf = torch.empty((V, D), device=dev, dtype=torch.bfloat16)
            self._dw_bf16_scratches[key] = buf
        return buf


class MXFP8InstrumentedProxy:
    """Read-only in-memory dispatch counter around `spike_split_mxfp8_ue8m0_sm120a_ext`."""

    def __init__(self, real_ext: Any):
        self._real = real_ext
        self._plan_cache: Dict[Tuple[int, int, int], bool] = {}
        self.total_ce_calls: int = 0
        self.total_gemm_calls: int = 0
        self.dh_gemm_calls: int = 0
        self.dw_gemm_calls: int = 0
        self.last_dh_native_fp32: Optional[bool] = None
        self.last_dw_native_fp32: Optional[bool] = None

    def query_plan_cached(self, M: int, N: int, K: int) -> bool:
        key = (int(M), int(N), int(K))
        v = self._plan_cache.get(key)
        if v is None:
            v = bool(self._real.mxfp8_plan_uses_native_fp32(int(M), int(N), int(K)))
            self._plan_cache[key] = v
        return v

    def __getattr__(self, name: str) -> Any:
        return getattr(self._real, name)

    def ce_spike_split_dual_mxfp8(self, lg, yc, zero_sum_renorm, independent_dw_zerosum):
        self.total_ce_calls += 1
        return self._real.ce_spike_split_dual_mxfp8(lg, yc, zero_sum_renorm, independent_dw_zerosum)

    def mxfp8_gemm(self, a_e4, a_sf, b_e4, b_sf, host_alpha, out_fp32, c_accum_opt, beta, bf16_scratch_opt):
        M, K = int(a_e4.shape[0]), int(a_e4.shape[1])
        N = int(b_e4.shape[0])
        is_native = self.query_plan_cached(M, N, K)
        self.total_gemm_calls += 1
        if K > M:
            self.dh_gemm_calls += 1
            self.last_dh_native_fp32 = is_native
        else:
            self.dw_gemm_calls += 1
            self.last_dw_native_fp32 = is_native
        return self._real.mxfp8_gemm(a_e4, a_sf, b_e4, b_sf, host_alpha, out_fp32, c_accum_opt, beta, bf16_scratch_opt)


class _SpikeSplitMXFP8CEFn(torch.autograd.Function):
    """Blackwell `sm_120a` Native `UE8M0-MXFP8` (`1x32`) Row-Absorbed Spike-Split LM-Head Backward."""

    @staticmethod
    def forward(
        ctx,
        h_in: torch.Tensor,
        W: torch.Tensor,
        targets: torch.Tensor,
        cache: Optional[MXFP8WeightCache],
        ext_override: Optional[Any] = None,
        out_proj_scale: Optional[torch.Tensor] = None,
        chunk_tok: int = 4096,
        zero_sum_renorm: bool = True,
        independent_dw_zerosum: bool = True,
        direct_grad_accum: bool = False,
        loss_scale: float = 1.0,
        ignore_index_mean: bool = False,
    ):
        N, D = h_in.shape
        V = W.shape[0]
        dev = h_in.device
        need_h = ctx.needs_input_grad[0]
        need_w = ctx.needs_input_grad[1]
        need_a = (out_proj_scale is not None) and ctx.needs_input_grad[5]
        if (
            (not h_in.is_cuda)
            or (not (need_h or need_w or need_a))
            or (N % 128 != 0)
            or (chunk_tok % 128 != 0)
            or (V % 128 != 0)
            or (D % 128 != 0)
        ):
            raise RuntimeError(
                "_SpikeSplitMXFP8CEFn requires CUDA tensors with N,chunk_tok,V,D % 128 == 0"
            )

        ext = ext_override if ext_override is not None else get_mxfp8_spike_split_ext()
        W_bf = cache.w_bf if (cache and cache.w_bf is not None) else W.detach().to(torch.bfloat16).contiguous()
        if cache and cache.w_mxfp8_t is not None and cache.w_mxfp8_sf_t is not None:
            wt_e4, wt_sf = cache.w_mxfp8_t, cache.w_mxfp8_sf_t
        else:
            wt_e4, wt_sf = ext.quant_t_mxfp8(W_bf)

        y_i32 = targets.to(torch.int32).contiguous()
        denom = int(((y_i32 >= 0) & (y_i32 < V)).sum().item()) if ignore_index_mean else int(N)
        denom = max(1, denom)
        use_direct_w = bool(direct_grad_accum) and need_w and W.requires_grad and (W.dtype == torch.float32)
        inv_n = (float(loss_scale) if use_direct_w else 1.0) / float(denom)
        inv_n_h = 1.0 / float(denom)

        loss_acc = torch.zeros((), device=dev, dtype=torch.float32)
        dloga_acc = torch.zeros((), device=dev, dtype=torch.float32) if need_a else None
        unscaled_dh = torch.empty((N, D), device=dev, dtype=torch.bfloat16) if need_h else None
        has_prev_wg = False
        if use_direct_w:
            has_prev_wg = W.grad is not None
            if not has_prev_wg:
                W.grad = torch.empty((V, D), device=dev, dtype=torch.float32)
            dw_buf = W.grad
            unscaled_dW = None
        else:
            unscaled_dW = torch.empty((V, D), device=dev, dtype=torch.float32) if need_w else None
            dw_buf = unscaled_dW

        dw_scratch = cache.get_dw_scratch(V, D, dev) if (need_w and cache is not None) else None
        dh_native_fp32 = bool(ext.mxfp8_plan_uses_native_fp32(chunk_tok, D, V)) if need_h else False

        for ci, s in enumerate(range(0, N, chunk_tok)):
            e = min(N, s + chunk_tok)
            hc = h_in[s:e].to(torch.bfloat16).contiguous()
            yc = y_i32[s:e]
            lg = F.linear(hc, W_bf)

            (
                row_l,
                row_da,
                py_val,
                t1_idx,
                t1_val,
                row_s,
                q_sum_r,
                q_sum_c,
                q_e4,
                q_sf,
                qt_e4,
                qt_sf,
            ) = ext.ce_spike_split_dual_mxfp8(
                lg,
                yc,
                bool(zero_sum_renorm),
                bool(independent_dw_zerosum),
            )
            loss_acc.add_(row_l.sum())
            if dloga_acc is not None:
                dloga_acc.add_(row_da.sum())

            if need_h:
                # Single-stage MXFP8 dH GEMM directly into FP32 (0 intermediate BF16 truncation!)
                dh_tail = ext.mxfp8_gemm(
                    q_e4, q_sf, wt_e4, wt_sf, 1.0, dh_native_fp32, None, 0.0, None
                )
                _, hs_bf = ext.head_dh_and_hscale_mxfp8(
                    dh_tail,
                    hc,
                    W_bf,
                    yc,
                    py_val,
                    t1_idx,
                    t1_val,
                    row_s,
                    q_sum_r,
                    q_sum_c,
                    inv_n_h,
                    bool(need_w),
                    unscaled_dh[s:e],
                    False,
                )
            elif need_w:
                _, hs_bf = ext.head_dh_and_hscale_mxfp8(
                    None,
                    hc,
                    W_bf,
                    yc,
                    py_val,
                    t1_idx,
                    t1_val,
                    row_s,
                    q_sum_r,
                    q_sum_c,
                    inv_n_h,
                    True,
                    None,
                    False,
                )

            if need_w:
                hs_t_e4, hs_t_sf = ext.quant_t_mxfp8(hs_bf)
                beta_ci = 1.0 if (has_prev_wg or ci > 0) else 0.0
                ext.mxfp8_gemm(
                    qt_e4, qt_sf, hs_t_e4, hs_t_sf, inv_n, True, dw_buf, beta_ci, dw_scratch
                )
                ext.head_dw_spike_add_mxfp8(hc, yc, py_val, t1_idx, t1_val, dw_buf, inv_n)

        ctx.save_for_backward(unscaled_dh, unscaled_dW, dloga_acc, out_proj_scale if need_a else None)
        ctx.denom = int(denom)
        ctx.h_dt = h_in.dtype
        ctx.w_dt = W.dtype
        ctx.a_dt = out_proj_scale.dtype if out_proj_scale is not None else torch.float32
        ctx.a_shape = out_proj_scale.shape if out_proj_scale is not None else ()
        return loss_acc / float(denom)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        unscaled_dh, unscaled_dW, dloga_acc, alpha_t = ctx.saved_tensors
        g = grad_out.float()
        dh = (unscaled_dh.float() * g).to(ctx.h_dt) if unscaled_dh is not None else None
        dW = (unscaled_dW * g).to(ctx.w_dt) if unscaled_dW is not None else None
        da = None
        if dloga_acc is not None and alpha_t is not None:
            da = (
                (dloga_acc / float(max(1, ctx.denom)))
                / alpha_t.float().clamp(min=1e-12)
                * g
            ).reshape(ctx.a_shape).to(ctx.a_dt)
        return dh, dW, None, None, None, da, None, None, None, None, None, None


def compute_mxfp8_ue8m0_lm_head_ce(
    h_in: torch.Tensor,
    W: torch.Tensor,
    targets: torch.Tensor,
    *,
    cache: Optional[MXFP8WeightCache] = None,
    ext_override: Optional[Any] = None,
    out_proj_scale: Optional[torch.Tensor] = None,
    chunk_tok: int = 4096,
    zero_sum_renorm: bool = True,
    independent_dw_zerosum: bool = True,
    direct_grad_accum: bool = False,
    loss_scale: float = 1.0,
    ignore_index_mean: bool = False,
) -> torch.Tensor:
    """Blackwell `sm_120a` Native `UE8M0-MXFP8` (`1x32`) Spike-Split LM-Head Cross-Entropy entrypoint."""
    N, D = h_in.shape
    V = W.shape[0]
    chunk_i = int(chunk_tok)
    grad_on = torch.is_grad_enabled()
    need_h = grad_on and h_in.requires_grad
    need_w = grad_on and W.requires_grad
    need_a = grad_on and (out_proj_scale is not None) and out_proj_scale.requires_grad
    can_run = (
        h_in.is_cuda
        and (need_h or need_w or need_a)
        and (N % 128 == 0)
        and (chunk_i % 128 == 0)
        and (V % 128 == 0)
        and (D % 128 == 0)
    )
    if not can_run:
        return base_ops.compute_universal_lm_head_ce(
            h_in, W, targets, mode="bf16", chunk_tok=chunk_i,
            out_proj_scale=out_proj_scale, ignore_index_mean=ignore_index_mean,
        )
    return _SpikeSplitMXFP8CEFn.apply(
        h_in,
        W,
        targets,
        cache,
        ext_override,
        out_proj_scale,
        chunk_i,
        bool(zero_sum_renorm),
        bool(independent_dw_zerosum),
        bool(direct_grad_accum),
        float(loss_scale),
        bool(ignore_index_mean),
    )
