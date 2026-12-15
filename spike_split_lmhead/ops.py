#!/usr/bin/env python3
"""
Standalone Blackwell `sm_120a` Native NVFP4 Row-Absorbed Spike-Split LM-Head (`ops.py`).

Architecture-agnostic PyTorch autograd + CUDA C++ / PTX extension supporting:
  - `bf16`             : Exact chunked BF16 logits + FP32 softmax + BF16 matmul / FP32 dW accum reference
  - `nvfp4_spike_split`: Exact BF16 logits (`F.linear`) + FP32 `(y, top1)` spike bypass +
                         1-pass Dual-NVFP4 (`E2M1 x UE4M3`, `128x4` swizzle) with unbiased SR +
                         exact `uint64_t x1024` Dual-Zero-Sum (`rs_R` for dH, `rs_C` for dW) +
                         2-Stage Residual NVFP4 Weight Decomposition (`W ≈ W_0 + W_1`, `dH_tail = Q @ W_0 + Q @ W_1`
                         in native FP32) eliminating cross-token coherent weight-quantization bias +
                         cuBLASLt Blackwell NVFP4 Tensor Core GEMM (native FP32 dW & dH when supported)

Zero external or private backbone dependencies. Works with any causal LM (e.g., Qwen3, Llama, MoE).
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Dict, Optional

import torch
import torch.nn.functional as F

_EXT: Any = None
_SR_DEV_COUNTER: Dict[torch.device, torch.Tensor] = {}


def get_spike_split_ext(verbose: bool = False) -> Any:
    global _EXT
    if _EXT is not None:
        return _EXT
    if not torch.cuda.is_available():
        raise RuntimeError("spike_split_lmhead requires a CUDA GPU (Blackwell sm_120a)")
    cap = torch.cuda.get_device_capability()
    if cap[0] < 12:
        raise RuntimeError(f"Native NVFP4 Spike-Split requires Blackwell sm_120a (cap >= 12.0), got {cap}")
    from torch.utils.cpp_extension import load

    csrc_dir = Path(__file__).resolve().parent.parent / "csrc"
    bdir = Path(os.environ.get("SPIKE_SPLIT_BUILD_DIR", "/tmp/spike_split_nvfp4_sm120a_build"))
    bdir.mkdir(parents=True, exist_ok=True)
    _EXT = load(
        name="spike_split_nvfp4_sm120a_ext",
        sources=[str(csrc_dir / "bindings.cpp"), str(csrc_dir / "launch.cu")],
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
    return _EXT


def _get_sr_dev_counter(dev: torch.device) -> torch.Tensor:
    t = _SR_DEV_COUNTER.get(dev)
    if t is None:
        t = torch.zeros((1,), device=dev, dtype=torch.int64)
        _SR_DEV_COUNTER[dev] = t
    return t


class LMHeadWeightCache:
    """Step-cached BF16 and 1- or 2-stage residual NVFP4^T views of LM-Head weight `W [V, D]`."""

    def __init__(self, mode: str = "bf16", apply_h16: bool = False, residual_w_stage2: bool = True):
        self.mode = mode
        self.apply_h16 = bool(apply_h16)
        self.residual_w_stage2 = bool(residual_w_stage2)
        if self.residual_w_stage2 and self.apply_h16:
            raise ValueError("LMHeadWeightCache: residual_w_stage2=True requires apply_h16=False")
        self.w_bf: Optional[torch.Tensor] = None
        self.w_nvfp4_t: Optional[torch.Tensor] = None
        self.w_nvfp4_sf_t: Optional[torch.Tensor] = None
        self.gw: Optional[torch.Tensor] = None
        self.w_nvfp4_t_res: Optional[torch.Tensor] = None
        self.w_nvfp4_sf_t_res: Optional[torch.Tensor] = None
        self.gw_res: Optional[torch.Tensor] = None
        self._dw_bf16_scratches: Dict[tuple, torch.Tensor] = {}

    def refresh(self, W: torch.Tensor) -> None:
        with torch.no_grad():
            wb = W.detach().to(torch.bfloat16).contiguous()
            self.w_bf = wb
            if not wb.is_cuda:
                return
            if self.mode == "nvfp4_spike_split":
                ext = get_spike_split_ext()
                gw = (wb.abs().max().float() / 2048.0).clamp(min=1e-24).view(1).contiguous()
                wt_u8, wt_sf = ext.quant_t_nvfp4(wb, gw, self.apply_h16)
                self.w_nvfp4_t = wt_u8
                self.w_nvfp4_sf_t = wt_sf
                self.gw = gw
                if self.residual_w_stage2:
                    w_res_bf, gw_res = ext.nvfp4_t_residual_bf16(wb, wt_u8, wt_sf, gw)
                    wt1_u8, wt1_sf = ext.quant_t_nvfp4(w_res_bf, gw_res, False)
                    self.w_nvfp4_t_res = wt1_u8
                    self.w_nvfp4_sf_t_res = wt1_sf
                    self.gw_res = gw_res
                else:
                    self.w_nvfp4_t_res = None
                    self.w_nvfp4_sf_t_res = None
                    self.gw_res = None

    def get_dw_scratch(self, V: int, D: int, dev: torch.device) -> torch.Tensor:
        stream_ptr = int(torch.cuda.current_stream(dev).cuda_stream) if dev.type == "cuda" else 0
        key = (int(V), int(D), dev, stream_ptr)
        buf = self._dw_bf16_scratches.get(key)
        if buf is None:
            buf = torch.empty((V, D), device=dev, dtype=torch.bfloat16)
            self._dw_bf16_scratches[key] = buf
        return buf


class _ExactChunkedBF16CEFn(torch.autograd.Function):
    """Exact BF16 forward/backward chunked CE reference with FP32 dW accumulation.
    Strictly masks invalid targets (y < 0 or y >= V) to zero loss and zero gradient."""

    @staticmethod
    def forward(
        ctx,
        h_in: torch.Tensor,
        W: torch.Tensor,
        targets: torch.Tensor,
        w_bf_cache: Optional[torch.Tensor],
        chunk_tok: int = 4096,
        ignore_index_mean: bool = False,
        out_proj_scale: Optional[torch.Tensor] = None,
    ):
        N, D = h_in.shape
        V = W.shape[0]
        dev = h_in.device
        need_h = ctx.needs_input_grad[0]
        need_w = ctx.needs_input_grad[1]
        need_a = (out_proj_scale is not None) and ctx.needs_input_grad[6]
        W_bf = w_bf_cache if w_bf_cache is not None else W.detach().to(torch.bfloat16).contiguous()
        y_i64 = targets.to(torch.int64).contiguous()
        valid_all = (y_i64 >= 0) & (y_i64 < V)
        denom = int(valid_all.sum().item()) if ignore_index_mean else int(N)
        denom = max(1, denom)
        inv_n = 1.0 / float(denom)

        loss_acc = torch.zeros((), device=dev, dtype=torch.float32)
        dloga_acc = torch.zeros((), device=dev, dtype=torch.float64) if need_a else None
        unscaled_dh = torch.zeros((N, D), device=dev, dtype=torch.bfloat16) if need_h else None
        unscaled_dW = torch.zeros((V, D), device=dev, dtype=torch.float32) if need_w else None

        for s in range(0, N, chunk_tok):
            e = min(N, s + chunk_tok)
            hc = h_in[s:e].to(torch.bfloat16).contiguous()
            yc = y_i64[s:e]
            vc = valid_all[s:e]
            lg = F.linear(hc, W_bf).float()
            yc_safe = torch.where(vc, yc, torch.zeros_like(yc))
            loss_vec = F.cross_entropy(lg, yc_safe, reduction="none")
            loss_acc.add_(loss_vec.masked_fill(~vc, 0.0).sum())
            if need_h or need_w or need_a:
                if dloga_acc is not None:
                    lg_d = lg.double()
                    ly = lg_d.gather(1, yc_safe.unsqueeze(-1))
                    p_d = torch.softmax(lg_d, dim=-1)
                    dloga_acc.add_((p_d * (lg_d - ly)).sum(dim=-1).masked_fill(~vc, 0.0).sum())
                if need_h or need_w:
                    p = torch.softmax(lg, dim=-1)
                    rows_v = torch.nonzero(vc, as_tuple=False).squeeze(-1)
                    if rows_v.numel() > 0:
                        p[rows_v, yc[rows_v]] -= 1.0
                    p.masked_fill_(~vc.unsqueeze(-1), 0.0)
                    p.mul_(inv_n)
                    p_bf = p.to(torch.bfloat16)
                    if need_h:
                        unscaled_dh[s:e] = torch.matmul(p_bf, W_bf)
                    if need_w:
                        unscaled_dW.add_(torch.matmul(p_bf.T, hc).float())

        ctx.save_for_backward(unscaled_dh, unscaled_dW, dloga_acc, out_proj_scale if need_a else None)
        ctx.denom = int(denom)
        ctx.h_dt = h_in.dtype
        ctx.w_dt = W.dtype
        ctx.a_dt = out_proj_scale.dtype if out_proj_scale is not None else torch.float32
        ctx.a_shape = out_proj_scale.shape if out_proj_scale is not None else ()
        return loss_acc * inv_n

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
                / alpha_t.double().clamp(min=1e-12)
                * grad_out.double()
            ).reshape(ctx.a_shape).to(ctx.a_dt)
        return dh, dW, None, None, None, None, da


class _SpikeSplitNVFP4CEFn(torch.autograd.Function):
    """Blackwell `sm_120a` Native NVFP4 Row-Absorbed Spike-Split LM-Head Backward."""

    @staticmethod
    def forward(
        ctx,
        h_in: torch.Tensor,
        W: torch.Tensor,
        targets: torch.Tensor,
        cache: Optional[LMHeadWeightCache],
        out_proj_scale: Optional[torch.Tensor] = None,
        chunk_tok: int = 4096,
        zero_sum_renorm: bool = True,
        use_sr: bool = True,
        apply_h16: bool = False,
        direct_grad_accum: bool = False,
        loss_scale: float = 1.0,
        independent_dw_zerosum: bool = True,
        fixed_sr_seed: Optional[int] = None,
        ignore_index_mean: bool = False,
        residual_w_stage2: bool = True,
    ):
        N, D = h_in.shape
        V = W.shape[0]
        dev = h_in.device
        need_h = ctx.needs_input_grad[0]
        need_w = ctx.needs_input_grad[1]
        need_a = (out_proj_scale is not None) and ctx.needs_input_grad[4]
        if bool(residual_w_stage2) and bool(apply_h16):
            raise ValueError("_SpikeSplitNVFP4CEFn: residual_w_stage2=True requires apply_h16=False")
        if (
            (not h_in.is_cuda)
            or (not (need_h or need_w or need_a))
            or (N % 128 != 0)
            or (chunk_tok % 128 != 0)
            or (V % 128 != 0)
            or (D % 128 != 0)
        ):
            raise RuntimeError(
                "_SpikeSplitNVFP4CEFn called with unsupported shape/device; route via compute_universal_lm_head_ce!"
            )

        ext = get_spike_split_ext()

        W_bf = cache.w_bf if (cache and cache.w_bf is not None) else W.detach().to(torch.bfloat16).contiguous()
        if cache and cache.w_nvfp4_t is not None and cache.w_nvfp4_sf_t is not None and cache.gw is not None:
            if bool(cache.apply_h16) != bool(apply_h16):
                raise ValueError(f"LMHeadWeightCache.apply_h16={cache.apply_h16} != call apply_h16={apply_h16}")
            wt_u8, wt_sf, gw = cache.w_nvfp4_t, cache.w_nvfp4_sf_t, cache.gw
        else:
            gw = (W_bf.abs().max().float() / 2048.0).clamp(min=1e-24).view(1).contiguous()
            wt_u8, wt_sf = ext.quant_t_nvfp4(W_bf, gw, bool(apply_h16))

        wt1_u8 = wt1_sf = gw1 = None
        if bool(residual_w_stage2) and need_h:
            if (
                cache
                and cache.w_nvfp4_t_res is not None
                and cache.w_nvfp4_sf_t_res is not None
                and cache.gw_res is not None
            ):
                wt1_u8, wt1_sf, gw1 = cache.w_nvfp4_t_res, cache.w_nvfp4_sf_t_res, cache.gw_res
            else:
                w_res_bf, gw1 = ext.nvfp4_t_residual_bf16(W_bf, wt_u8, wt_sf, gw)
                wt1_u8, wt1_sf = ext.quant_t_nvfp4(w_res_bf, gw1, False)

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

        need_dw_scratch = (
            need_w
            and (cache is not None)
            and (not ext.nvfp4_plan_uses_native_fp32(V, D, min(N, chunk_tok)))
        )
        dw_scratch = cache.get_dw_scratch(V, D, dev) if need_dw_scratch else None
        sr_dev_cnt = _get_sr_dev_counter(dev) if (fixed_sr_seed is None and use_sr) else None

        for ci, s in enumerate(range(0, N, chunk_tok)):
            e = min(N, s + chunk_tok)
            hc = h_in[s:e].to(torch.bfloat16).contiguous()
            yc = y_i32[s:e]
            lg = F.linear(hc, W_bf)

            if fixed_sr_seed is not None:
                seed = ((int(fixed_sr_seed) + ci + 1) * 0x9E3779B97F4A7C15) & 0x7FFFFFFFFFFFFFFF
            else:
                seed = ((ci + 1) * 0xBF58476D1CE4E5B9) & 0x7FFFFFFFFFFFFFFF
            (
                row_l,
                row_da,
                py_val,
                t1_idx,
                t1_val,
                row_s,
                q_sum_r,
                q_sum_c,
                q_u8,
                q_sf,
                qt_u8,
                qt_sf,
            ) = ext.ce_spike_split_dual_nvfp4(
                lg,
                yc,
                bool(zero_sum_renorm),
                bool(independent_dw_zerosum),
                bool(use_sr),
                bool(apply_h16),
                int(seed),
                sr_dev_cnt,
            )
            del lg
            loss_acc.add_(row_l.sum())
            if dloga_acc is not None:
                dloga_acc.add_(row_da.sum())

            if need_h:
                if bool(residual_w_stage2):
                    dh_tail_f32 = ext.nvfp4_gemm(q_u8, q_sf, wt_u8, wt_sf, gw, 1.0, True, None, 0.0, None)
                    ext.nvfp4_gemm(q_u8, q_sf, wt1_u8, wt1_sf, gw1, 1.0, True, dh_tail_f32, 1.0, None)
                    dh_tail = dh_tail_f32.to(torch.bfloat16)
                    del dh_tail_f32
                else:
                    dh_tail = ext.nvfp4_gemm(q_u8, q_sf, wt_u8, wt_sf, gw, 1.0, False, None, 0.0, None)
                del q_u8, q_sf
                _, hs_bf, ghs = ext.head_dh_and_hscale_nvfp4(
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
                del dh_tail
            elif need_w:
                del q_u8, q_sf
                _, hs_bf, ghs = ext.head_dh_and_hscale_nvfp4(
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
            else:
                del q_u8, q_sf

            if need_w:
                hs_t_u8, hs_t_sf = ext.quant_t_nvfp4(hs_bf, ghs, bool(apply_h16))
                del hs_bf
                beta_ci = 1.0 if (has_prev_wg or ci > 0) else 0.0
                ext.nvfp4_gemm(qt_u8, qt_sf, hs_t_u8, hs_t_sf, ghs, inv_n, True, dw_buf, beta_ci, dw_scratch)
                del qt_u8, qt_sf, hs_t_u8, hs_t_sf
                ext.head_dw_spike_add(hc, yc, py_val, t1_idx, t1_val, dw_buf, inv_n)
            else:
                del qt_u8, qt_sf
            del hc, yc, row_l, row_da, py_val, t1_idx, t1_val, row_s, q_sum_r, q_sum_c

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
        return dh, dW, None, None, da, None, None, None, None, None, None, None, None, None, None


def compute_universal_lm_head_ce(
    h_in: torch.Tensor,
    W: torch.Tensor,
    targets: torch.Tensor,
    *,
    mode: str = "nvfp4_spike_split",
    cache: Optional[LMHeadWeightCache] = None,
    out_proj_scale: Optional[torch.Tensor] = None,
    chunk_tok: int = 4096,
    zero_sum_renorm: bool = True,
    use_sr: bool = True,
    apply_h16: bool = False,
    direct_grad_accum: bool = False,
    loss_scale: float = 1.0,
    independent_dw_zerosum: bool = True,
    fixed_sr_seed: Optional[int] = None,
    ignore_index_mean: bool = False,
    residual_w_stage2: bool = True,
) -> torch.Tensor:
    """Universal large-vocab LM-Head Cross-Entropy entrypoint (`bf16` | `nvfp4_spike_split`)."""
    N, D = h_in.shape
    V = W.shape[0]
    chunk_i = int(chunk_tok)
    grad_on = torch.is_grad_enabled()
    need_h = grad_on and h_in.requires_grad
    need_w = grad_on and W.requires_grad
    need_a = grad_on and (out_proj_scale is not None) and out_proj_scale.requires_grad

    def _run_bf16_fallback() -> torch.Tensor:
        return _ExactChunkedBF16CEFn.apply(
            h_in,
            W,
            targets,
            cache.w_bf if cache else None,
            chunk_i,
            bool(ignore_index_mean),
            out_proj_scale if need_a else None,
        )

    if mode == "bf16":
        return _run_bf16_fallback()
    if mode == "nvfp4_spike_split":
        can_run = (
            h_in.is_cuda
            and (need_h or need_w or need_a)
            and (N % 128 == 0)
            and (chunk_i % 128 == 0)
            and (V % 128 == 0)
            and (D % 128 == 0)
        )
        if not can_run:
            return _run_bf16_fallback()
        return _SpikeSplitNVFP4CEFn.apply(
            h_in,
            W,
            targets,
            cache,
            out_proj_scale,
            chunk_i,
            bool(zero_sum_renorm),
            bool(use_sr),
            bool(apply_h16),
            bool(direct_grad_accum),
            float(loss_scale),
            bool(independent_dw_zerosum),
            fixed_sr_seed,
            bool(ignore_index_mean),
            bool(residual_w_stage2),
        )
    raise ValueError(f"Unknown LM-Head mode: {mode}")
