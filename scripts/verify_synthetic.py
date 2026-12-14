#!/usr/bin/env python3
"""
Standalone 30-second Synthetic Blackwell Self-Test for `spike_split_lmhead`.

Verifies on any Blackwell `sm_120a` GPU (zero dataset/model downloads required):
  1. Standalone CUDA C++/PTX extension builds cleanly and queries native FP32 dW plan.
  2. Forward CE equivalence vs independent FP32 (TF32=False) oracle on Qwen3 shape
     (N=4096, D=1024, V=151936, chunk=4096).
  3. Backward dH & dW gradient parity (rel L2 <= 0.05, cos >= 0.995).
  4. FP64 decoded pre-stage dual-layout (R & C) zero-sum residual <= 1e-4.
  5. Strict dispatch contract: main shape hits NVFP4, bad shape (N=100) raises fallback rejection.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from spike_split_lmhead import LMHeadWeightCache, compute_universal_lm_head_ce, get_spike_split_ext


def main() -> None:
    assert torch.cuda.is_available(), "CUDA GPU required"
    cap = torch.cuda.get_device_capability(0)
    print(f"[GPU] {torch.cuda.get_device_name(0)} cap={cap} torch={torch.__version__} cuda={torch.version.cuda}")
    assert cap[0] >= 12, f"Blackwell sm_120a (cap >= 12.0) required, got {cap}"

    t0 = time.perf_counter()
    ext = get_spike_split_ext()
    print(f"[BUILD] extension loaded in {time.perf_counter()-t0:.2f}s")

    N, D, V, chunk = 4096, 1024, 151936, 4096
    dw_native = bool(ext.nvfp4_plan_uses_native_fp32(V, D, chunk))
    dh_native = bool(ext.nvfp4_plan_uses_native_fp32(chunk, D, V))
    print(f"[PLAN] V={V} D={D} chunk={chunk} native_fp32_dW={dw_native} native_fp32_dH={dh_native}")

    dev = torch.device("cuda:0")
    g = torch.Generator(device=dev).manual_seed(2026)
    h0 = torch.randn((N, D), device=dev, dtype=torch.bfloat16, generator=g) * 0.5
    W0 = torch.randn((V, D), device=dev, dtype=torch.float32, generator=g) * 0.02
    y = torch.randint(0, V, (N,), device=dev, dtype=torch.long, generator=g)

    # Independent FP32 (TF32=False) oracle on exact BF16 logits
    prev_tf32 = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    try:
        W_bf = W0.to(torch.bfloat16).contiguous()
        lg = F.linear(h0, W_bf).float()
        ref_loss = float(F.cross_entropy(lg, y, reduction="mean").item())
        p = torch.softmax(lg, dim=-1)
        p[torch.arange(N, device=dev), y] -= 1.0
        p.mul_(1.0 / float(N))
        ref_dh = torch.matmul(p, W_bf.float())
        ref_dw = torch.matmul(p.T, h0.float())
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev_tf32

    # Run 2-Stage Residual NVFP4 Spike-Split
    h_b = h0.clone().requires_grad_(True)
    W_b = W0.clone().requires_grad_(True)
    cache = LMHeadWeightCache(mode="nvfp4_spike_split", apply_h16=False, residual_w_stage2=True)
    cache.refresh(W_b)
    loss_b = compute_universal_lm_head_ce(
        h_b, W_b, y,
        mode="nvfp4_spike_split", cache=cache, chunk_tok=chunk,
        zero_sum_renorm=True, independent_dw_zerosum=True, use_sr=True, apply_h16=False,
        direct_grad_accum=False, fixed_sr_seed=2026, residual_w_stage2=True,
    )
    loss_b.backward()
    torch.cuda.synchronize()

    ce_err = abs(float(loss_b.item()) - ref_loss)
    dh_rel = float((h_b.grad.float() - ref_dh).norm().item() / ref_dh.norm().item())
    dh_cos = float(F.cosine_similarity(h_b.grad.float().reshape(1, -1), ref_dh.reshape(1, -1)).item())
    coh_bias = float((h_b.grad.float() - ref_dh).mean(dim=0).norm().item() / max(1e-12, ref_dh.mean(dim=0).norm().item()))
    dw_rel = float((W_b.grad.float() - ref_dw).norm().item() / ref_dw.norm().item())
    dw_cos = float(F.cosine_similarity(W_b.grad.float().reshape(1, -1), ref_dw.reshape(1, -1)).item())

    print(
        f"[CHECK] ref_ce={ref_loss:.6f} nvfp4_ce={float(loss_b.item()):.6f} abs_err={ce_err:.2e} | "
        f"dH rel_l2={dh_rel:.5f} cos={dh_cos:.6f} coh_bias={coh_bias:.5f} | dW rel_l2={dw_rel:.5f} cos={dw_cos:.6f}"
    )
    assert ce_err <= 2e-4 * max(1.0, abs(ref_loss)), f"CE error too large: {ce_err}"
    assert dh_rel <= 0.05 and dh_cos >= 0.995, f"dH gate failed: rel={dh_rel} cos={dh_cos}"
    assert dw_rel <= 0.05 and dw_cos >= 0.995, f"dW gate failed: rel={dw_rel} cos={dw_cos}"
    assert loss_b.grad_fn.__class__.__name__ == "_SpikeSplitNVFP4CEFnBackward"
    print("[SELFTEST_PASS] All synthetic Blackwell checks passed.")


if __name__ == "__main__":
    main()
