"""CPU-runnable smoke and contract tests for `spike_split_lmhead`."""
from __future__ import annotations

from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

from spike_split_lmhead import (
    LMHeadWeightCache,
    compute_universal_lm_head_ce,
    get_spike_split_ext,
)
from spike_split_lmhead.mxfp8_ops import (
    MXFP8WeightCache,
    compute_mxfp8_ue8m0_lm_head_ce,
    get_mxfp8_spike_split_ext,
)


def test_public_symbols_exported() -> None:
    assert callable(compute_universal_lm_head_ce)
    assert callable(compute_mxfp8_ue8m0_lm_head_ce)
    assert callable(get_spike_split_ext)
    assert callable(get_mxfp8_spike_split_ext)


def test_weight_caches_cpu_refresh_and_validation() -> None:
    W = torch.randn(64, 32, dtype=torch.float32)

    nvfp4_cache = LMHeadWeightCache(mode="nvfp4_spike_split", residual_w_stage2=True)
    nvfp4_cache.refresh(W)
    assert nvfp4_cache.w_bf is not None
    assert nvfp4_cache.w_bf.dtype == torch.bfloat16
    assert nvfp4_cache.w_bf.shape == W.shape

    mxfp8_cache = MXFP8WeightCache()
    mxfp8_cache.refresh(W)
    assert mxfp8_cache.w_bf is not None
    assert mxfp8_cache.w_bf.dtype == torch.bfloat16
    assert mxfp8_cache.w_bf.shape == W.shape

    with pytest.raises(ValueError, match="residual_w_stage2"):
        LMHeadWeightCache(mode="nvfp4_spike_split", apply_h16=True, residual_w_stage2=True)


def test_chunked_bf16_forward_backward_parity_and_masking() -> None:
    torch.manual_seed(42)
    N, D, V = 48, 32, 96
    h_base = torch.randn(N, D, dtype=torch.float32) * 0.5
    W_base = torch.randn(V, D, dtype=torch.float32) * 0.2
    targets = torch.randint(0, V, (N,), dtype=torch.int64)
    # Mix invalid targets (negative and >= V) to verify strict zero-loss / zero-grad masking
    targets[0] = -100
    targets[17] = -1
    targets[33] = V

    # Reference computed on BF16-cast operands with FP32 cross-entropy
    h_ref = h_base.to(torch.bfloat16).detach().clone().requires_grad_(True)
    W_ref = W_base.to(torch.bfloat16).detach().clone().requires_grad_(True)
    valid = (targets >= 0) & (targets < V)
    y_safe = torch.where(valid, targets, torch.zeros_like(targets))
    logits_ref = F.linear(h_ref, W_ref).float()
    loss_vec = F.cross_entropy(logits_ref, y_safe, reduction="none")
    loss_ref = loss_vec.masked_fill(~valid, 0.0).sum() / valid.sum().float()
    loss_ref.backward()

    h = h_base.detach().clone().requires_grad_(True)
    W = W_base.detach().clone().requires_grad_(True)
    loss = compute_universal_lm_head_ce(
        h, W, targets, mode="bf16", chunk_tok=16, ignore_index_mean=True
    )
    loss.backward()

    assert torch.allclose(loss, loss_ref, atol=1e-5, rtol=1e-5)
    assert h.grad is not None and W.grad is not None
    # Masked rows must have strictly zero gradient
    assert torch.all(h.grad[0] == 0.0)
    assert torch.all(h.grad[17] == 0.0)
    assert torch.all(h.grad[33] == 0.0)
    # Chunked BF16 backward matches reference gradients tightly
    dh_rel = (h.grad.float() - h_ref.grad.float()).norm() / h_ref.grad.float().norm().clamp(min=1e-12)
    dw_rel = (W.grad.float() - W_ref.grad.float()).norm() / W_ref.grad.float().norm().clamp(min=1e-12)
    assert float(dh_rel) < 1e-2
    assert float(dw_rel) < 1e-2


def test_cpu_fallback_contracts_match_bf16() -> None:
    torch.manual_seed(7)
    N, D, V = 32, 32, 64
    h0 = torch.randn(N, D, dtype=torch.bfloat16)
    W0 = torch.randn(V, D, dtype=torch.float32)
    y = torch.randint(0, V, (N,), dtype=torch.int64)

    def _run(kind: str):
        h = h0.detach().clone().requires_grad_(True)
        W = W0.detach().clone().requires_grad_(True)
        if kind == "bf16":
            loss = compute_universal_lm_head_ce(h, W, y, mode="bf16", chunk_tok=16)
        elif kind == "nvfp4":
            cache = LMHeadWeightCache(mode="nvfp4_spike_split", residual_w_stage2=True)
            cache.refresh(W)
            loss = compute_universal_lm_head_ce(
                h, W, y, mode="nvfp4_spike_split", cache=cache, chunk_tok=16
            )
        elif kind == "mxfp8":
            cache = MXFP8WeightCache()
            cache.refresh(W)
            loss = compute_mxfp8_ue8m0_lm_head_ce(h, W, y, cache=cache, chunk_tok=16)
        else:
            raise AssertionError(kind)
        loss.backward()
        return loss.detach(), h.grad.detach(), W.grad.detach()

    l_bf, dh_bf, dw_bf = _run("bf16")
    for kind in ("nvfp4", "mxfp8"):
        l_k, dh_k, dw_k = _run(kind)
        assert torch.allclose(l_k, l_bf, atol=1e-6, rtol=1e-6)
        assert torch.allclose(dh_k, dh_bf, atol=1e-6, rtol=1e-6)
        assert torch.allclose(dw_k, dw_bf, atol=1e-6, rtol=1e-6)

    with pytest.raises(ValueError, match="Unknown LM-Head mode"):
        compute_universal_lm_head_ce(h0, W0, y, mode="invalid_mode")


def test_sealed_manifests_present() -> None:
    root = Path(__file__).resolve().parent.parent
    manifests = [
        root / "audit" / "SHA256SUMS.txt",
        root / "studies" / "v05_infer_1plus6_and_mxfp8_ue8m0" / "audit" / "SHA256SUMS.txt",
        root / "studies" / "v06_downstream_benchmarks_1plus6" / "audit" / "SHA256SUMS.txt",
        root / "studies" / "v06_downstream_benchmarks_1plus6" / "qualitative_outputs" / "SHA256SUMS.txt",
    ]
    for m in manifests:
        assert m.is_file(), f"Missing sealed SHA256 manifest: {m}"
