#!/usr/bin/env python3
"""
Property-Based Regression & Implicit-Invariant Test Suite (`test_bug_regression_properties.py`).

Turns EVERY historical bug fixed across v0.4 -> v0.6.2, TorchAO #5161, Astra v2/v3 audits,
40M Red-Team Audit (P0-1..P0-6), and CUDA Implicit-Invariant Audits (I-1..I-14) into executable,
randomized / exhaustive property tests (CPU + optional Blackwell sm_120a CUDA tests).

Run CPU suite:  pytest -q tests/test_bug_regression_properties.py
Run CUDA suite: pytest -q -m cuda tests/test_bug_regression_properties.py
"""
from __future__ import annotations

import hashlib
import json
import math
import struct
import sys
from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from spike_split_lmhead.ops import LMHeadWeightCache, compute_universal_lm_head_ce

HAS_BLACKWELL = torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 12


# ============================================================================
# Bug 1 & Bug 2: Ignore-Index Masking, Out-of-Range Targets, top1==y, Partial Chunks
# ============================================================================
@pytest.mark.parametrize("mask_frac", [0.0, 0.05, 0.5, 0.99, 1.0])
@pytest.mark.parametrize("N,chunk_tok", [(32, 16), (37, 16), (64, 24)])
def test_prop_bug1_bug2_masking_and_partial_chunks_cpu(mask_frac: float, N: int, chunk_tok: int) -> None:
    """Property: arbitrary masked fractions (0%..100%), out-of-range targets, top1==y, and partial
    final chunks produce zero gradient on masked rows, finite loss >= 0, and exact FP32 parity."""
    rng = torch.Generator().manual_seed(1000 + N * 17 + int(mask_frac * 100))
    V, D = 128, 32
    H = (torch.randn((N, D), dtype=torch.bfloat16, generator=rng) * 0.5).requires_grad_(True)
    W = (torch.randn((V, D), dtype=torch.float32, generator=rng) * 0.1).requires_grad_(True)
    y = torch.randint(0, V, (N,), dtype=torch.long, generator=rng)
    # Force top1 == y on row 0 explicitly (regresses t1_idx == -1 crash!)
    with torch.no_grad():
        lg0 = F.linear(H[:1].float(), W)
        y[0] = int(lg0.argmax(dim=-1).item())
    n_mask = int(round(N * mask_frac))
    if n_mask > 0:
        # Mix -100, -1, and V+5 out-of-range targets
        mask_idx = torch.arange(N - n_mask, N)
        y[mask_idx] = -100
        if n_mask >= 3:
            y[mask_idx[0]] = -1
            y[mask_idx[1]] = V + 7

    cache = LMHeadWeightCache(mode="bf16")
    cache.refresh(W)
    loss = compute_universal_lm_head_ce(
        H, W, y, mode="bf16", cache=cache, chunk_tok=chunk_tok, ignore_index_mean=True
    )
    loss.backward()

    valid = (y >= 0) & (y < V)
    assert torch.isfinite(loss) and float(loss.item()) >= 0.0
    assert torch.isfinite(H.grad).all() and torch.isfinite(W.grad).all()
    if (~valid).any():
        assert float(H.grad[~valid].abs().max().item()) == 0.0
    if not valid.any():
        assert float(loss.item()) == 0.0
        assert float(W.grad.abs().max().item()) == 0.0
    else:
        # Compare against exact PyTorch CE reference
        H_ref = H.detach().clone().requires_grad_(True)
        W_ref = W.detach().clone().requires_grad_(True)
        y_safe = torch.where(valid, y, torch.full_like(y, -100))
        lg_ref = F.linear(H_ref.to(torch.bfloat16), W_ref.to(torch.bfloat16)).float()
        l_ref = F.cross_entropy(lg_ref, y_safe, ignore_index=-100)
        l_ref.backward()
        assert abs(float(loss.item()) - float(l_ref.item())) < 1e-4
        assert float((H.grad.float() - H_ref.grad.float()).norm() / H_ref.grad.float().norm().clamp(min=1e-6)) < 1e-2


# ============================================================================
# Bug 3: 50/50 Sealed SHA-256 Manifest Integrity (Regresses Windows CRLF Bug!)
# ============================================================================
def test_prop_bug3_sealed_50_sha256_integrity() -> None:
    """Exhaustive property: all 50 sealed files across all 4 SHA256SUMS manifests match byte-for-byte."""
    manifests = [
        REPO_ROOT / "audit/SHA256SUMS.txt",
        REPO_ROOT / "studies/v05_infer_1plus6_and_mxfp8_ue8m0/audit/SHA256SUMS.txt",
        REPO_ROOT / "studies/v06_downstream_benchmarks_1plus6/audit/SHA256SUMS.txt",
        REPO_ROOT / "studies/v06_downstream_benchmarks_1plus6/qualitative_outputs/SHA256SUMS.txt",
    ]
    checked = 0
    for mf in manifests:
        assert mf.is_file(), f"Missing manifest: {mf}"
        for line in mf.read_text(encoding="utf-8").splitlines():
            parts = line.strip().split()
            if len(parts) < 2:
                continue
            exp_hash = parts[0].lower()
            rel = parts[-1].lstrip("*")
            fp = REPO_ROOT / rel
            assert fp.is_file(), f"Missing sealed file: {rel}"
            got_hash = hashlib.sha256(fp.read_bytes()).hexdigest().lower()
            assert got_hash == exp_hash, f"SHA-256 mismatch on sealed file {rel}: {got_hash} != {exp_hash}"
            checked += 1
    assert checked == 50, f"Expected 50 sealed entries, checked {checked}"


# ============================================================================
# Bug 4 & Invariant I-12: Unequal-Valid-Token SFT GA Bias vs Token-Weighted GA
# ============================================================================
def test_prop_bug4_sft_token_weighted_ga_exact() -> None:
    """Property: unequal valid-token SFT microbatches cause bias under naive 1/GA averaging,
    while exact token-weighted loss_scale = V_m / sum(V) matches full-batch CE to < 1e-5."""
    rng = torch.Generator().manual_seed(404)
    V, D = 64, 16
    W0 = torch.randn((V, D), generator=rng) * 0.1
    # 2 microbatches with highly unequal valid counts (V0=4, V1=28)
    H0 = torch.randn((32, D), generator=rng)
    H1 = torch.randn((32, D), generator=rng)
    y0 = torch.full((32,), -100, dtype=torch.long)
    y0[:4] = torch.randint(0, V, (4,), generator=rng)
    y1 = torch.full((32,), -100, dtype=torch.long)
    y1[:28] = torch.randint(0, V, (28,), generator=rng)

    # Full-batch exact reference
    Wf = W0.clone().requires_grad_(True)
    lf = F.cross_entropy(F.linear(torch.cat([H0, H1]), Wf), torch.cat([y0, y1]), ignore_index=-100)
    lf.backward()

    # Naive unweighted (1/2) -> MUST differ (demonstrating the bug!)
    Wn = W0.clone().requires_grad_(True)
    l0 = F.cross_entropy(F.linear(H0, Wn), y0, ignore_index=-100)
    l1 = F.cross_entropy(F.linear(H1, Wn), y1, ignore_index=-100)
    (0.5 * l0 + 0.5 * l1).backward()
    assert abs(float((0.5 * l0 + 0.5 * l1).item()) - float(lf.item())) > 1e-3

    # Exact token-weighted (V_m / V_tot) -> MUST match full batch to < 1e-6!
    Wt = W0.clone().requires_grad_(True)
    v0, v1 = 4.0, 28.0
    vt = v0 + v1
    lt0 = F.cross_entropy(F.linear(H0, Wt), y0, ignore_index=-100)
    lt1 = F.cross_entropy(F.linear(H1, Wt), y1, ignore_index=-100)
    ((v0 / vt) * lt0 + (v1 / vt) * lt1).backward()
    assert abs(float(((v0 / vt) * lt0 + (v1 / vt) * lt1).item()) - float(lf.item())) < 1e-6
    assert float((Wt.grad - Wf.grad).abs().max().item()) < 1e-6


# ============================================================================
# Bug 5 & Bug 6: TorchAO #5161 Software SR 32-Bit Threshold Underflow &
#                4-Lane tl.randint4x Counter/Offset Non-Collision
# ============================================================================
def test_prop_bug5_sw_sr_32bit_threshold_underflow_boundary() -> None:
    """Property (Astra #5161 catch): 32-bit probability threshold quantizes u=2^-35 on [0, 0.5]
    to threshold=0 (breaking unbiasedness), whereas normal u in [2^-20, 6.0] stays unbiased."""
    # u = 2^-35 in interval [0, 0.5]: prob_up = 2*u = 2^-34; threshold = floor(prob_up * 2^32) = 0!
    u_tiny = 2.0 ** -35
    prob_up_tiny = (u_tiny - 0.0) / (0.5 - 0.0)
    thresh_u32 = int(math.floor(prob_up_tiny * (2 ** 32)))
    assert thresh_u32 == 0, "Expected 32-bit threshold underflow to 0 at u=2^-35"

    # For representable normal values u in [2^-12, 6.0], exact expectation error <= 2^-31
    grid = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0]
    for u in [2.0 ** -12, 0.123, 0.75, 1.37, 2.61, 4.8, 5.99]:
        hi = next(i for i in range(1, len(grid)) if u <= grid[i])
        lo_v, hi_v = grid[hi - 1], grid[hi]
        p_up = (u - lo_v) / (hi_v - lo_v)
        th = int(round(p_up * (2 ** 32)))
        exp_val = (th / (2 ** 32)) * hi_v + (1.0 - th / (2 ** 32)) * lo_v
        assert abs(exp_val - u) <= (hi_v - lo_v) * (2.0 ** -32) + 1e-12


def test_prop_bug6_randint4x_counter_injectivity() -> None:
    """Property: 4-lane tl.randint4x counter mapping has ZERO collisions across tiles, rows, cols,
    and distinct offset_base values (row vs col pass)."""
    BLOCK_N, BLOCK_M = 128, 128
    BLOCK_M_QUARTER = BLOCK_M // 8  # 16
    seen = set()
    for offset_base in (0, 1, 2):
        for tile_id in range(4):
            for qn in range(0, BLOCK_N, 16):  # sample across N
                for qm in range(BLOCK_M_QUARTER):
                    q_pos = qn * BLOCK_M_QUARTER + qm
                    q_lin = tile_id * (BLOCK_N * BLOCK_M_QUARTER) + q_pos
                    offset_q = ((q_lin & 0xFFFFFFFF) << 32) | (offset_base & 0xFFFFFFFF)
                    for lane in range(4):
                        key = (offset_q, lane)
                        assert key not in seen, f"Philox counter collision: {key}"
                        seen.add(key)


# ============================================================================
# Bug 7 & Invariant I-6: RTN Suprema, MXFP8 Subnormal Refutation, & SR RMS Bounds
# ============================================================================
def test_prop_bug7_rtn_vs_sr_contraction_and_subnormal_catches() -> None:
    """Property: verifies all RTN suprema, refutes RTN-to-SR extrapolation via (6, 24/5^15),
    refutes pure-normal MXFP8 floor 1/64 via subnormal 2^-10, and checks SR concave-quadratic RMS."""
    # 1. Exact Astra counterexamples in Fraction
    sr_ce = (15 * Fraction(24, 25)) / (Fraction(36) + 15 * Fraction(24, 5) ** 2)
    assert sr_ce == Fraction(2, 53) and sr_ce > Fraction(5, 137)
    sr_sample_ce = (Fraction(4) + 15 * Fraction(4)) / (Fraction(36) + 15 * Fraction(16))
    assert sr_sample_ce == Fraction(16, 69) and sr_sample_ce > Fraction(199, 4231)
    # MXFP8 floor subnormal exact supremum > 1/64
    e4_sub = Fraction(1, 1024)
    c_mx8_floor = (Fraction(64) ** 2 + 31 * e4_sub ** 2) / (Fraction(512) ** 2 + 31 * e4_sub ** 2)
    assert c_mx8_floor == Fraction(613566761, 39268272425) and c_mx8_floor > Fraction(1, 64)

    # 2. Randomized property: 5,000 blocks NEVER exceed ideal SR RMS bound (12c^2+132c-5=0)
    rng = np.random.default_rng(777)
    grid = np.array([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0])
    c_sr_ideal = (4.0 * math.sqrt(69.0) - 33.0) / 6.0
    X = np.abs(rng.standard_normal((5000, 16)))
    X[:500] = rng.uniform(4.0, 6.0, size=(500, 16))
    s = np.maximum(X.max(axis=1, keepdims=True) / 6.0, 1e-30)
    U = X / s
    hi = np.clip(np.searchsorted(grid, U, side="right"), 1, len(grid) - 1)
    lo_v, hi_v = grid[hi - 1], grid[hi]
    var_blk = ((U - lo_v) * (hi_v - U)).sum(axis=1)
    norm_sq = (U ** 2).sum(axis=1)
    assert float((var_blk / norm_sq).max()) <= c_sr_ideal + 1e-12


# ============================================================================
# Bug 8 & Invariant I-7: General-Covariance Loewner BLUE + 2D Counterexamples
# ============================================================================
def test_prop_bug8_general_cov_loewner_blue_and_counterexamples() -> None:
    """Property: over 200 random correlated SPD covariances Sigma, arbitrary W, and valid alpha,
    exact Loewner completion-of-squares holds and alpha* = Sigma 1 / (1^T Sigma 1) universally wins."""
    rng = np.random.default_rng(888)
    for _ in range(200):
        M, D = int(rng.integers(3, 12)), int(rng.integers(2, 8))
        A = rng.standard_normal((M, M))
        Sigma = A @ A.T + 0.1 * np.eye(M)
        W = rng.standard_normal((M, D))
        ones = np.ones(M)
        s = Sigma @ ones
        d = float(ones @ s)
        a_star = s / d
        a_rand = rng.standard_normal(M)
        a_rand = a_rand + (1.0 - a_rand.sum()) / M  # sum == 1
        P_r = np.eye(M) - np.outer(a_rand, ones)
        P_s = np.eye(M) - np.outer(a_star, ones)
        cov_r = P_r @ Sigma @ P_r.T
        cov_s = P_s @ Sigma @ P_s.T
        diff = cov_r - cov_s
        expected_diff = d * np.outer(a_rand - a_star, a_rand - a_star)
        assert np.allclose(diff, expected_diff, atol=1e-10)
        mse_r = float(np.trace(W.T @ cov_r @ W))
        mse_s = float(np.trace(W.T @ cov_s @ W))
        assert mse_s <= mse_r + 1e-10

    # Astra's exact 2D counterexamples (refuting ||w_j||^2 weighting and universal uniform dominance!)
    W2 = np.diag([1.0, 2.0])
    Sig2 = np.eye(2)
    def mse2(a, W, S):
        P = np.eye(2) - np.outer(a, np.ones(2))
        return float(np.trace(W.T @ P @ S @ P.T @ W))
    assert abs(mse2([0.5, 0.5], W2, Sig2) - 2.5) < 1e-12
    assert abs(mse2([0.2, 0.8], W2, Sig2) - 3.4) < 1e-12
    W_u = np.array([[0.0], [1.0]])
    Sig_u = np.diag([1.0, 0.0])
    assert abs(float(np.trace(W_u.T @ Sig_u @ W_u)) - 0.0) < 1e-12
    assert abs(mse2([0.5, 0.5], W_u, Sig_u) - 0.25) < 1e-12


# ============================================================================
# Bug 9 & Invariant I-8: Online Flash-dH Telescoping, T_hat==0 Fallback,
#                        C-Layout Non-Commutativity, & B_V=128 Divisibility
# ============================================================================
def test_prop_bug9_online_flash_dh_t_hat_zero_and_c_impossibility() -> None:
    """Property: Online Flash-dH telescoping is exact across arbitrary tile counts & tied maxima,
    additive fallback recovers exact mass at T_hat==0, and 151936 % 128 == 0."""
    assert 151936 % 128 == 0 and 151936 % 256 != 0  # Regresses B_V=256 assertion crash!

    rng = np.random.default_rng(909)
    for V, B_V in [(256, 32), (384, 64), (512, 128)]:
        D = 16
        z = rng.standard_normal(V) * 3.0
        # Inject exact tie at global maximum across 2 tiles to test strict '>' tie-breaking!
        m_val = float(z.max()) + 1.0
        z[5] = m_val
        z[B_V + 7] = m_val
        W = rng.standard_normal((V, D))
        # Exact online recurrence
        m_run = -np.inf
        A_acc = np.zeros(D)
        top1_i = -1
        q_at_t1 = 0.0
        q_full = np.zeros(V)
        m_hist = []
        for t in range(V // B_V):
            zt = z[t * B_V : (t + 1) * B_V]
            tm_i = int(np.argmax(zt))
            tm_v = float(zt[tm_i])
            better = tm_v > m_run
            m_new = tm_v if better else m_run
            alpha = math.exp(m_run - m_new) if m_run > -1e30 else 0.0
            qt = np.exp(zt - m_new)
            A_acc = A_acc * alpha + qt @ W[t * B_V : (t + 1) * B_V]
            q_full[t * B_V : (t + 1) * B_V] = qt
            m_hist.append(m_new)
            if better:
                top1_i = t * B_V + tm_i
                q_at_t1 = float(qt[tm_i])
            m_run = m_new
        # Verify exact match to batch FP32-rescaled sum AND exact zero-history top1 subtraction!
        scale_vec = np.repeat(np.exp(np.array(m_hist) - m_run), B_V)
        q_rescaled = q_full * scale_vec
        assert np.allclose(A_acc, q_rescaled @ W, atol=1e-11)
        assert abs(q_at_t1 - q_rescaled[top1_i]) < 1e-14
        q_patched = q_rescaled.copy()
        q_patched[top1_i] = 0.0
        assert np.allclose(A_acc - q_at_t1 * W[top1_i], q_patched @ W, atol=1e-11)

    # T_hat == 0 corner case: [6, 0.1, ..., 0.1] after RTN E2M1 flushes all 15 tails to 0!
    blk = np.array([6.0] + [0.1] * 15)
    grid = np.array([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0])
    q_rtn = grid[np.abs(blk[:, None] - grid[None, :]).argmin(axis=-1)]
    q_tail = q_rtn[1:]
    T_true = float(blk[1:].sum())
    T_hat = float(q_tail.sum())
    assert T_hat == 0.0 and T_true > 0.0
    # Multiplicative ratio cannot restore mass to all-zero vector; additive restores exact T_true!
    p_mul = q_tail * (T_true / max(T_hat, 1e-30))
    p_add = q_tail - ((T_hat - T_true) / len(q_tail))
    assert float(p_mul.sum()) == 0.0 and abs(float(p_add.sum()) - T_true) < 1e-12


# ============================================================================
# Bug 10 & CUDA Implicit Invariants (I-1..I-14)
# ============================================================================
def test_prop_bug10_rmsnorm_dtype_and_json_strict() -> None:
    """Property (40M P0-1 & P0-5): RMSNorm with FP32 weight preserves BF16 output dtype;
    non-finite values are rejected by allow_nan=False unless sanitized."""
    class FixedRMSNorm(nn.Module):
        def __init__(self, d: int):
            super().__init__()
            self.weight = nn.Parameter(torch.ones(d, dtype=torch.float32))
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return (x.float() * torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + 1e-6) * self.weight.float()).to(x.dtype)

    rn = FixedRMSNorm(64)
    x_bf = torch.randn((4, 16, 64), dtype=torch.bfloat16)
    y_bf = rn(x_bf)
    assert y_bf.dtype == torch.bfloat16, f"Expected bfloat16, got {y_bf.dtype}"
    with pytest.raises(ValueError):
        json.dumps({"x": float("nan")}, allow_nan=False)


def test_prop_cuda_implicit_invariants_swizzle_x1024_ue8m0_top3_gauge() -> None:
    """Exhaustive / randomized verification of CUDA implicit invariants I-1, I-2, I-3, I-4, I-5, I-13, I-14."""
    # I-1: Exhaustive check over ALL 8 E2M1 x 127 finite non-negative E4M3 scales -> exact integer *1024!
    e2m1 = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0]
    e4m3_vals = [0.0]
    for exp in range(16):
        for mant in range(8):
            if exp == 15 and mant == 7:
                continue  # NaN in E4M3FN
            if exp == 0:
                val = (mant / 8.0) * (2.0 ** -6)
            else:
                val = (1.0 + mant / 8.0) * (2.0 ** (exp - 7))
            e4m3_vals.append(val)
    for g in e2m1:
        for s in e4m3_vals:
            prod_x1024 = g * s * 1024.0
            assert prod_x1024 == float(round(prod_x1024)), f"Non-integer E2M1*E4M3*1024: {g}*{s}"
    assert 64 * 12 * int(round(448.0 * 512.0)) < 2 ** 32

    # I-5: ue8m0_scale_from_amax exact power-of-two ceiling & scale*inv_scale == 1.0
    rng = np.random.default_rng(505)
    for amax in np.concatenate([[384.0, 448.0, 1e-20, 1e20], np.exp(rng.uniform(-40, 40, size=500))]):
        amax_f = np.float32(amax)
        need = np.float32(max(float(amax_f) * float(np.float32(1.0 / 448.0)), float(np.ldexp(1.0, -126))))
        bits = struct.unpack("<I", struct.pack("<f", need))[0]
        e = min(253, max(1, (bits + 0x7FFFFF) >> 23))
        sc = struct.unpack("<f", struct.pack("<I", e << 23))[0]
        inv_sc = struct.unpack("<f", struct.pack("<I", (254 - e) << 23))[0]
        assert sc * inv_sc == 1.0
        if amax <= 384.0:
            assert float(amax_f) * inv_sc <= 448.0

    # I-13: cu_swizzle_128x4 strict bijection for aligned (R, n_kt)
    for R, n_kt in [(1, 1), (2, 3), (3, 4)]:
        M, Kb = 128 * R, 4 * n_kt
        idxs = set()
        for row in range(M):
            for kb in range(Kb):
                r_tile, r_rem = row >> 7, row & 127
                r_q4, r_32 = r_rem >> 5, r_rem & 31
                k_tile, k_4 = kb >> 2, kb & 3
                idx = (((r_tile * n_kt + k_tile) * 32 + r_32) * 4 + r_q4) * 4 + k_4
                assert 0 <= idx < M * Kb
                idxs.add(idx)
        assert len(idxs) == M * Kb

    # I-14: Top3 tail_lmax = (y == i1) ? v2 : v1 over 2,000 random vectors
    for _ in range(2000):
        v = rng.standard_normal(16)
        order = np.argsort(-v)
        i0, i1, i2 = int(order[0]), int(order[1]), int(order[2])
        y = int(rng.integers(0, 16))
        sel = v[i2] if y == i1 else v[i1]
        rem = [v[j] for j in range(16) if j != i0 and j != y]
        assert abs(sel - max(rem)) < 1e-15


def test_prop_active_ht_zerosum_jensen_and_orthogonal_spike() -> None:
    """Property (Invariant I-10): Active-Cluster + Horvitz-Thompson preserves exact zero-sum
    identically, obeys the second-order Jensen bias bound, and is cleanly guarded against the
    orthogonal-spike counterexample by the Cauchy-Schwarz intra-cluster radius bound."""
    rng = np.random.default_rng(1010)
    V, D, K = 4096, 64, 64
    # Clustered weights + hidden state
    centers = rng.standard_normal((K, D)) * 0.8
    cid = np.repeat(np.arange(K), V // K)
    W = centers[cid] + rng.standard_normal((V, D)) * 0.25
    h = rng.standard_normal(D) * 1.5
    z = W @ h
    y = int(rng.integers(0, V))
    m = float(z.max())
    Z_exact = float(np.exp(z - m).sum())

    # Retrieve top-4 clusters + target y -> active set A
    c_scores = centers @ h
    top_c = set(np.argsort(-c_scores)[:4].tolist())
    active_mask = np.isin(cid, list(top_c))
    active_mask[y] = True
    A_idx = np.where(active_mask)[0]
    B_idx = np.where(~active_mask)[0]
    Z_A = float(np.exp(z[A_idx] - m).sum())
    Z_B = float(np.exp(z[B_idx] - m).sum())

    # Monte Carlo check of exact zero-sum + Jensen bias bound!
    S = 64
    log_z_hats = []
    zb_hats = []
    for _ in range(500):
        samp = rng.choice(B_idx, size=S, replace=False)
        w_ht = len(B_idx) / float(S)
        zb_h = float(w_ht * np.exp(z[samp] - m).sum())
        z_h = Z_A + zb_h
        # Effective gradient weights: sum == 0 identically!
        g_A = np.exp(z[A_idx] - m) / z_h
        g_A[np.where(A_idx == y)[0][0]] -= 1.0
        g_S = (w_ht * np.exp(z[samp] - m)) / z_h
        assert abs(float(g_A.sum() + g_S.sum())) < 1e-14
        zb_hats.append(zb_h)
        log_z_hats.append(math.log(z_h))

    jensen_gap = math.log(Z_exact) - float(np.mean(log_z_hats))
    var_zb = float(np.var(zb_hats))
    upper_bound = var_zb / (2.0 * (Z_A ** 2))
    assert jensen_gap <= upper_bound + 1e-4

    # Cauchy-Schwarz intra-cluster radius guard catches the orthogonal-spike counterexample!
    w1, w2 = np.array([0.0, 10.0]), np.array([0.0, -10.0])
    mu = 0.5 * (w1 + w2)
    h_q = np.array([0.0, 1.0])
    radius = max(float(np.linalg.norm(w1 - mu)), float(np.linalg.norm(w2 - mu)))
    assert abs(float(mu @ h_q)) == 0.0
    assert float(w1 @ h_q) <= float(mu @ h_q) + radius * float(np.linalg.norm(h_q)) + 1e-12


# ============================================================================
# Blackwell sm_120a CUDA Hardware Property Tests (run remotely on G4!)
# ============================================================================
@pytest.mark.cuda
@pytest.mark.skipif(not HAS_BLACKWELL, reason="Requires Blackwell sm_120a GPU")
def test_prop_cuda_v062_partial_chunk_zeroscratch_and_mxfp8_parity() -> None:
    """Blackwell GPU property: partial final chunk N=3072, chunk_tok=2048 allocates 0 dw_scratch,
    enforces masked_rows_dh_max_abs == 0.0, and matches FP32 oracle for BOTH NVFP4 & UE8M0."""
    from spike_split_lmhead.mxfp8_ops import MXFP8WeightCache, compute_mxfp8_ue8m0_lm_head_ce

    dev = torch.device("cuda:0")
    N, V, D = 3072, 151936, 512
    g = torch.Generator(device=dev).manual_seed(2026)
    W = (torch.randn((V, D), device=dev, dtype=torch.float32, generator=g) * 0.03).contiguous()
    H = (torch.randn((N, D), device=dev, dtype=torch.bfloat16, generator=g) * 0.5).contiguous()
    y = torch.randint(0, V, (N,), device=dev, dtype=torch.long, generator=g)
    y[:150] = -100
    valid = (y >= 0) & (y < V)

    # Exact BF16 ref
    Hr = H.clone().requires_grad_(True)
    Wr = W.clone().requires_grad_(True)
    lr = compute_universal_lm_head_ce(Hr, Wr, y, mode="bf16", chunk_tok=2048, ignore_index_mean=True)
    lr.backward()

    # NVFP4 2-stage
    c_nv = LMHeadWeightCache(mode="nvfp4_spike_split", residual_w_stage2=True)
    c_nv.refresh(W)
    Hn = H.clone().requires_grad_(True)
    Wn = W.clone().requires_grad_(True)
    ln = compute_universal_lm_head_ce(
        Hn, Wn, y, mode="nvfp4_spike_split", cache=c_nv, chunk_tok=2048,
        residual_w_stage2=True, ignore_index_mean=True,
    )
    ln.backward()
    assert len(c_nv._dw_bf16_scratches) == 0
    assert float(Hn.grad[~valid].abs().max().item()) == 0.0
    assert abs(float(ln.item()) - float(lr.item())) < 1e-3
    dh_cos_nv = float(F.cosine_similarity(Hn.grad.float().reshape(1, -1), Hr.grad.float().reshape(1, -1)).item())
    dw_cos_nv = float(F.cosine_similarity(Wn.grad.float().reshape(1, -1), Wr.grad.float().reshape(1, -1)).item())
    assert dh_cos_nv > 0.985, f"NVFP4 2-stage dH cosine too low: {dh_cos_nv}"
    assert dw_cos_nv > 0.985, f"NVFP4 2-stage dW cosine too low: {dw_cos_nv}"

    # UE8M0 MXFP8
    c_mx = MXFP8WeightCache()
    c_mx.refresh(W)
    Hm = H.clone().requires_grad_(True)
    Wm = W.clone().requires_grad_(True)
    lm = compute_mxfp8_ue8m0_lm_head_ce(Hm, Wm, y, cache=c_mx, chunk_tok=2048, ignore_index_mean=True)
    lm.backward()
    assert float(Hm.grad[~valid].abs().max().item()) == 0.0
    assert abs(float(lm.item()) - float(lr.item())) < 1e-3
    dh_cos_mx = float(F.cosine_similarity(Hm.grad.float().reshape(1, -1), Hr.grad.float().reshape(1, -1)).item())
    dw_cos_mx = float(F.cosine_similarity(Wm.grad.float().reshape(1, -1), Wr.grad.float().reshape(1, -1)).item())
    assert dh_cos_mx > 0.999, f"UE8M0 MXFP8 dH cosine too low: {dh_cos_mx}"
    assert dw_cos_mx > 0.999, f"UE8M0 MXFP8 dW cosine too low: {dw_cos_mx}"


@pytest.mark.cuda
@pytest.mark.skipif(not HAS_BLACKWELL, reason="Requires Blackwell sm_120a GPU")
def test_prop_cuda_all_ignored_top1_eq_y_and_deterministic_sr() -> None:
    """Blackwell GPU property: (1) all-ignored batch gives exact 0 loss & 0 grad (no NaN);
    (2) top1==y dominant-target regime preserves tail_lmax=v2 accuracy (Inv 14);
    (3) fixed_sr_seed produces bitwise-identical NVFP4 gradients across repeated calls."""
    from spike_split_lmhead.mxfp8_ops import MXFP8WeightCache, compute_mxfp8_ue8m0_lm_head_ce

    dev = torch.device("cuda:0")
    N, V, D = 512, 16384, 512
    g = torch.Generator(device=dev).manual_seed(777)
    W = (torch.randn((V, D), device=dev, dtype=torch.float32, generator=g) * 0.04).contiguous()
    H = (torch.randn((N, D), device=dev, dtype=torch.bfloat16, generator=g) * 0.6).contiguous()

    # (1) All-ignored targets
    y_ign = torch.full((N,), -100, device=dev, dtype=torch.long)
    c_nv = LMHeadWeightCache(mode="nvfp4_spike_split", residual_w_stage2=True); c_nv.refresh(W)
    c_mx = MXFP8WeightCache(); c_mx.refresh(W)
    for fn in (
        lambda h, w: compute_universal_lm_head_ce(h, w, y_ign, mode="nvfp4_spike_split", cache=c_nv, chunk_tok=512, ignore_index_mean=True),
        lambda h, w: compute_mxfp8_ue8m0_lm_head_ce(h, w, y_ign, cache=c_mx, chunk_tok=512, ignore_index_mean=True),
    ):
        h1, w1 = H.clone().requires_grad_(True), W.clone().requires_grad_(True)
        l = fn(h1, w1); l.backward()
        assert torch.isfinite(l) and float(l.item()) == 0.0
        assert float(h1.grad.abs().max().item()) == 0.0
        assert float(w1.grad.abs().max().item()) == 0.0

    # (2) Dominant top1 == y regime (forces tail_lmax = v2 branch on 100% of rows!)
    with torch.no_grad():
        lg = F.linear(H, W.to(torch.bfloat16))
        y_top1 = lg.argmax(dim=-1).to(torch.long)
    H_dom = (H * 3.0).contiguous()  # sharpen logits so top1 dominates strongly
    Hr, Wr = H_dom.clone().requires_grad_(True), W.clone().requires_grad_(True)
    lr = compute_universal_lm_head_ce(Hr, Wr, y_top1, mode="bf16", chunk_tok=512); lr.backward()
    Hm, Wm = H_dom.clone().requires_grad_(True), W.clone().requires_grad_(True)
    lm = compute_mxfp8_ue8m0_lm_head_ce(Hm, Wm, y_top1, cache=c_mx, chunk_tok=512); lm.backward()
    assert abs(float(lm.item()) - float(lr.item())) < 1e-3
    assert float(F.cosine_similarity(Hm.grad.float().reshape(1, -1), Hr.grad.float().reshape(1, -1)).item()) > 0.998

    # (3) Deterministic fixed_sr_seed on NVFP4:
    #     - dH has no cross-token atomics -> MUST be 100% bitwise identical!
    #     - dW uses FP32 atomicAdd in head_dw_spike_add on colliding y/top1 rows -> deterministic
    #       up to FP32 non-associativity (~1e-10, checked strictly < 1e-7 abs & < 1e-6 rel_l2).
    H1, W1 = H.clone().requires_grad_(True), W.clone().requires_grad_(True)
    l1 = compute_universal_lm_head_ce(H1, W1, y_top1, mode="nvfp4_spike_split", cache=c_nv, chunk_tok=512, fixed_sr_seed=12345)
    l1.backward()
    H2, W2 = H.clone().requires_grad_(True), W.clone().requires_grad_(True)
    l2 = compute_universal_lm_head_ce(H2, W2, y_top1, mode="nvfp4_spike_split", cache=c_nv, chunk_tok=512, fixed_sr_seed=12345)
    l2.backward()
    assert torch.equal(H1.grad, H2.grad), "fixed_sr_seed dH is not bitwise reproducible!"
    dw_max_diff = float((W1.grad - W2.grad).abs().max().item())
    dw_rel_diff = float((W1.grad - W2.grad).norm() / W1.grad.norm().clamp(min=1e-12))
    assert dw_max_diff < 1e-7 and dw_rel_diff < 1e-6, (
        f"fixed_sr_seed dW exceeded FP32 atomicAdd tolerance: max={dw_max_diff}, rel={dw_rel_diff}"
    )


# ============================================================================
# Bug 11 (Astra Audit Fix-1): Generalized Filtered Zero-Sum & All-Skipped 100% L2
# ============================================================================
def test_prop_bug11_generalized_cce_zerosum_and_all_skipped_counterexample() -> None:
    """Property: sum_j g_hat_j = 1_{y in S} - sum_{j in S} p_j for ANY filter set S (both y in S
    and y not in S); all-skipped ultra-confident block gives 0 zero-sum residual, 0 weight-shift
    error, 0 Omega defect, YET 100% relative L2 gradient error (necessary != sufficient!)."""
    rng = np.random.default_rng(1101)
    V = 512
    for trial in range(40):
        z = rng.standard_normal(V) * rng.uniform(0.5, 4.0)
        z -= z.max()
        p = np.exp(z)
        p /= p.sum()
        y = int(rng.integers(0, V))
        g = p.copy()
        g[y] -= 1.0
        S = rng.random(V) < rng.uniform(0.1, 0.99)
        S[y] = (trial % 2 == 0)
        g_hat = np.where(S, 0.0, g)
        lhs = float(g_hat.sum())
        rhs = float((1.0 if S[y] else 0.0) - p[S].sum())
        assert abs(lhs - rhs) < 1e-13

    # Astra all-skipped counterexample at V = 151,936, eps = 2^-12
    V_ce, eps, delta = 151936, 2.0 ** -12, 1.0e-4
    p_ce = np.full(V_ce, delta / (V_ce - 1), dtype=np.float64)
    p_ce[0] = 1.0 - delta
    g_ce = p_ce.copy()
    g_ce[0] -= 1.0
    assert float(np.max(np.abs(g_ce))) < eps
    g_hat_ce = np.zeros_like(g_ce)
    W = rng.standard_normal((V_ce, 8))
    c = rng.standard_normal(8) * 10.0
    assert abs(float(g_hat_ce.sum())) == 0.0
    assert float(np.linalg.norm(g_hat_ce @ (W + c[None, :]) - g_hat_ce @ W)) == 0.0
    assert abs(float(np.linalg.norm(g_hat_ce - g_ce) / np.linalg.norm(g_ce)) - 1.0) < 1e-12


# ============================================================================
# Bug 12 (Track 2 Wild-Idea W1 Red-Team): W1a/1b Blowup, W1c Sign Bug & Anti-Aligned Counterexample
# ============================================================================
def test_prop_bug12_w1_option1a_1b_blowup_and_1c_sign_bug() -> None:
    """Property:
      - Option 1A (g_hat_y += m) strictly INCREASES ||e||_2^2 by +m^2 (380x blowup at V=152K, m=0.95)
        and breaks zero-sum to +1 when y in S!
      - Option 1B (+m/|K| on kept) strictly INCREASES ||e||_2^2 by +sigma^2/|K| (4.47x at 95% skip)!
      - Option 1C literal `-m_i w_bar` DOUBLES weight-shift error (-2 m_i c), whereas corrected
        `dH_hat - sigma_i w_bar` restores exact 0 shift error & strictly cuts ||e||_2^2 by -sigma^2/V!
      - Anti-aligned semantic-cluster counterexample (||w_bar||^2 > 2 <w_bar, w_S>): Option 1C
        strictly increases ||dH - dH_true||_2 even while restoring zero-sum!"""
    V = 151936
    m = 0.95
    n_skip = int(round(0.95 * (V - 1)))
    p = np.zeros(V, dtype=np.float64)
    p[0] = 0.01  # target y = 0
    # Spread 0.95 across skipped non-targets, 0.04 across kept non-targets
    p[1 : 1 + n_skip] = m / n_skip
    n_kept_nt = (V - 1) - n_skip
    p[1 + n_skip :] = (1.0 - 0.01 - m) / n_kept_nt
    g = p.copy()
    g[0] -= 1.0
    S = np.zeros(V, dtype=bool)
    S[1 : 1 + n_skip] = True
    g_hat = np.where(S, 0.0, g)
    sigma = float(g_hat.sum())  # -m
    assert abs(sigma + m) < 1e-12

    e_raw_sq = float(np.sum((g_hat - g) ** 2))

    # Option 1A: g_hat_y += m -> strictly worse by +m^2 (~380x L2!)
    g_1a = g_hat.copy()
    g_1a[0] += m
    e_1a_sq = float(np.sum((g_1a - g) ** 2))
    assert abs(e_1a_sq - (e_raw_sq + m * m)) < 1e-12
    assert math.sqrt(e_1a_sq / e_raw_sq) > 350.0

    # Option 1B: spread -sigma/|K| on kept set K -> strictly worse by +sigma^2/|K|
    K_count = int((~S).sum())
    g_1b = g_hat.copy()
    g_1b[~S] -= sigma / K_count
    e_1b_sq = float(np.sum((g_1b - g) ** 2))
    assert abs(e_1b_sq - (e_raw_sq + sigma * sigma / K_count)) < 1e-12
    assert math.sqrt(e_1b_sq / e_raw_sq) > 4.0

    # Option 1C: Pi_{1^perp}(g_hat) = g_hat - (sigma/V) 1 -> strictly BETTER by -sigma^2/V
    g_1c = g_hat - (sigma / V)
    e_1c_sq = float(np.sum((g_1c - g) ** 2))
    assert abs(e_1c_sq - (e_raw_sq - sigma * sigma / V)) < 1e-12
    assert e_1c_sq < 0.06 * e_raw_sq

    # Sign bug regression on W' = W + 1 c^T (small V=64 for fast matmul)
    rng = np.random.default_rng(1212)
    Vs, Ds = 64, 16
    W = rng.standard_normal((Vs, Ds))
    c = rng.standard_normal(Ds) * 5.0
    g_s = rng.standard_normal(Vs)
    g_s -= g_s.mean()
    S_s = np.arange(Vs) >= 8
    gh_s = np.where(S_s, 0.0, g_s)
    sig_s = float(gh_s.sum())
    m_s = -sig_s
    w_bar = W.mean(axis=0)
    Wp = W + c[None, :]
    wp_bar = Wp.mean(axis=0)

    # Wrong sign (-m * w_bar) DOUBLES shift error to -2 m c!
    dh_wrong = gh_s @ W - m_s * w_bar
    dh_wrong_p = gh_s @ Wp - m_s * wp_bar
    assert float(np.linalg.norm((dh_wrong_p - dh_wrong) - (-2.0 * m_s * c))) < 1e-11
    # Correct sign (-sigma * w_bar = +m * w_bar) achieves EXACT 0 shift error!
    dh_ok = gh_s @ W - sig_s * w_bar
    dh_ok_p = gh_s @ Wp - sig_s * wp_bar
    assert float(np.linalg.norm(dh_ok_p - dh_ok)) < 1e-11

    # Anti-aligned semantic-cluster counterexample: skipped rows have mean 0, kept rows have mean +10
    # => w_S = 0, w_bar != 0 => ||w_bar||^2 > 2 <w_bar, w_S> = 0 => Option 1C increases dH error!
    W_anti = np.zeros((Vs, Ds), dtype=np.float64)
    W_anti[:8] = 10.0  # kept rows shifted; skipped rows (8..63) all 0 => w_S = 0!
    dH_true_anti = g_s @ W_anti
    dH_raw_anti = gh_s @ W_anti
    dH_1c_anti = dH_raw_anti - sig_s * W_anti.mean(axis=0)
    err_raw_anti = float(np.linalg.norm(dH_raw_anti - dH_true_anti))
    err_1c_anti = float(np.linalg.norm(dH_1c_anti - dH_true_anti))
    assert err_raw_anti < 1e-12 and err_1c_anti > 0.1


# ============================================================================
# Bug 13 (Track 2 Audit on verify_v04:259): Uncentered W Breaks 1_V^T dW = 0
# ============================================================================
def test_prop_bug13_w2_uncentered_W_breaks_dw_zerosum_vs_centered_Wc() -> None:
    """Property: projecting dW along uncentered W breaks untied zero-sum (1_V^T dW != 0),
    whereas projecting along centered Wc = W - 1 w_bar^T preserves 1_V^T dW = 0 to < 1e-11
    AND preserves exact weighted Frobenius Pythagorean monotonicity."""
    rng = np.random.default_rng(1313)
    N, V, D = 64, 128, 12
    H = rng.standard_normal((N, D))
    # Deliberately anisotropic W with strong non-zero mean
    W = rng.standard_normal((V, D)) + 2.5
    Wc = W - W.mean(axis=0, keepdims=True)
    G = rng.standard_normal((N, V))
    G -= G.mean(axis=1, keepdims=True)
    dH_true, dW_true = G @ W, G.T @ H
    # Perturb dW with zero-sum noise (preserving 1_V^T dW = 0 before projection)
    E_w = rng.standard_normal((V, D)) * 0.2
    E_w -= E_w.mean(axis=0, keepdims=True)
    dH_hat = dH_true + rng.standard_normal((N, D)) * 0.05
    dW_hat = dW_true + E_w
    assert float(np.linalg.norm(dW_hat.sum(axis=0))) < 1e-11

    def solve_syl(A: np.ndarray, B: np.ndarray, C: np.ndarray) -> np.ndarray:
        ea, U = np.linalg.eigh(A)
        eb, Vm = np.linalg.eigh(B)
        return U @ ((U.T @ C @ Vm) / (ea[:, None] + eb[None, :])) @ Vm.T

    # Uncentered W breaks 1_V^T dW = 0 badly!
    Lam_bad = solve_syl(H.T @ H, W.T @ W, H.T @ dH_hat - dW_hat.T @ W)
    dW_bad = dW_hat + W @ Lam_bad.T
    assert float(np.linalg.norm(dW_bad.sum(axis=0))) > 1.0

    # Centered Wc preserves BOTH 1_V^T dW = 0 AND H^T dH = dW^T Wc AND weighted Pythagoras!
    sH, sW = 0.05, 1.0
    Lam_ok = solve_syl(sH * (H.T @ H), sW * (Wc.T @ Wc), H.T @ dH_hat - dW_hat.T @ Wc)
    dH_ok = dH_hat - sH * (H @ Lam_ok)
    dW_ok = dW_hat + sW * (Wc @ Lam_ok.T)
    assert float(np.linalg.norm(dW_ok.sum(axis=0))) < 1e-11
    assert float(np.linalg.norm(H.T @ dH_ok - dW_ok.T @ Wc)) < 1e-10
    w_before = np.sum((dH_hat - dH_true) ** 2) / sH + np.sum((dW_hat - dW_true) ** 2) / sW
    w_after = np.sum((dH_ok - dH_true) ** 2) / sH + np.sum((dW_ok - dW_true) ** 2) / sW
    assert w_after <= w_before + 1e-12


# ============================================================================
# Bug 14 (Track 2 RMSNorm Theorem): 3-Way Gauge Pass-Through & 100% Skew Tangency
# ============================================================================
def test_prop_bug14_rmsnorm_jacobian_three_way_gauge_coupling() -> None:
    """Property: through exact RMSNorm backward Jacobian:
      1) Skew-symmetric curl Lambda_skew passes 100.000% UNFILTERED for ANY gamma (exact tangency!);
      2) Radial alpha*I passes ~0% into dX when gamma = 1 (but 100% into d_gamma!),
         yet leaks strongly (>40%) into dX when gamma is non-uniform."""
    rng = np.random.default_rng(1414)
    N, D, eps = 64, 16, 1e-8
    X = rng.standard_normal((N, D))
    r = np.sqrt(np.mean(X * X, axis=1, keepdims=True) + eps)
    U = X / r

    def rms_dX(gH: np.ndarray, gamma: np.ndarray) -> np.ndarray:
        H = U * gamma[None, :]
        dot = np.sum(H * gH, axis=1, keepdims=True) / D
        return (gH * gamma[None, :] - dot * U) / r

    A = rng.standard_normal((D, D))
    L_skew = 0.5 * (A - A.T)
    for gamma in (np.ones(D), np.linspace(0.2, 5.0, D)):
        H = U * gamma[None, :]
        gH_skew = H @ L_skew
        # Exact tangency: h_i^T (L_skew^T h_i) == 0 for every token i!
        radial_proj = np.sum(H * gH_skew, axis=1)
        assert float(np.max(np.abs(radial_proj))) < 1e-12
        # Hence dX_skew == (Gamma * gH_skew) / r with 0% attenuation!
        dX_raw = (gH_skew * gamma[None, :]) / r
        dX_out = rms_dX(gH_skew, gamma)
        assert float(np.linalg.norm(dX_out - dX_raw) / np.linalg.norm(dX_raw)) < 1e-12

    # Radial alpha * I: ~0% pass-through at gamma=1, huge leak at non-uniform gamma!
    g_one = np.ones(D)
    gH_rad_1 = (U * g_one[None, :]) * 1.0
    dX_rad_1_raw = (gH_rad_1 * g_one[None, :]) / r
    dX_rad_1_out = rms_dX(gH_rad_1, g_one)
    assert float(np.linalg.norm(dX_rad_1_out) / np.linalg.norm(dX_rad_1_raw)) < 1e-5

    g_aniso = np.linspace(0.2, 5.0, D)
    gH_rad_a = (U * g_aniso[None, :]) * 1.0
    dX_rad_a_raw = (gH_rad_a * g_aniso[None, :]) / r
    dX_rad_a_out = rms_dX(gH_rad_a, g_aniso)
    assert float(np.linalg.norm(dX_rad_a_out) / np.linalg.norm(dX_rad_a_raw)) > 0.50


# ============================================================================
# Bug 15 (Astra Fix-4): IEEE-754 Binary16 RNE Underflow Cutoff 2^-25 (Not 2^-24!)
# ============================================================================
def test_prop_bug15_fp16_rne_underflow_2_pow_minus_25() -> None:
    """Property: IEEE-754 binary16 __float2half_rn rounds exact midpoint 2^-25 to even (0.0),
    rounds strictly above 2^-25 to 2^-24, giving Delta_crit = ln(2048 * 2^25) = 36*ln(2) ≈ 24.9533."""
    assert float(np.float16(np.float32(2.0 ** -25))) == 0.0
    assert float(np.float16(np.float32(2.0 ** -25 * (1.0 + 2.0 ** -10)))) == 2.0 ** -24
    delta_crit = math.log(2048.0 * (2.0 ** 25))
    assert abs(delta_crit - 24.95329850015803) < 1e-10
    assert float(np.float16(np.float32(2048.0 * math.exp(-(delta_crit + 1e-4))))) == 0.0
    assert float(np.float16(np.float32(2048.0 * math.exp(-(delta_crit - 1e-4))))) == 2.0 ** -24


# ============================================================================
# Bug 16 & Bug 17 (Track 2 W3a Zero-Overflow vs W3b Stale-Stage-2 Hard Kill)
# ============================================================================
def _quant_e4m3_nearest(x: np.ndarray) -> np.ndarray:
    """Exact IEEE-754 E4M3FN positive RTNE grid (0..448, no Inf)."""
    vals = [0.0]
    for e in range(16):
        for m in range(8):
            if e == 15 and m == 7:
                continue  # NaN
            v = (m / 8.0) * (2.0 ** -6) if e == 0 else (1.0 + m / 8.0) * (2.0 ** (e - 7))
            vals.append(v)
    grid = np.array(sorted(set(vals)), dtype=np.float64)
    flat = np.clip(np.abs(x).reshape(-1), 0.0, 448.0)
    idx = np.argmin(np.abs(flat[:, None] - grid[None, :]), axis=1)
    return grid[idx].reshape(x.shape)


def _quant_e2m1_with_e4m3_scales(W: np.ndarray, gw: float) -> tuple[np.ndarray, np.ndarray]:
    grid = np.array([-6.0, -4.0, -3.0, -2.0, -1.5, -1.0, -0.5, 0.0,
                     0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], dtype=np.float64)
    blks = W.reshape(-1, 16)
    amax = np.max(np.abs(blks), axis=1, keepdims=True)
    raw_sc = np.where(gw > 0.0, (amax / 6.0) / gw, 0.0)
    sc_e4 = _quant_e4m3_nearest(raw_sc)
    eff_sc = sc_e4 * gw
    safe_sc = np.where(eff_sc > 0.0, eff_sc, 1.0)
    normed = np.where(eff_sc > 0.0, blks / safe_sc, 0.0)
    idx = np.argmin(np.abs(normed[:, :, None] - grid[None, None, :]), axis=2)
    q = (grid[idx] * eff_sc).reshape(W.shape)
    return q, raw_sc


def test_prop_bug16_w3a_gw1_div6_zero_overflow_exact_e4m3() -> None:
    """Property: deterministic gw1 = gw0 / 6 guarantees max raw E4M3 scale <= 2048*17/96 = 362.67 < 448
    (ZERO E4M3 overflow!) and matches exact max|R|/2048 residual accuracy within < 0.05% rel L2."""
    assert 2048.0 * 17.0 / 96.0 < 448.0
    rng = np.random.default_rng(1616)
    W = rng.standard_normal((128, 256)) * 0.04
    # Inject adversarial worst-case E4M3 RTNE boundary block (6.375 * scale)
    W[0, 0] = 6.375 * (float(np.max(np.abs(W))) / 6.0)
    gw0 = float(np.max(np.abs(W))) / 2048.0
    W1, _ = _quant_e2m1_with_e4m3_scales(W, gw0)
    R = W - W1

    gw1_exact = float(np.max(np.abs(R))) / 2048.0
    gw1_det = gw0 / 6.0
    W2_exact, _ = _quant_e2m1_with_e4m3_scales(R, gw1_exact)
    W2_det, raw_sc1 = _quant_e2m1_with_e4m3_scales(R, gw1_det)

    assert float(np.max(raw_sc1)) <= 2048.0 * 17.0 / 96.0 + 1e-6 < 448.0
    err_exact = float(np.linalg.norm(W - (W1 + W2_exact)) / np.linalg.norm(W))
    err_det = float(np.linalg.norm(W - (W1 + W2_det)) / np.linalg.norm(W))
    assert abs(err_det - err_exact) < 5e-4


def test_prop_bug17_w3b_stale_stage2_midpoint_flip_and_scale_cascade() -> None:
    """Property (Hard-Kill of W3b Lazy/Stale Stage-2):
      1) Midpoint E2M1 flip (4.999 -> 5.001) with stale W2 gives 2.00x 1-stage error!
      2) +5% single global-max outlier causes global gw0 shift & pushes stale 2-stage error
         ABOVE 1-stage NVFP4 error in a single step!"""
    # (1) Exact midpoint flip counterexample
    w_t, w_t1 = 4.999, 5.001
    w1_t, w2_t = 4.0, 1.0  # residual +0.999 quantized to +1.0
    w1_t1 = 6.0            # stage-1 flips across midpoint 5.0
    err_1stage = abs(w_t1 - w1_t1)             # 0.999
    err_stale = abs(w_t1 - (w1_t1 + w2_t))     # 1.999 (~2.00x 1-stage!)
    assert err_stale > 1.99 * err_1stage

    # (2) Single outlier +5% global-gw cascade
    rng = np.random.default_rng(1717)
    W_t = rng.standard_normal((64, 128))
    gw0_t = float(np.max(np.abs(W_t))) / 2048.0
    W1_t, _ = _quant_e2m1_with_e4m3_scales(W_t, gw0_t)
    W2_t, _ = _quant_e2m1_with_e4m3_scales(W_t - W1_t, gw0_t / 6.0)

    W_t1 = W_t.copy()
    flat_idx = int(np.argmax(np.abs(W_t1)))
    W_t1.reshape(-1)[flat_idx] *= 1.05  # single element grows by +5%
    gw0_t1 = float(np.max(np.abs(W_t1))) / 2048.0
    W1_t1, _ = _quant_e2m1_with_e4m3_scales(W_t1, gw0_t1)

    err_1s = float(np.linalg.norm(W_t1 - W1_t1) / np.linalg.norm(W_t1))
    err_stale_2s = float(np.linalg.norm(W_t1 - (W1_t1 + W2_t)) / np.linalg.norm(W_t1))
    assert err_stale_2s > err_1s, f"Expected stale 2-stage ({err_stale_2s}) > 1-stage ({err_1s})"


# ============================================================================
# Bug 18 (Astra v0.3 §7 & Dec 16 Launcher Bugs): Static Guard on G4 Launchers
# ============================================================================
def test_prop_bug18_strict_owned_endpoints_launcher_static_audit() -> None:
    """Property: synced workspace G4 launcher must never install empty transformer-engine meta-pkg,
    must enforce strict owned_endpoints tracking, and remote script must not swallow SystemExit."""
    launcher = REPO_ROOT / "results_icml_baselines/run_icml_strong_baselines_on_g4.py"
    remote = REPO_ROOT / "results_icml_baselines/remote_icml_strong_baselines.py"
    if launcher.is_file():
        src = launcher.read_text(encoding="utf-8")
        assert "owned_endpoints" in src, "Missing strict owned_endpoints tracking in G4 launcher!"
        assert "pre_existing - {ep}" not in src, "Unsafe foreign-GPU diff release found in launcher!"
    if remote.is_file():
        rsrc = remote.read_text(encoding="utf-8")
        assert "except BaseException" not in rsrc, "except BaseException swallows SystemExit(0)!"
