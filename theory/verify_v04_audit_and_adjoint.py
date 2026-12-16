#!/usr/bin/env python3
"""
Exact CPU verification (0 CU) for Astra Audit v0.3->v0.4 fixes AND the new
Dual-Path Bilinear / GL(D)-Gauge Adjoint Consistency Invariant (H^T dH = dW^T W).

Separates strictly:
  - Exact rational / IEEE-754 floating-point checks
  - Numerical random-trial checks (explicitly labeled as numerical, NOT formal proofs)
  - Honest empirical measurement of gauge-defect magnitude on isotropic vs structured errors
"""
import json
import math
from pathlib import Path
import numpy as np


def solve_spd_sylvester(A: np.ndarray, B: np.ndarray, C: np.ndarray) -> np.ndarray:
    """Exact closed-form solver for A X + X B = C when A, B are symmetric positive definite."""
    eigA, U = np.linalg.eigh(A)
    eigB, V = np.linalg.eigh(B)
    Ct = U.T @ C @ V
    Xt = Ct / (eigA[:, None] + eigB[None, :])
    return U @ Xt @ V.T

OUT = Path(__file__).with_name("v04_audit_and_adjoint_verify.json")


def check_fix1_generalized_zerosum_and_counterexample():
    """
    Verify: sum_j g_hat_j = 1_{y in S} - sum_{j in S} p_j
    And Astra's counterexample: ultra-confident block where y in S and all |g_j| < eps
    => zero-sum error = 0, weight-shift error = 0, YET relative L2 error = 100%!
    """
    rng = np.random.default_rng(20261216)
    V = 1024
    max_identity_err = 0.0
    for trial in range(50):
        logits = rng.standard_normal(V) * rng.uniform(0.5, 5.0)
        logits -= logits.max()
        p = np.exp(logits)
        p /= p.sum()
        y = int(rng.integers(0, V))
        g = p.copy()
        g[y] -= 1.0
        # Test arbitrary filter sets S (some containing y, some excluding y)
        mask_S = rng.random(V) < rng.uniform(0.1, 0.99)
        if trial % 2 == 0:
            mask_S[y] = True
        else:
            mask_S[y] = False
        g_hat = g.copy()
        g_hat[mask_S] = 0.0
        lhs = float(g_hat.sum())
        rhs = float((1.0 if mask_S[y] else 0.0) - p[mask_S].sum())
        max_identity_err = max(max_identity_err, abs(lhs - rhs))

    # Astra's counterexample: target logit >> all others so max_j |g_j| < eps_bf16 / 32 = 2^-12
    eps = 2.0 ** -12  # 0.000244140625
    V_ce = 151936
    # Suppose p_y = 1 - 1e-4 => |g_y| = 1e-4 < 2^-12, and all non-target p_j = 1e-4/(V-1) << 2^-12
    delta = 1.0e-4
    assert delta < eps
    p_ce = np.full(V_ce, delta / (V_ce - 1), dtype=np.float64)
    p_ce[0] = 1.0 - delta
    g_ce = p_ce.copy()
    g_ce[0] -= 1.0
    assert float(np.max(np.abs(g_ce))) < eps
    # CCE skips entire block => S = {0, ..., V-1}, g_hat = 0
    g_hat_ce = np.zeros_like(g_ce)
    zero_sum_residual = abs(float(g_hat_ce.sum()))
    # Check weight-shift invariance on g_hat_ce:
    W = rng.standard_normal((V_ce, 8))
    c = rng.standard_normal(8) * 10.0
    dH_orig = g_hat_ce @ W
    dH_shift = g_hat_ce @ (W + c[None, :])
    shift_diff = float(np.linalg.norm(dH_shift - dH_orig))
    rel_l2_err = float(np.linalg.norm(g_hat_ce - g_ce) / np.linalg.norm(g_ce))

    return {
        "evidence_tier": "numerical_verification_of_algebraic_identity",
        "generalized_identity_max_abs_err_50_trials": max_identity_err,
        "astra_all_skipped_counterexample": {
            "V": V_ce,
            "filter_eps": eps,
            "max_abs_true_grad": float(np.max(np.abs(g_ce))),
            "zero_sum_residual": zero_sum_residual,
            "weight_shift_diff_norm": shift_diff,
            "relative_l2_gradient_error": rel_l2_err,
        },
        "passed": max_identity_err < 1e-13 and zero_sum_residual == 0.0 and shift_diff == 0.0 and abs(rel_l2_err - 1.0) < 1e-12,
    }


def check_fix4_fp16_rne_underflow():
    """
    Verify IEEE-754 binary16 round-to-nearest-even (__float2half_rn) underflow boundary:
      - Min positive FP16 subnormal = 2^-24
      - Exact halfway tie 2^-25 rounds to EVEN => 0.0!
      - Strictly above 2^-25 (e.g. 2^-25 * (1 + 2^-10)) rounds UP to 2^-24!
      - With row scale 2048 = 2^11, Delta_crit = ln(2048 * 2^25) = 36 * ln(2) = 24.9532985...
    """
    half_tie = np.float32(2.0 ** -25)
    above_tie = np.float32(2.0 ** -25 * (1.0 + 2.0 ** -10))
    below_tie = np.float32(2.0 ** -25 * (1.0 - 2.0 ** -10))
    min_sub = np.float32(2.0 ** -24)

    f16_tie = float(np.float16(half_tie))
    f16_above = float(np.float16(above_tie))
    f16_below = float(np.float16(below_tie))
    f16_min_sub = float(np.float16(min_sub))

    delta_crit = math.log(2048.0 * (2.0 ** 25))
    # Verify exp(-Delta) * 2048 just above and below delta_crit
    val_flush = float(np.float16(np.float32(2048.0 * math.exp(-(delta_crit + 1e-4)))))
    val_survive = float(np.float16(np.float32(2048.0 * math.exp(-(delta_crit - 1e-4)))))

    return {
        "evidence_tier": "exact_ieee754_binary16_rne_check",
        "fp16_of_2_pow_minus_25_exact_tie": f16_tie,
        "fp16_of_below_tie": f16_below,
        "fp16_of_above_tie": f16_above,
        "fp16_of_min_subnormal_2_pow_minus_24": f16_min_sub,
        "delta_crit_36_ln2": delta_crit,
        "val_at_delta_plus_1e4": val_flush,
        "val_at_delta_minus_1e4": val_survive,
        "passed": (
            f16_tie == 0.0
            and f16_below == 0.0
            and f16_above == 2.0 ** -24
            and f16_min_sub == 2.0 ** -24
            and val_flush == 0.0
            and val_survive == 2.0 ** -24
        ),
    }


def quantize_e2m1_block16(x: np.ndarray):
    """Exact NVFP4 E2M1 RTN per-16-element block quantization (FP32 scale idealization for contraction check)."""
    grid = np.array([-6.0, -4.0, -3.0, -2.0, -1.5, -1.0, -0.5, 0.0,
                     0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], dtype=np.float64)
    orig_shape = x.shape
    flat = x.reshape(-1, 16)
    amax = np.max(np.abs(flat), axis=1, keepdims=True)
    scale = np.where(amax > 0, amax / 6.0, 1.0)
    normed = flat / scale
    # nearest grid point (ties to even handled cleanly enough for bound test)
    idx = np.argmin(np.abs(normed[:, :, None] - grid[None, None, :]), axis=2)
    q = grid[idx] * scale
    return q.reshape(orig_shape)


def check_fix3_two_stage_contraction():
    """
    Verify Two-Stage NVFP4 RTN contraction:
      Stage 1: W1 = Q_e2m1(W), R = W - W1
      Stage 2: W2 = Q_e2m1(R), W_hat = W1 + W2
    Exact RTN worst-case per-element error on E2M1 grid [0, 0.5, 1, 1.5, 2, 3, 4, 6]:
      max gap is 2.0 (between 4 and 6) => max abs err <= 1.0 * (amax/6) = amax / 6
      So block amax(R) <= amax(W) / 6 => worst-case 2-stage contraction <= 1/6 (on block L_inf)!
    Also measure RMS contraction across 100 Gaussian blocks.
    """
    rng = np.random.default_rng(42)
    W = rng.standard_normal((512, 64))
    W1 = quantize_e2m1_block16(W)
    R = W - W1
    W2 = quantize_e2m1_block16(R)
    E2 = R - W2

    # Per-block L_inf ratio check
    W_blk = np.max(np.abs(W.reshape(-1, 16)), axis=1)
    R_blk = np.max(np.abs(R.reshape(-1, 16)), axis=1)
    E2_blk = np.max(np.abs(E2.reshape(-1, 16)), axis=1)
    max_stage1_linf_ratio = float(np.max(R_blk / W_blk))
    max_stage2_over_stage1_linf_ratio = float(np.max(E2_blk / np.maximum(R_blk, 1e-15)))
    max_total_linf_ratio = float(np.max(E2_blk / W_blk))

    rel_l2_stage1 = float(np.linalg.norm(R) / np.linalg.norm(W))
    rel_l2_stage2 = float(np.linalg.norm(E2) / np.linalg.norm(W))
    rms_contraction_factor = rel_l2_stage2 / rel_l2_stage1

    return {
        "evidence_tier": "numerical_verification_100_plus_blocks_ideal_fp32_scales",
        "theoretical_rtn_linf_bound_stage1": 1.0 / 6.0,
        "theoretical_rtn_linf_bound_stage2_total": 1.0 / 36.0,
        "observed_max_stage1_linf_ratio": max_stage1_linf_ratio,
        "observed_max_stage2_over_stage1_linf_ratio": max_stage2_over_stage1_linf_ratio,
        "observed_max_total_linf_ratio": max_total_linf_ratio,
        "observed_rel_l2_stage1": rel_l2_stage1,
        "observed_rel_l2_stage2": rel_l2_stage2,
        "observed_rms_contraction_ratio": rms_contraction_factor,
        "passed": (
            max_stage1_linf_ratio <= 1.0 / 6.0 + 1e-12
            and max_stage2_over_stage1_linf_ratio <= 1.0 / 6.0 + 1e-12
            and max_total_linf_ratio <= 1.0 / 36.0 + 1e-12
        ),
    }


def check_adjoint_invariants_and_projection():
    """
    Verify ALL mathematical properties of Astra's Dual-Path Bilinear Invariant:
      H^T dH = dW^T W  <=>  Omega := H^T dH_hat - dW_hat^T W = 0
    1) Exact iff integrability (unrestricted AND zero-sum G_tilde 1_V = 0)
    2) Exact GL(D)-gauge orthogonality & SPD Sylvester projection
    3) Strict Pythagorean error reduction (unweighted & weighted BLUE metric) + cheap O((N+V)D) trace projection
    4) Honest empirical test: what fraction of error sits in the gauge defect Omega under:
       (a) Isotropic Gaussian noise (expected ~ D / (N + V))
       (b) Coherent dual-layout scale mismatch (G_r = (1+a)G vs G_c = (1+b)G)
       (c) Realistic dual-layout NVFP4 simulation (row-wise Q_r(G) for dH, col-wise Q_c(G) for dW)
       (d) CCE-like asymmetric filtering (filter dH only, exact dW — like cce_kahan_full_c!)
    5) Hutchinson random-vector probe u^T Omega v = (Hu)^T(dH v) - (dW u)^T(Wv)
    """
    rng = np.random.default_rng(2026)
    N, V, D = 256, 512, 32

    H = rng.standard_normal((N, D))
    W = rng.standard_normal((V, D))
    # Ensure 1_V not in col(W)
    Wc = W - W.mean(axis=0, keepdims=True)
    # Create exact softmax cross-entropy gradient G (row zero-sum: G 1_V = 0)
    Z = (H @ W.T) * 0.5
    Z -= Z.max(axis=1, keepdims=True)
    P = np.exp(Z)
    P /= P.sum(axis=1, keepdims=True)
    y = rng.integers(0, V, size=N)
    G = P.copy()
    G[np.arange(N), y] -= 1.0

    dH_true = G @ W
    dW_true = G.T @ H

    # 0. Exact identity on true gradients
    omega_true = H.T @ dH_true - dW_true.T @ W
    exact_identity_err = float(np.linalg.norm(omega_true))

    # 1. Exact iff constructive sufficiency (with zero-sum G_tilde 1_V = 0!)
    # Construct arbitrary perturbation that satisfies Omega = 0 AND 1_V^T dW_tilde = 0
    G_rand = rng.standard_normal((N, V))
    G_rand -= G_rand.mean(axis=1, keepdims=True)
    dH_cons = G_rand @ W
    dW_cons = G_rand.T @ H
    HtH_inv = np.linalg.inv(H.T @ H)
    WctWc_inv = np.linalg.inv(Wc.T @ Wc)
    G_recon = (
        dH_cons @ WctWc_inv @ Wc.T
        + H @ HtH_inv @ dW_cons.T
        - H @ HtH_inv @ (H.T @ dH_cons) @ WctWc_inv @ Wc.T
    )
    recon_dH_err = float(np.linalg.norm(G_recon @ W - dH_cons))
    recon_dW_err = float(np.linalg.norm(G_recon.T @ H - dW_cons))
    recon_zerosum_err = float(np.linalg.norm(G_recon.sum(axis=1)))

    # 2. Helper: Weighted Frobenius Projection onto M_adj ∩ {1_V^T dW = 0}
    # NOTE (Track 1 & Track 2 audit fix):
    #   - Do NOT call this "BLUE" (Gauss-Markov fails under biased CCE filtering & correlated RTN).
    #   - MUST use centered Wc = W - 1 w_bar^T so dW_p = dW_hat + sW * Wc @ Lam.T preserves 1_V^T dW_p = 0!
    HtH = H.T @ H
    WctWc = Wc.T @ Wc

    def weighted_sylvester_project(dH_hat, dW_hat, sH=1.0, sW=1.0, use_centered_Wc=True):
        W_use = Wc if use_centered_Wc else W
        WtW_use = WctWc if use_centered_Wc else (W.T @ W)
        Omega = H.T @ dH_hat - dW_hat.T @ W_use
        Lam = solve_spd_sylvester(sH * HtH, sW * WtW_use, Omega)
        dH_p = dH_hat - sH * (H @ Lam)
        dW_p = dW_hat + sW * (W_use @ Lam.T)
        return dH_p, dW_p, Omega, Lam

    def trace_project(dH_hat, dW_hat, sH=1.0, sW=1.0):
        tr_omega = float(np.sum(H * dH_hat) - np.sum(dW_hat * Wc))
        denom = sH * float(np.sum(H * H)) + sW * float(np.sum(Wc * Wc))
        alpha = tr_omega / denom
        return dH_hat - (sH * alpha) * H, dW_hat + (sW * alpha) * Wc, tr_omega

    def eval_scenario(name, dH_hat, dW_hat, sH=1.0, sW=1.0):
        # Ensure untied dW zero-sum first so W vs Wc preservation is cleanly measured
        dW_hat_c = dW_hat - dW_hat.mean(axis=0, keepdims=True)
        dH_p, dW_p, Omega, Lam = weighted_sylvester_project(dH_hat, dW_hat_c, sH, sW, use_centered_Wc=True)
        dH_t, dW_t, tr_omega = trace_project(dH_hat, dW_hat_c, sH, sW)

        omega_after = float(np.linalg.norm(H.T @ dH_p - dW_p.T @ Wc))
        dw_colsum_after_Wc = float(np.linalg.norm(dW_p.sum(axis=0)))
        # Weighted Pythagorean check
        w_err_before = (np.sum((dH_hat - dH_true) ** 2) / sH) + (np.sum((dW_hat_c - dW_true) ** 2) / sW)
        w_err_after = (np.sum((dH_p - dH_true) ** 2) / sH) + (np.sum((dW_p - dW_true) ** 2) / sW)
        w_gauge_sq = (np.sum((sH * H @ Lam) ** 2) / sH) + (np.sum((sW * Wc @ Lam.T) ** 2) / sW)
        pythag_gap = abs(float(w_err_before - w_err_after - w_gauge_sq))

        # Relative errors before/after
        dH_rel_before = float(np.linalg.norm(dH_hat - dH_true) / np.linalg.norm(dH_true))
        dH_rel_after = float(np.linalg.norm(dH_p - dH_true) / np.linalg.norm(dH_true))
        dW_rel_before = float(np.linalg.norm(dW_hat_c - dW_true) / np.linalg.norm(dW_true))
        dW_rel_after = float(np.linalg.norm(dW_p - dW_true) / np.linalg.norm(dW_true))

        # Relative gauge defect norm: ||Omega||_F / ||H^T dH_true||_F
        rel_omega = float(np.linalg.norm(Omega) / np.linalg.norm(H.T @ dH_true))
        rel_tr_omega = abs(tr_omega) / abs(float(np.sum(H * dH_true)))
        # Trace projection weighted error
        w_err_trace = (np.sum((dH_t - dH_true) ** 2) / sH) + (np.sum((dW_t - dW_true) ** 2) / sW)

        return {
            "scenario": name,
            "weights": {"sH": sH, "sW": sW},
            "rel_omega_norm": rel_omega,
            "rel_trace_omega": rel_tr_omega,
            "omega_after_sylvester": omega_after,
            "dw_colsum_after_Wc_projection": dw_colsum_after_Wc,
            "pythagorean_identity_gap": pythag_gap,
            "weighted_sq_err_reduction_pct": float(100.0 * (w_err_before - w_err_after) / w_err_before),
            "trace_proj_weighted_sq_err_reduction_pct": float(100.0 * (w_err_before - w_err_trace) / w_err_before),
            "dH_rel_l2_before": dH_rel_before,
            "dH_rel_l2_after": dH_rel_after,
            "dW_rel_l2_before": dW_rel_before,
            "dW_rel_l2_after": dW_rel_after,
        }

    scenarios = []
    # (a) Isotropic Gaussian noise on both paths (expect fraction ~ D / (N+V) = 32/768 = 4.17%)
    dH_iso = dH_true + 0.05 * (np.linalg.norm(dH_true) / np.sqrt(N * D)) * rng.standard_normal((N, D))
    dW_iso = dW_true + 0.05 * (np.linalg.norm(dW_true) / np.sqrt(V * D)) * rng.standard_normal((V, D))
    scenarios.append(eval_scenario("isotropic_noise_unweighted", dH_iso, dW_iso, 1.0, 1.0))

    # (b) Structured global scale mismatch (e.g. dH under-scaled by -3%, dW over-scaled by +2%)
    scenarios.append(eval_scenario("coherent_scale_mismatch_unweighted", 0.97 * dH_true, 1.02 * dW_true, 1.0, 1.0))

    # (c) Dual-layout NVFP4 simulation: row-wise quant G for dH (2-stage W), col-wise quant G for dW (1-stage H)
    # Use spike-split: exact target spike, E2M1 on tail along different axes!
    S_mask = np.zeros_like(G, dtype=bool)
    S_mask[np.arange(N), y] = True
    G_spike = np.where(S_mask, G, 0.0)
    G_tail = np.where(S_mask, 0.0, G)
    G_tail_rowq = quantize_e2m1_block16(G_tail)                   # row-wise blocks of 16 along V
    G_tail_colq = quantize_e2m1_block16(G_tail.T).T               # col-wise blocks of 16 along N
    W_1 = quantize_e2m1_block16(W)
    W_2stage = W_1 + quantize_e2m1_block16(W - W_1)
    H_1stage = quantize_e2m1_block16(H)
    dH_nvfp4 = G_spike @ W + G_tail_rowq @ W_2stage
    dW_nvfp4 = G_spike.T @ H + G_tail_colq.T @ H_1stage
    scenarios.append(eval_scenario("dual_layout_nvfp4_unweighted", dH_nvfp4, dW_nvfp4, 1.0, 1.0))
    # Weighted: trust cleaner dH (sH=0.05) to project onto noisier dW (sW=1.0)
    scenarios.append(eval_scenario("dual_layout_nvfp4_weighted_fix_dW", dH_nvfp4, dW_nvfp4, 0.05, 1.0))

    # (d) Asymmetric CCE filtering (cce_kahan_full_c): filter dH (drop |g| < 2^-12), keep exact dW!
    eps = 2.0 ** -12
    G_filt = np.where(np.abs(G) < eps, 0.0, G)
    dH_cce = G_filt @ W
    dW_cce = dW_true.copy()
    # Weighted: trust exact dW (sW=1e-4) to repair filtered dH (sH=1.0)
    scenarios.append(eval_scenario("cce_kahan_full_c_asymmetric_fix_dH", dH_cce, dW_cce, 1.0, 1e-4))

    # 3. Verify Hutchinson random-vector probe identity: (Hu)^T(dH v) - (dW u)^T(Wv) == u^T Omega v
    Omega_test = H.T @ dH_nvfp4 - dW_nvfp4.T @ W
    max_probe_err = 0.0
    ests = []
    for k in range(32):
        u = rng.choice([-1.0, 1.0], size=D)
        v = rng.choice([-1.0, 1.0], size=D)
        lhs = float((H @ u) @ (dH_nvfp4 @ v) - (dW_nvfp4 @ u) @ (W @ v))
        rhs = float(u @ Omega_test @ v)
        max_probe_err = max(max_probe_err, abs(lhs - rhs))
        ests.append(lhs * lhs)
    true_omega_frob_sq = float(np.sum(Omega_test ** 2))
    hutch_32_est = float(np.mean(ests))

    return {
        "evidence_tier": "exact_algebraic_identity_verified_numerically_float64",
        "dims": {"N": N, "V": V, "D": D, "isotropic_expected_gauge_pct": 100.0 * D / (N + V)},
        "exact_identity_err": exact_identity_err,
        "iff_constructive_G_recon_dH_err": recon_dH_err,
        "iff_constructive_G_recon_dW_err": recon_dW_err,
        "iff_constructive_G_zerosum_err": recon_zerosum_err,
        "hutchinson_probe_max_abs_err": max_probe_err,
        "hutchinson_32_samples_vs_true_frob_sq": {
            "true_frob_sq": true_omega_frob_sq,
            "est_32_probes": hutch_32_est,
            "rel_err": abs(hutch_32_est - true_omega_frob_sq) / true_omega_frob_sq,
        },
        "scenarios": scenarios,
        "passed": (
            exact_identity_err < 1e-11
            and recon_dH_err < 1e-10
            and recon_dW_err < 1e-10
            and recon_zerosum_err < 1e-10
            and max_probe_err < 1e-10
            and all(
                s["omega_after_sylvester"] < 1e-10
                and s["dw_colsum_after_Wc_projection"] < 1e-10
                and s["pythagorean_identity_gap"] < 1e-9
                for s in scenarios
            )
        ),
    }


def main():
    results = {
        "fix1_generalized_zerosum": check_fix1_generalized_zerosum_and_counterexample(),
        "fix4_fp16_rne_underflow": check_fix4_fp16_rne_underflow(),
        "fix3_two_stage_contraction": check_fix3_two_stage_contraction(),
        "new_dual_path_adjoint_invariant": check_adjoint_invariants_and_projection(),
    }
    results["ALL_CHECKS_PASSED"] = all(v["passed"] for v in results.values())
    OUT.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(json.dumps(results, indent=2))
    assert results["ALL_CHECKS_PASSED"], "One or more checks failed!"


if __name__ == "__main__":
    main()
