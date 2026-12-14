#!/usr/bin/env python3
"""
NS-Tau-P415-G4-v0.3-Public-Qwen3 Main-Shape P1 Gate Suite (Spec §4):
  Geometry: Qwen/Qwen3-0.6B-Base (N=16384, D=1024, V=151936, chunk=4096, tied embeddings)
  1. Forward Equivalence Gate on 3 frozen real FineWeb-Edu batches (including lowest-margin
     bucket) + 8 enumerated edge/mask counterexamples vs independent FP32 (TF32=False) and
     FP64 LSE/CE oracle; saves frozen 128-row sample for independent R0 recomputation.
  2. Backward Gradient Error Gate (dH & dW_head rel_l2 <= 0.05, cos >= 0.995 on EACH of
     the 3 real batches; separate Full-FP32 logits column; stratified p_y / tail / top1
     error table; non-unit upstream 0.375 & GA=4 tied embedding accumulation test).
  3. FP64 Decoded Dual-Layout Zero-Sum Residual Audit over ALL 4096 rows of a real
     [4096, 151936] chunk on BOTH R (dH) and C (dW) NVFP4 layouts using actual GPU-executed
     scales `rs_r` / `rs_c` (threshold <= 1e-4).
  4. Positive/Negative Dispatch Contract Verification & A/A Save->Reload->Next-Update Test
     for both Arm A (bf16) and Arm B (nvfp4_spike_split).
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from spike_split_lmhead import adapter as ad
from spike_split_lmhead import ops as ss_ops

E2M1_LUT_F64 = np.array(
    [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
    dtype=np.float64,
)


def decode_ue4m3_byte_lut_f64() -> np.ndarray:
    u8 = torch.arange(256, dtype=torch.uint8)
    return u8.view(torch.float8_e4m3fn).to(torch.float64).numpy()


def decode_swizzled_nvfp4_row_sums_f64(q_u8_cpu: np.ndarray, sf_u8_cpu: np.ndarray, transpose_rows: bool = False) -> Tuple[np.ndarray, np.ndarray, float]:
    """Chunked exact FP64 decoder for 128x4 swizzled NVFP4 `(q_u8 [M, K//2], sf_u8)`.
    Computes exact FP64 row sums (and abs sums + zero frac) along K (if transpose_rows=False)
    or along M (if transpose_rows=True, i.e., for QT [V, N_c] returning per-N_c-row sums!)
    using bounded host RAM (~0.5 GB peak)."""
    M, half_K = q_u8_cpu.shape
    K = half_K * 2
    nb = K // 16
    assert M % 128 == 0 and nb % 4 == 0, f"Bad swizzle shape M={M}, K={K}, nb={nb}"
    ue_lut = decode_ue4m3_byte_lut_f64()
    sf_flat = sf_u8_cpu.reshape(-1)
    b = np.arange(nb, dtype=np.int64)[None, :]

    if not transpose_rows:
        row_sum = np.zeros((M,), dtype=np.float64)
        row_abs = np.zeros((M,), dtype=np.float64)
    else:
        row_sum = np.zeros((K,), dtype=np.float64)
        row_abs = np.zeros((K,), dtype=np.float64)

    zero_cnt = 0
    total_cnt = M * K
    tile_m = 512 if not transpose_rows else 4096
    for r0 in range(0, M, tile_m):
        r1 = min(M, r0 + tile_m)
        r = np.arange(r0, r1, dtype=np.int64)[:, None]
        sf_idx = (
            (((r // 128) * (nb // 4) + (b // 4)) * 512)
            + ((r % 32) * 16)
            + (((r % 128) // 32) * 4)
            + (b % 4)
        )
        scales = ue_lut[sf_flat[sf_idx]]  # [tm, nb]
        q_sl = q_u8_cpu[r0:r1]
        lo = q_sl & 0x0F
        hi = (q_sl >> 4) & 0x0F
        vals = np.empty((r1 - r0, K), dtype=np.float64)
        vals[:, 0::2] = E2M1_LUT_F64[lo]
        vals[:, 1::2] = E2M1_LUT_F64[hi]
        vals *= np.repeat(scales, 16, axis=1)
        zero_cnt += int((vals == 0.0).sum())
        if not transpose_rows:
            row_sum[r0:r1] = vals.sum(axis=1)
            row_abs[r0:r1] = np.abs(vals).sum(axis=1)
        else:
            row_sum += vals.sum(axis=0)
            row_abs += np.abs(vals).sum(axis=0)
    return row_sum, row_abs, float(zero_cnt) / float(total_cnt)


def fp32_oracle_from_bf16_logits(
    h_in: torch.Tensor,
    W_bf: torch.Tensor,
    targets: torch.Tensor,
    *,
    chunk_tok: int,
    allow_ignore: bool = False,
) -> Tuple[float, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    prev_tf32 = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    try:
        N, D = h_in.shape
        V = W_bf.shape[0]
        dev = h_in.device
        y_i64 = targets.to(torch.int64).contiguous()
        valid_all = (y_i64 >= 0) & (y_i64 < V)
        if not allow_ignore and not bool(valid_all.all().item()):
            raise ValueError("Invalid targets found with allow_ignore=False")
        denom = int(valid_all.sum().item()) if allow_ignore else int(N)
        inv_n = (1.0 / float(denom)) if denom > 0 else 0.0

        row_loss = torch.zeros((N,), device=dev, dtype=torch.float32)
        p_y_all = torch.zeros((N,), device=dev, dtype=torch.float32)
        tail_mass_all = torch.zeros((N,), device=dev, dtype=torch.float32)
        is_top1_all = torch.zeros((N,), device=dev, dtype=torch.bool)
        dH_ref = torch.zeros((N, D), device=dev, dtype=torch.float32)
        dW_ref = torch.zeros((V, D), device=dev, dtype=torch.float32)
        W_f32 = W_bf.float()

        for s in range(0, N, chunk_tok):
            e = min(N, s + chunk_tok)
            hc_bf = h_in[s:e].detach().to(torch.bfloat16).contiguous()
            yc = y_i64[s:e]
            vc = valid_all[s:e]
            lg = F.linear(hc_bf, W_bf).float()
            m = lg.max(dim=-1, keepdim=True).values
            shifted = lg - m
            exp_s = torch.exp(shifted)
            sum_e = exp_s.sum(dim=-1, keepdim=True)
            lse = m.squeeze(-1) + torch.log(sum_e.squeeze(-1))
            yc_safe = torch.where(vc, yc, torch.zeros_like(yc))
            zy = lg.gather(1, yc_safe.unsqueeze(-1)).squeeze(-1)
            row_loss[s:e] = torch.where(vc, lse - zy, torch.zeros_like(lse))

            p = exp_s / sum_e
            top1_val, top1_idx = p.max(dim=-1)
            py = p.gather(1, yc_safe.unsqueeze(-1)).squeeze(-1)
            eq_t1 = (top1_idx == yc_safe) & vc
            tm = torch.where(eq_t1, (1.0 - py).clamp(min=0.0), (1.0 - py - top1_val).clamp(min=0.0))
            p_y_all[s:e] = torch.where(vc, py, torch.zeros_like(py))
            tail_mass_all[s:e] = torch.where(vc, tm, torch.zeros_like(tm))
            is_top1_all[s:e] = eq_t1

            g = p.clone()
            rows_v = torch.nonzero(vc, as_tuple=False).squeeze(-1)
            if rows_v.numel() > 0:
                g[rows_v, yc[rows_v]] -= 1.0
            g.masked_fill_(~vc.unsqueeze(-1), 0.0)
            g.mul_(inv_n)

            dH_ref[s:e] = torch.matmul(g, W_f32)
            dW_ref.add_(torch.matmul(g.T, hc_bf.float()))

        scalar_loss = float(row_loss.sum().item() * inv_n) if denom > 0 else 0.0
        return scalar_loss, row_loss, dH_ref, dW_ref, p_y_all, tail_mass_all, is_top1_all
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev_tf32


def full_fp32_logits_reference(
    h_in: torch.Tensor, W: torch.Tensor, targets: torch.Tensor, *, chunk_tok: int
) -> Tuple[float, torch.Tensor, torch.Tensor]:
    prev_tf32 = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    try:
        N, D = h_in.shape
        V = W.shape[0]
        dev = h_in.device
        y_i64 = targets.to(torch.int64).contiguous()
        inv_n = 1.0 / float(N)
        loss_acc = 0.0
        dH_f32 = torch.zeros((N, D), device=dev, dtype=torch.float32)
        dW_f32 = torch.zeros((V, D), device=dev, dtype=torch.float32)
        W_f = W.detach().float()
        for s in range(0, N, chunk_tok):
            e = min(N, s + chunk_tok)
            hc = h_in[s:e].detach().float()
            yc = y_i64[s:e]
            lg = F.linear(hc, W_f)
            loss_acc += float(F.cross_entropy(lg, yc, reduction="sum").item())
            p = torch.softmax(lg, dim=-1)
            p[torch.arange(e - s, device=dev), yc] -= 1.0
            p.mul_(inv_n)
            dH_f32[s:e] = torch.matmul(p, W_f)
            dW_f32.add_(torch.matmul(p.T, hc))
        return loss_acc * inv_n, dH_f32, dW_f32
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev_tf32


def tensor_err_metrics(cand: torch.Tensor, ref: torch.Tensor, median_ref_l2: float = 0.0) -> dict[str, Any]:
    c = cand.detach().float()
    r = ref.detach().float()
    diff = c - r
    ref_l2 = float(r.norm().item())
    diff_l2 = float(diff.norm().item())
    cand_l2 = float(c.norm().item())
    abs_max = float(diff.abs().max().item()) if diff.numel() > 0 else 0.0
    near_zero_thr = max(1e-12, 1e-6 * float(median_ref_l2))
    if ref_l2 < near_zero_thr:
        return {
            "ref_l2": ref_l2,
            "cand_l2": cand_l2,
            "abs_l2": diff_l2,
            "abs_max": abs_max,
            "rel_l2": None,
            "cos_sim": None,
            "relative_na_reason": f"near_zero_ref(ref_l2={ref_l2:.3e} < {near_zero_thr:.3e})",
            "near_zero_pass": bool(diff_l2 <= max(1e-12, 1e-3 * float(median_ref_l2))),
        }
    return {
        "ref_l2": ref_l2,
        "cand_l2": cand_l2,
        "abs_l2": diff_l2,
        "abs_max": abs_max,
        "rel_l2": diff_l2 / ref_l2,
        "cos_sim": float((c * r).sum().item()) / max(1e-30, cand_l2 * ref_l2),
        "relative_na_reason": None,
    }


def stratified_dh_metrics(
    cand_dh: torch.Tensor, ref_dh: torch.Tensor, p_y: torch.Tensor, tail_mass: torch.Tensor, is_top1: torch.Tensor
) -> dict[str, Any]:
    out = {}
    masks = {
        "py_lt_0.1": (p_y < 0.1),
        "py_0.1_0.5": (p_y >= 0.1) & (p_y < 0.5),
        "py_0.5_0.9": (p_y >= 0.5) & (p_y < 0.9),
        "py_ge_0.9": (p_y >= 0.9),
        "tail_lt_1e-2": (tail_mass < 1e-2),
        "tail_1e-2_0.2": (tail_mass >= 1e-2) & (tail_mass < 0.2),
        "tail_ge_0.2": (tail_mass >= 0.2),
        "target_eq_top1": is_top1,
        "target_ne_top1": ~is_top1,
    }
    for name, m in masks.items():
        cnt = int(m.sum().item())
        if cnt == 0:
            out[name] = {"count": 0, "rel_l2": None, "cos_sim": None}
        else:
            res = tensor_err_metrics(cand_dh[m], ref_dh[m])
            res["count"] = cnt
            out[name] = res
    return out


def run_arm_head_once(
    adapter: ad.PairedQwen3HeadAdapter,
    h_base: torch.Tensor,
    W_base: torch.Tensor,
    targets: torch.Tensor,
    *,
    chunk_tok: int,
    attempt_id: str,
    upstream_scale: float = 1.0,
    fixed_sr_override: Optional[int] = 1337,
    allow_ignore: bool = False,
) -> Tuple[float, torch.Tensor, torch.Tensor, dict]:
    h = h_base.detach().clone().requires_grad_(True)
    W = W_base.detach().clone().requires_grad_(True)
    adapter.allow_ignore_targets = bool(allow_ignore)
    adapter.proxy.in_cache_refresh = True
    try:
        adapter.head_cache.refresh(W)
    finally:
        adapter.proxy.in_cache_refresh = False
    adapter.begin_update(attempt_id, 1)
    adapter.set_micro_context(0, fixed_sr_override=fixed_sr_override)
    loss = adapter.actual_head_dispatch(h, W, targets, chunk_tok=chunk_tok)
    (loss * float(upstream_scale)).backward()
    torch.cuda.synchronize()
    receipts = adapter.verify_and_finalize_update_receipts(expected_micros=1)
    return float(loss.detach().item()), h.grad.detach().clone(), W.grad.detach().clone(), receipts[0]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--train-bin", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--seed-pair", type=int, default=20261214)
    ap.add_argument("--micro-batch", type=int, default=8)
    ap.add_argument("--seq-len", type=int, default=2048)
    ap.add_argument("--ga", type=int, default=8)
    ap.add_argument("--chunk-tok", type=int, default=4096)
    ap.add_argument("--total-updates", type=int, default=488)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    gate_jsonl = out_dir / "operator_gate.jsonl"
    aa_json = out_dir / "aa_verify.json"
    oracle_npz = out_dir / "p1_oracle_sample_128.npz"

    dev = torch.device("cuda:0")
    ext = ss_ops.get_spike_split_ext()
    model_c0, _, adapter_a, meta_c0 = ad.build_qwen3_and_adamw(
        args.model_dir, dev=dev, declared_arm="bf16", expected_dw_plan=None,
        chunk_tok=args.chunk_tok, seed_pair=args.seed_pair,
    )
    D = meta_c0["hidden_size"]
    V = meta_c0["vocab_size"]
    N_main = args.micro_batch * args.seq_len
    dw_native = bool(ext.nvfp4_plan_uses_native_fp32(V, D, args.chunk_tok))
    dh_native = bool(ext.nvfp4_plan_uses_native_fp32(args.chunk_tok, D, V))
    expected_dw_plan = "native_fp32" if dw_native else "bf16_scratch_accum_f32"
    expected_dh_plan = "native_fp32" if dh_native else "bf16_scratch_accum_f32"
    print(
        f"[P1_QWEN3_START] GPU={torch.cuda.get_device_name(0)} N={N_main} D={D} V={V} "
        f"chunk={args.chunk_tok} dw_plan={expected_dw_plan} dh_plan={expected_dh_plan} residual_w_stage2=True",
        flush=True,
    )

    adapter_b = ad.PairedQwen3HeadAdapter(
        model_c0, declared_arm="nvfp4_spike_split",
        expected_dw_plan=expected_dw_plan, expected_dh_plan=expected_dh_plan,
        residual_w_stage2=True, chunk_tok=args.chunk_tok, seed_pair=args.seed_pair,
    )
    W_c0 = model_c0.lm_head.weight.detach().clone()
    W_bf = W_c0.to(torch.bfloat16).contiguous()

    plan = ad.DeterministicBatchPlan(
        args.train_bin, micro_batch=args.micro_batch, seq_len=args.seq_len,
        ga=args.ga, total_updates=args.total_updates, seed_pair=args.seed_pair, vocab_size=V,
    )

    model_c0.eval()
    cand_windows = []
    with torch.no_grad():
        for wi in range(16):
            u_i, m_i = divmod(wi, args.ga)
            x_np, y_np, _, g_ord, off, dig = plan.get_microbatch(u_i, m_i)
            x_t = torch.from_numpy(x_np).to(dev)
            y_t = torch.from_numpy(y_np).to(dev).reshape(-1)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                h_flat = model_c0.model(input_ids=x_t, use_cache=False).last_hidden_state.reshape(-1, D)
            lg0 = F.linear(h_flat[:4096].to(torch.bfloat16), W_bf).float()
            ce0 = float(F.cross_entropy(lg0, y_t[:4096]).item())
            top2 = lg0.topk(2, dim=-1).values
            med_margin = float((top2[:, 0] - top2[:, 1]).median().item())
            cand_windows.append((wi, ce0, med_margin, g_ord, off, dig))
            del h_flat, lg0
    hardest = min(cand_windows[2:], key=lambda z: z[2])
    selected = [
        ("real_main_b0_normal", cand_windows[0]),
        ("real_main_b1_normal", cand_windows[1]),
        ("real_main_b2_low_margin", hardest),
    ]
    print(f"[P1_SELECTED] {[(n, w[0], round(w[1],4), round(w[2],4)) for n, w in selected]}", flush=True)

    records: List[dict] = []
    all_gates_pass = True

    def emit(rec: dict) -> None:
        nonlocal all_gates_pass
        records.append(rec)
        if not rec.get("gate_pass", True):
            all_gates_pass = False
        print(f"  [GATE] {rec['phase']}/{rec['case_id']}: pass={rec['gate_pass']}", flush=True)

    # =========================================================================
    # GATE 1 & 2: 3 Frozen Real Qwen3-0.6B-Base Main-Shape Batches
    # =========================================================================
    first_batch_tensors = None
    for bname, (wi, _, med_m, g_ord, off, dig) in selected:
        u_i, m_i = divmod(wi, args.ga)
        x_np, y_np, _, _, _, _ = plan.get_microbatch(u_i, m_i)
        x_t = torch.from_numpy(x_np).to(dev)
        y_t = torch.from_numpy(y_np).to(dev).reshape(-1)
        with torch.no_grad():
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                h_in = model_c0.model(input_ids=x_t, use_cache=False).last_hidden_state.reshape(-1, D).detach().contiguous()
        h_sha = ad.sha256_bytes(h_in.cpu().reshape(-1).view(torch.uint8).numpy().tobytes()[:1_048_576])

        ref_loss, ref_row_l, ref_dh, ref_dw, p_y, tail_m, is_t1 = fp32_oracle_from_bf16_logits(
            h_in, W_bf, y_t, chunk_tok=args.chunk_tok, allow_ignore=False
        )
        f32_loss, f32_dh, f32_dw = full_fp32_logits_reference(h_in, W_c0, y_t, chunk_tok=args.chunk_tok)

        fp64_check = None
        if bname == "real_main_b0_normal":
            first_batch_tensors = (h_in.clone(), y_t.clone())
            sl_h = h_in[:128].to(torch.bfloat16).contiguous()
            sl_y = y_t[:128].to(torch.int64).contiguous()
            lg_sl_bf = F.linear(sl_h, W_bf)
            lg64 = lg_sl_bf.double()
            m64 = lg64.max(dim=-1, keepdim=True).values
            lse64 = m64.squeeze(-1) + torch.log(torch.exp(lg64 - m64).sum(dim=-1))
            zy64 = lg64.gather(1, sl_y.unsqueeze(-1)).squeeze(-1)
            row_ce64 = lse64 - zy64
            ce64_mean = float(row_ce64.mean().item())
            p64 = torch.softmax(lg64, dim=-1)
            g64 = p64.clone()
            g64[torch.arange(128, device=dev), sl_y] -= 1.0
            g64 /= 128.0
            dh64 = torch.matmul(g64, W_bf.double())
            la_128, dha_128, _, _ = run_arm_head_once(adapter_a, sl_h.float(), W_c0, sl_y, chunk_tok=128, attempt_id="p1_sl128_a", fixed_sr_override=2026)
            lb_128, dhb_128, _, _ = run_arm_head_once(adapter_b, sl_h.float(), W_c0, sl_y, chunk_tok=128, attempt_id="p1_sl128_b", fixed_sr_override=2026)
            fp64_check = {
                "slice_N": 128,
                "fp64_ce_mean": ce64_mean,
                "arm_a_ce_mean": la_128,
                "arm_b_ce_mean": lb_128,
                "arm_a_ce_abs_err_vs_fp64": abs(la_128 - ce64_mean),
                "arm_b_ce_abs_err_vs_fp64": abs(lb_128 - ce64_mean),
                "arm_a_dh_vs_fp64": tensor_err_metrics(dha_128, dh64.float()),
                "arm_b_dh_vs_fp64": tensor_err_metrics(dhb_128, dh64.float()),
                "oracle_vs_fp64_row_max_abs": float((ref_row_l[:128].double() - row_ce64).abs().max().item()),
            }
            # Save compact 32-row slice of logits [32, 151936] bf16 (~9.7MB) + full 128-row dh/ce for Neon R0 independent recomputation!
            np.savez_compressed(
                oracle_npz,
                logits_bf16_u16_32=lg_sl_bf[:32].cpu().view(torch.uint16).numpy(),
                targets_i64_32=sl_y[:32].cpu().numpy(),
                row_ce_fp64_32=row_ce64[:32].cpu().numpy(),
                dh_a_f32_128=dha_128.float().cpu().numpy(),
                dh_b_f32_128=dhb_128.float().cpu().numpy(),
                dh_fp64_128=dh64.cpu().numpy(),
                arm_a_ce_128=np.array([la_128], dtype=np.float64),
                arm_b_ce_128=np.array([lb_128], dtype=np.float64),
                fp64_ce_128=np.array([ce64_mean], dtype=np.float64),
            )

        loss_a, dh_a, dw_a, rec_a = run_arm_head_once(
            adapter_a, h_in, W_c0, y_t, chunk_tok=args.chunk_tok, attempt_id=f"p1_{bname}_a", fixed_sr_override=None
        )
        loss_b, dh_b, dw_b, rec_b = run_arm_head_once(
            adapter_b, h_in, W_c0, y_t, chunk_tok=args.chunk_tok, attempt_id=f"p1_{bname}_b", fixed_sr_override=1001 + wi
        )

        ce_tol = 2e-4 * max(1.0, abs(ref_loss))
        a_ce_err = abs(loss_a - ref_loss)
        b_ce_err = abs(loss_b - ref_loss)

        a_dh_m = tensor_err_metrics(dh_a, ref_dh)
        a_dw_m = tensor_err_metrics(dw_a, ref_dw)
        b_dh_m = tensor_err_metrics(dh_b, ref_dh)
        b_dw_m = tensor_err_metrics(dw_b, ref_dw)
        # Cross-token coherent dH bias: ||mean_t(dH - dH_ref)||_2 / ||mean_t(dH_ref)||_2
        ref_mean_norm = max(1e-12, float(ref_dh.float().mean(dim=0).norm().item()))
        a_coh_bias = float((dh_a.float() - ref_dh.float()).mean(dim=0).norm().item()) / ref_mean_norm
        b_coh_bias = float((dh_b.float() - ref_dh.float()).mean(dim=0).norm().item()) / ref_mean_norm

        fwd_pass = (a_ce_err <= ce_tol) and (b_ce_err <= ce_tol) and math.isfinite(loss_a) and math.isfinite(loss_b)
        bwd_pass = (
            (b_dh_m["rel_l2"] is not None and b_dh_m["rel_l2"] <= 0.05 and b_dh_m["cos_sim"] >= 0.995)
            and (b_dw_m["rel_l2"] is not None and b_dw_m["rel_l2"] <= 0.05 and b_dw_m["cos_sim"] >= 0.995)
            and (b_coh_bias <= 0.08 and b_coh_bias <= a_coh_bias)
            and (a_dh_m["rel_l2"] is not None and a_dh_m["rel_l2"] <= 0.05 and a_dh_m["cos_sim"] >= 0.995)
            and (a_dw_m["rel_l2"] is not None and a_dw_m["rel_l2"] <= 0.05 and a_dw_m["cos_sim"] >= 0.995)
            and bool(torch.isfinite(dh_a).all().item())
            and bool(torch.isfinite(dw_a).all().item())
            and bool(torch.isfinite(dh_b).all().item())
            and bool(torch.isfinite(dw_b).all().item())
        )
        disp_pass = (
            rec_b["actual_nvfp4_hits"] == 3 * (N_main // args.chunk_tok)
            and rec_b["fallback_code"] is None
            and rec_b["dw_plan"] == expected_dw_plan
            and rec_b["dh_plan"] == expected_dh_plan
            and rec_a["actual_nvfp4_hits"] == 0
        )

        emit(
            {
                "phase": "P1_MAIN_SHAPE_REAL",
                "case_id": bname,
                "window_idx": wi,
                "global_order": g_ord,
                "shard_offset": off,
                "sample_digest": dig,
                "h_prefix_sha256": h_sha,
                "median_top1_top2_margin": med_m,
                "shape": {"N": N_main, "D": D, "V": V, "chunk": args.chunk_tok},
                "oracle_bf16_logits_fp32": {
                    "scalar_ce": ref_loss,
                    "ce_tol": ce_tol,
                    "arm_a_ce": loss_a,
                    "arm_b_ce": loss_b,
                    "arm_a_ce_abs_err": a_ce_err,
                    "arm_b_ce_abs_err": b_ce_err,
                    "arm_ab_ce_abs_diff": abs(loss_a - loss_b),
                    "arm_a_dH": a_dh_m,
                    "arm_a_dW": a_dw_m,
                    "arm_b_dH": b_dh_m,
                    "arm_b_dW": b_dw_m,
                    "arm_a_coherent_dh_bias_ratio": a_coh_bias,
                    "arm_b_coherent_dh_bias_ratio": b_coh_bias,
                    "coherent_dh_bias_threshold": "le_0.08_and_le_arm_a",
                    "arm_b_dH_stratified": stratified_dh_metrics(dh_b, ref_dh, p_y, tail_m, is_t1),
                },
                "separate_full_fp32_logits_ref": {
                    "scalar_ce": f32_loss,
                    "arm_a_dH": tensor_err_metrics(dh_a, f32_dh),
                    "arm_a_dW": tensor_err_metrics(dw_a, f32_dw),
                    "arm_b_dH": tensor_err_metrics(dh_b, f32_dh),
                    "arm_b_dW": tensor_err_metrics(dw_b, f32_dw),
                },
                "fp64_slice_128_check": fp64_check,
                "dispatch_summary": {
                    "arm_a_hits": rec_a["actual_bf16_hits"],
                    "arm_a_nvfp4_hits": rec_a["actual_nvfp4_hits"],
                    "arm_b_nvfp4_hits": rec_b["actual_nvfp4_hits"],
                    "arm_b_dw_plan": rec_b["dw_plan"],
                    "arm_b_dh_plan": rec_b["dh_plan"],
                    "arm_b_fallback": rec_b["fallback_code"],
                },
                "fwd_pass": fwd_pass,
                "bwd_pass": bwd_pass,
                "disp_pass": disp_pass,
                "gate_pass": bool(fwd_pass and bwd_pass and disp_pass),
            }
        )
        del h_in, ref_dh, ref_dw, f32_dh, f32_dw, dh_a, dw_a, dh_b, dw_b
        torch.cuda.empty_cache()

    # =========================================================================
    # GATE 1B: Enumerated Edge & Mask Counterexamples (D=1024, V=151936)
    # =========================================================================
    h0_full, y0_full = first_batch_tensors
    _, _, ref_dh_cal, ref_dw_cal, _, _, _ = fp32_oracle_from_bf16_logits(h0_full[:128], W_bf, y0_full[:128], chunk_tok=128)
    m_dh_cal = float(ref_dh_cal.norm().item())
    m_dw_cal = float(ref_dw_cal.norm().item())

    lg_base128 = F.linear(h0_full[:128].to(torch.bfloat16), W_bf).float()
    top2_idx = lg_base128.topk(2, dim=-1).indices

    W_tie = torch.zeros_like(W_c0)
    W_tie[0] = W_c0[0]
    W_tie[1] = W_c0[0]
    W_tie[2:64] = W_c0[2:64] * 0.5

    edge_specs = [
        ("edge_target_eq_top1", h0_full[:128], W_c0, top2_idx[:, 0].contiguous(), 128, False),
        ("edge_target_ne_top1", h0_full[:128], W_c0, top2_idx[:, 1].contiguous(), 128, False),
        ("edge_tie_top1_top2", h0_full[:128], W_tie, torch.full((128,), 5, device=dev, dtype=torch.int64), 128, False),
        ("edge_ultra_high_conf", (h0_full[:128] * 12.0).contiguous(), W_c0, top2_idx[:, 0].contiguous(), 128, False),
        ("edge_zero_tail", (h0_full[:128] * 40.0).contiguous(), W_c0, top2_idx[:, 0].contiguous(), 128, False),
        ("edge_last_chunk_boundary", h0_full[:512].contiguous(), W_c0, y0_full[:512].contiguous(), 256, False),
    ]
    for cname, eh, eW, ey, eck, e_ign in edge_specs:
        eW_bf = eW.detach().to(torch.bfloat16).contiguous()
        rl, _, rdh, rdw, _, _, _ = fp32_oracle_from_bf16_logits(eh, eW_bf, ey, chunk_tok=eck, allow_ignore=e_ign)
        la, dha, dwa, ra = run_arm_head_once(adapter_a, eh, eW, ey, chunk_tok=eck, attempt_id=f"p1_{cname}_a", fixed_sr_override=None, allow_ignore=e_ign)
        lb, dhb, dwb, rb = run_arm_head_once(adapter_b, eh, eW, ey, chunk_tok=eck, attempt_id=f"p1_{cname}_b", fixed_sr_override=9001, allow_ignore=e_ign)
        ce_tol = 2e-4 * max(1.0, abs(rl))
        finite_ok = all(
            [
                math.isfinite(la),
                math.isfinite(lb),
                bool(torch.isfinite(dha).all().item()),
                bool(torch.isfinite(dwa).all().item()),
                bool(torch.isfinite(dhb).all().item()),
                bool(torch.isfinite(dwb).all().item()),
            ]
        )
        ce_ok = (abs(la - rl) <= ce_tol) and (abs(lb - rl) <= ce_tol)
        emit(
            {
                "phase": "P1_EDGE_COUNTEREXAMPLE",
                "case_id": cname,
                "shape": {"N": int(eh.shape[0]), "D": D, "V": V, "chunk": eck},
                "ref_ce": rl,
                "arm_a_ce": la,
                "arm_b_ce": lb,
                "ce_tol": ce_tol,
                "arm_a_ce_err": abs(la - rl),
                "arm_b_ce_err": abs(lb - rl),
                "arm_b_dH": tensor_err_metrics(dhb, rdh, median_ref_l2=m_dh_cal),
                "arm_b_dW": tensor_err_metrics(dwb, rdw, median_ref_l2=m_dw_cal),
                "finite_ok": finite_ok,
                "ce_ok": ce_ok,
                "arm_b_nvfp4_hits": rb["actual_nvfp4_hits"],
                "gate_pass": bool(finite_ok and ce_ok and rb["fallback_code"] is None),
            }
        )

    for cname, y_mask_case in [
        ("edge_partial_masked", torch.where(torch.arange(128, device=dev) % 2 == 0, y0_full[:128], torch.full((128,), -100, device=dev))),
        ("edge_all_masked", torch.full((128,), -100, device=dev, dtype=torch.int64)),
    ]:
        rl, _, rdh, rdw, _, _, _ = fp32_oracle_from_bf16_logits(h0_full[:128], W_bf, y_mask_case, chunk_tok=128, allow_ignore=True)
        la, dha, dwa, _ = run_arm_head_once(adapter_a, h0_full[:128], W_c0, y_mask_case, chunk_tok=128, attempt_id=f"p1_{cname}_a", fixed_sr_override=None, allow_ignore=True)
        lb, dhb, dwb, _ = run_arm_head_once(adapter_b, h0_full[:128], W_c0, y_mask_case, chunk_tok=128, attempt_id=f"p1_{cname}_b", fixed_sr_override=9002, allow_ignore=True)
        inv_mask = (y_mask_case < 0) | (y_mask_case >= V)
        a_inv = float(dha[inv_mask].abs().max().item()) if inv_mask.any() else 0.0
        b_inv = float(dhb[inv_mask].abs().max().item()) if inv_mask.any() else 0.0
        ce_tol = 2e-4 * max(1.0, abs(rl))
        ok_m = (
            abs(la - rl) <= ce_tol
            and abs(lb - rl) <= ce_tol
            and a_inv == 0.0
            and b_inv == 0.0
            and (cname != "edge_all_masked" or (la == 0.0 and lb == 0.0 and float(dwb.abs().max().item()) == 0.0))
        )
        emit(
            {
                "phase": "P1_MASK_CONTRACT",
                "case_id": cname,
                "ref_ce": rl,
                "arm_a_ce": la,
                "arm_b_ce": lb,
                "arm_a_invalid_dh_max": a_inv,
                "arm_b_invalid_dh_max": b_inv,
                "arm_b_dw_max": float(dwb.abs().max().item()),
                "gate_pass": bool(ok_m),
            }
        )

    # =========================================================================
    # GATE 2B: Non-Unit Upstream Gradient & GA=4 Tied Embedding Accumulation
    # =========================================================================
    _, dha_1, dwa_1, _ = run_arm_head_once(adapter_a, h0_full[:4096], W_c0, y0_full[:4096], chunk_tok=4096, attempt_id="p1_up_a1", upstream_scale=1.0, fixed_sr_override=None)
    _, dha_s, dwa_s, _ = run_arm_head_once(adapter_a, h0_full[:4096], W_c0, y0_full[:4096], chunk_tok=4096, attempt_id="p1_up_as", upstream_scale=0.375, fixed_sr_override=None)
    _, dhb_1, dwb_1, _ = run_arm_head_once(adapter_b, h0_full[:4096], W_c0, y0_full[:4096], chunk_tok=4096, attempt_id="p1_up_b1", upstream_scale=1.0, fixed_sr_override=7777)
    _, dhb_s, dwb_s, _ = run_arm_head_once(adapter_b, h0_full[:4096], W_c0, y0_full[:4096], chunk_tok=4096, attempt_id="p1_up_bs", upstream_scale=0.375, fixed_sr_override=7777)
    up_a_err = max(float((dha_s.float() - 0.375 * dha_1.float()).abs().max().item()), float((dwa_s.float() - 0.375 * dwa_1.float()).abs().max().item()))
    up_b_err = max(float((dhb_s.float() - 0.375 * dhb_1.float()).abs().max().item()), float((dwb_s.float() - 0.375 * dwb_1.float()).abs().max().item()))
    emit(
        {
            "phase": "P1_UPSTREAM_SCALE",
            "case_id": "non_unit_upstream_0.375",
            "arm_a_max_abs_err": up_a_err,
            "arm_b_max_abs_err": up_b_err,
            "gate_pass": bool(up_a_err < 1e-4 and up_b_err < 1e-4),
        }
    )

    W_tied = W_c0.detach().clone().requires_grad_(True)
    adapter_b.proxy.in_cache_refresh = True
    try:
        adapter_b.head_cache.refresh(W_tied)
    finally:
        adapter_b.proxy.in_cache_refresh = False
    adapter_b.begin_update("p1_ga4_tied", 1)
    dw_expected = torch.zeros_like(W_tied, dtype=torch.float32)
    for mi in range(4):
        sl_s, sl_e = mi * 4096, (mi + 1) * 4096
        ids_m = y0_full[sl_s:sl_e]
        emb_out = F.embedding(ids_m, W_tied)
        h_m = h0_full[sl_s:sl_e].detach() + 0.01 * emb_out
        adapter_b.set_micro_context(mi, fixed_sr_override=5000 + mi)
        loss_m = adapter_b.actual_head_dispatch(h_m, W_tied, y0_full[sl_s:sl_e], chunk_tok=4096)
        (loss_m / 4.0).backward()

        W_tmp = W_c0.detach().clone().requires_grad_(True)
        e_tmp = F.embedding(ids_m, W_tmp)
        h_tmp = h0_full[sl_s:sl_e].detach() + 0.01 * e_tmp
        # Run reference with proxy temporarily disabled so unexpected_calls stays 0!
        saved_ext = ss_ops._EXT
        ss_ops._EXT = adapter_b.proxy._real
        try:
            tmp_cache = ss_ops.LMHeadWeightCache(mode="nvfp4_spike_split", residual_w_stage2=True)
            tmp_cache.refresh(W_tmp)
            loss_tmp = ss_ops.compute_universal_lm_head_ce(
                h_tmp, W_tmp, y0_full[sl_s:sl_e], mode="nvfp4_spike_split", cache=tmp_cache,
                chunk_tok=4096, zero_sum_renorm=True, use_sr=True, apply_h16=False,
                direct_grad_accum=False, independent_dw_zerosum=True, fixed_sr_seed=5000 + mi,
                residual_w_stage2=True,
            )
            (loss_tmp / 4.0).backward()
        finally:
            ss_ops._EXT = saved_ext
        dw_expected.add_(W_tmp.grad.float())
    torch.cuda.synchronize()
    ga4_receipts = adapter_b.verify_and_finalize_update_receipts(expected_micros=4)
    ga4_diff = float((W_tied.grad.float() - dw_expected).abs().max().item())
    ga4_rel = float((W_tied.grad.float() - dw_expected).norm().item() / max(1e-12, dw_expected.norm().item()))
    emit(
        {
            "phase": "P1_GA4_TIED_ACCUM",
            "case_id": "ga4_shared_embedding_no_projection",
            "micros_verified": len(ga4_receipts),
            "dw_max_abs_diff": ga4_diff,
            "dw_rel_l2_diff": ga4_rel,
            "gate_pass": bool(len(ga4_receipts) == 4 and ga4_rel < 1e-5),
        }
    )

    # =========================================================================
    # GATE 2C: GPU 2-Stage Residual Weight Kernel Exactness & Error Reduction
    # =========================================================================
    real_ext = adapter_b.proxy._real
    gw0_t = (W_bf.abs().max().float() / 2048.0).clamp(min=1e-24).view(1).contiguous()
    wt0_u8, wt0_sf = real_ext.quant_t_nvfp4(W_bf, gw0_t, False)
    w_res_bf, gw1_t = real_ext.nvfp4_t_residual_bf16(W_bf, wt0_u8, wt0_sf, gw0_t)
    wt1_u8, wt1_sf = real_ext.quant_t_nvfp4(w_res_bf, gw1_t, False)
    w_res2_bf, _ = real_ext.nvfp4_t_residual_bf16(w_res_bf, wt1_u8, wt1_sf, gw1_t)
    torch.cuda.synchronize()
    w_norm = float(W_bf.float().norm().item())
    w_stage0_rel = float(w_res_bf.float().norm().item()) / max(1e-12, w_norm)
    w_stage2_rel = float(w_res2_bf.float().norm().item()) / max(1e-12, w_norm)
    gw1_ref = float(max(w_res_bf.abs().max().float().item() / 2048.0, 1e-24))
    gw1_gpu = float(gw1_t.item())
    gw1_rel_err = abs(gw1_gpu - gw1_ref) / max(1e-30, gw1_ref)
    # Exact FP64 spot-decode of first 512 vocab rows x 1024 D to verify bit-exact GPU dequantization
    ue_lut = decode_ue4m3_byte_lut_f64()
    wt0_u8_c = wt0_u8.cpu().numpy()
    wt0_sf_c = wt0_sf.cpu().numpy().reshape(-1)
    nb_v = V // 16
    r_k = np.arange(D, dtype=np.int64)[:, None]
    b_v = np.arange(32, dtype=np.int64)[None, :]  # first 32*16 = 512 vocab rows
    sf_idx_w = (((r_k // 128) * (nb_v // 4) + (b_v // 4)) * 512) + ((r_k % 32) * 16) + (((r_k % 128) // 32) * 4) + (b_v % 4)
    sc_512 = ue_lut[wt0_sf_c[sf_idx_w]] * float(gw0_t.item())
    q512 = wt0_u8_c[:, :256]
    w0_dec = np.empty((D, 512), dtype=np.float64)
    w0_dec[:, 0::2] = E2M1_LUT_F64[q512 & 0x0F]
    w0_dec[:, 1::2] = E2M1_LUT_F64[(q512 >> 4) & 0x0F]
    w0_dec *= np.repeat(sc_512, 16, axis=1)
    w_ref_res512 = (W_bf[:512].float().cpu().numpy().astype(np.float64) - w0_dec.T)
    w_ref_res512_bf = torch.from_numpy(w_ref_res512.astype(np.float32)).to(torch.bfloat16).float().numpy()
    w_gpu_res512_bf = w_res_bf[:512].float().cpu().numpy()
    res_kernel_max_abs = float(np.max(np.abs(w_gpu_res512_bf - w_ref_res512_bf)))
    emit(
        {
            "phase": "P1_RESIDUAL_W_STAGE2",
            "case_id": "gpu_nvfp4_t_residual_bf16_qwen3_151936x1024",
            "w_stage0_rel_l2": w_stage0_rel,
            "w_stage2_rel_l2": w_stage2_rel,
            "error_reduction_factor": w_stage0_rel / max(1e-12, w_stage2_rel),
            "gw1_gpu": gw1_gpu,
            "gw1_ref": gw1_ref,
            "gw1_rel_err": gw1_rel_err,
            "fp64_decode_512rows_max_abs_err": res_kernel_max_abs,
            "threshold_w_stage2_rel_l2": 0.015,
            "gate_pass": bool(w_stage2_rel <= 0.015 and gw1_rel_err <= 1e-5 and res_kernel_max_abs <= 1e-5),
        }
    )
    del wt0_u8, wt0_sf, w_res_bf, wt1_u8, wt1_sf, w_res2_bf

    # =========================================================================
    # GATE 3: FP64 Decoded Dual-Layout Zero-Sum Residual (ALL 4096 rows x 151936)
    # =========================================================================
    hc_zs = h0_full[:4096].to(torch.bfloat16).contiguous()
    yc_zs = y0_full[:4096].to(torch.int32).contiguous()
    lg_zs = F.linear(hc_zs, W_bf)
    (_, _, py_val, t1_idx, t1_val, row_s, q_sum_r, q_sum_c, q_u8, q_sf, qt_u8, qt_sf) = real_ext.ce_spike_split_dual_nvfp4(
        lg_zs, yc_zs, True, True, True, False, 1234567, None
    )
    _, _, _, rs_r_gpu, rs_c_gpu = real_ext.head_dh_and_hscale_nvfp4(
        None, hc_zs, W_bf, yc_zs, py_val, t1_idx, t1_val, row_s, q_sum_r, q_sum_c, 1.0 / 4096.0, True, None, True
    )
    torch.cuda.synchronize()

    sum_qr_f64, abs_qr_f64, r_zero_frac = decode_swizzled_nvfp4_row_sums_f64(q_u8.cpu().numpy(), q_sf.cpu().numpy(), transpose_rows=False)
    sum_qc_f64, abs_qc_f64, c_zero_frac = decode_swizzled_nvfp4_row_sums_f64(qt_u8.cpu().numpy(), qt_sf.cpu().numpy(), transpose_rows=True)

    py_np = py_val.float().cpu().numpy().astype(np.float64)
    t1i_np = t1_idx.cpu().numpy()
    t1v_np = t1_val.float().cpu().numpy().astype(np.float64)
    rs_np = row_s.float().cpu().numpy().astype(np.float64)
    qsr_i64 = q_sum_r.cpu().numpy().astype(np.uint64)
    qsc_i64 = q_sum_c.cpu().numpy().astype(np.uint64)
    qsr_np = qsr_i64.astype(np.float64) / 1024.0
    qsc_np = qsc_i64.astype(np.float64) / 1024.0

    cy_np = py_np - 1.0
    c1_np = np.where((t1i_np >= 0) & (t1i_np < V), t1v_np, 0.0)
    t_mass = -(cy_np + c1_np)
    eff_r = rs_r_gpu.float().cpu().numpy().astype(np.float64)
    eff_c = rs_c_gpu.float().cpu().numpy().astype(np.float64)

    clamped_r = int(((qsr_i64 > 0) & ((t_mass / np.maximum(qsr_np, 1e-30) < rs_np * 0.1) | (t_mass / np.maximum(qsr_np, 1e-30) > rs_np * 10.0))).sum())
    clamped_c = int(((qsc_i64 > 0) & ((t_mass / np.maximum(qsc_np, 1e-30) < rs_np * 0.1) | (t_mass / np.maximum(qsc_np, 1e-30) > rs_np * 10.0))).sum())

    sum_abs_r = eff_r * abs_qr_f64 + np.abs(cy_np) + np.abs(c1_np)
    sum_abs_c = eff_c * abs_qc_f64 + np.abs(cy_np) + np.abs(c1_np)
    signed_res_r = np.abs(eff_r * sum_qr_f64 - t_mass) / np.maximum(sum_abs_r, 1e-30)
    signed_res_c = np.abs(eff_c * sum_qc_f64 - t_mass) / np.maximum(sum_abs_c, 1e-30)
    signed_res_c_shared = np.abs(eff_r * sum_qc_f64 - t_mass) / np.maximum(sum_abs_c, 1e-30)

    nz_r = (qsr_i64 > 0) & (t_mass > 0.0)
    nz_c = (qsc_i64 > 0) & (t_mass > 0.0)
    max_res_r = float(signed_res_r[nz_r].max()) if nz_r.any() else 0.0
    max_res_c = float(signed_res_c[nz_c].max()) if nz_c.any() else 0.0
    emit(
        {
            "phase": "P1_ZEROSUM_FP64_DECODED",
            "case_id": "real_qwen3_chunk4096x151936_dual_layout",
            "rows_checked": 4096,
            "R_layout_dH_max_rel_signed_residual": max_res_r,
            "R_layout_dH_p99_rel_signed_residual": float(np.percentile(signed_res_r[nz_r], 99)),
            "C_layout_dW_max_rel_signed_residual": max_res_c,
            "C_layout_dW_p99_rel_signed_residual": float(np.percentile(signed_res_c[nz_c], 99)),
            "diagnostic_C_if_shared_R_scale_max_residual": float(signed_res_c_shared[nz_c].max()),
            "kernel_qsum_r_vs_fp64_max_rel": float(np.max(np.abs(sum_qr_f64[nz_r] - qsr_np[nz_r]) / np.maximum(np.abs(sum_qr_f64[nz_r]), 1e-30))),
            "kernel_qsum_c_vs_fp64_max_rel": float(np.max(np.abs(sum_qc_f64[nz_c] - qsc_np[nz_c]) / np.maximum(np.abs(sum_qc_f64[nz_c]), 1e-30))),
            "denom_zero_rows_R": int((qsr_i64 == 0).sum()),
            "denom_zero_rows_C": int((qsc_i64 == 0).sum()),
            "scale_clamped_rows_R": clamped_r,
            "scale_clamped_rows_C": clamped_c,
            "tail_zero_frac_R": r_zero_frac,
            "tail_zero_frac_C": c_zero_frac,
            "threshold_max_rel": 1e-4,
            "note": "Pre-stage decoded FP64 residual using actual GPU-executed rs_r/rs_c; post-GEMM/BF16 staging drift is reported separately in Gate 2.",
            "gate_pass": bool(max_res_r <= 1e-4 and max_res_c <= 1e-4),
        }
    )

    # =========================================================================
    # GATE 4A: Negative Dispatch Tests (Unsupported Shape / Device MUST Abort!)
    # =========================================================================
    neg_cases = [
        ("neg_bad_N_100", torch.randn((100, D), device=dev, dtype=torch.bfloat16, requires_grad=True), W_c0.detach().clone().requires_grad_(True), torch.randint(0, V, (100,), device=dev), 128),
        ("neg_bad_D_100", torch.randn((128, 100), device=dev, dtype=torch.bfloat16, requires_grad=True), torch.randn((V, 100), device=dev, dtype=torch.float32, requires_grad=True), torch.randint(0, V, (128,), device=dev), 128),
        ("neg_cpu_device", torch.randn((128, D), device="cpu", dtype=torch.bfloat16, requires_grad=True), torch.randn((V, D), device="cpu", dtype=torch.float32, requires_grad=True), torch.randint(0, V, (128,), device="cpu"), 128),
    ]
    for cname, nh, nW, ny, nck in neg_cases:
        caught_code = None
        try:
            # Clear cached W so actual_head_dispatch exercises the real shape/device fallback guard!
            adapter_b.head_cache.w_bf = None
            adapter_b.head_cache.w_nvfp4_t = None
            adapter_b.head_cache.w_nvfp4_sf_t = None
            adapter_b.head_cache.gw = None
            adapter_b.head_cache.w_nvfp4_t_res = None
            adapter_b.head_cache.w_nvfp4_sf_t_res = None
            adapter_b.head_cache.gw_res = None
            adapter_b.begin_update(f"p1_{cname}", 1)
            adapter_b.set_micro_context(0, fixed_sr_override=1234)
            _ = adapter_b.actual_head_dispatch(nh, nW, ny, chunk_tok=nck)
        except ad.DispatchContractViolation as ex:
            caught_code = ex.code
        emit(
            {
                "phase": "P1_NEGATIVE_DISPATCH",
                "case_id": cname,
                "caught_violation_code": caught_code,
                "rejected_as_required": bool(caught_code is not None),
                "gate_pass": bool(caught_code == "UNSUPPORTED_SHAPE_OR_DEVICE_BF16_FALLBACK"),
            }
        )

    del model_c0, adapter_a, adapter_b, first_batch_tensors, h0_full, y0_full, W_c0, W_bf
    torch.cuda.empty_cache()

    # =========================================================================
    # GATE 4B: A/A Save -> Reload -> Identical Next-Update Equivalence (A & B)
    # =========================================================================
    sched = ad.build_locked_lr_schedule(total_updates=args.total_updates)
    aa_results = {}
    for arm_name, dw_plan_arg, dh_plan_arg in [
        ("bf16", None, None),
        ("nvfp4_spike_split", expected_dw_plan, expected_dh_plan),
    ]:
        torch.manual_seed(args.seed_pair)
        torch.cuda.manual_seed_all(args.seed_pair)
        m1, opt1, ad1, meta1 = ad.build_qwen3_and_adamw(
            args.model_dir, dev=dev, declared_arm=arm_name,
            expected_dw_plan=dw_plan_arg, expected_dh_plan=dh_plan_arg, residual_w_stage2=True,
            chunk_tok=args.chunk_tok, seed_pair=args.seed_pair,
        )
        m1.train()

        def run_one_update(m, opt, adap, u_idx: int, attempt_tag: str) -> dict:
            ent = sched["updates"][u_idx]
            ad.set_adamw_lr(opt, ent["lr"])
            opt.zero_grad(set_to_none=True)
            adap.begin_update(attempt_tag, u_idx + 1)
            ce_sum = 0.0
            digests = []
            for mi in range(2):
                x_np, y_np, val_np, _, _, dig = plan.get_microbatch(u_idx, mi)
                digests.append(dig)
                x_t = torch.from_numpy(x_np).to(dev)
                y_t = torch.from_numpy(y_np).to(dev)
                adap.set_micro_context(mi)
                ce = adap.forward_loss(x_t, y_t, sample_digest=dig, valid_tokens=int(val_np.sum()))
                (ce / 2.0).backward()
                ce_sum += float(ce.detach().item())
            torch.cuda.synchronize()
            recs = adap.verify_and_finalize_update_receipts(expected_micros=2)
            gn = float(torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0).item())
            opt.step()
            exp_cv = adap.cache_version + 1
            adap.refresh_caches()
            post = ad.verify_post_step_invariants(m, opt, adap, expected_cache_version=exp_cv, full_finiteness=True)
            return {
                "loss_mean": ce_sum / 2.0,
                "grad_norm": gn,
                "digests": digests,
                "sr_counter_after": adap.sr_counter,
                "cache_version": adap.cache_version,
                "adam_step_count": post["adam_step_count"],
                "probes": post["probes"],
                "nvfp4_hits_sum": sum(r["actual_nvfp4_hits"] for r in recs),
            }

        run_one_update(m1, opt1, ad1, 0, f"aa_{arm_name}_orig")
        run_one_update(m1, opt1, ad1, 1, f"aa_{arm_name}_orig")
        snap2 = ad.capture_full_state(m1, opt1, ad1, successful_updates=2, committed_valid_tokens=4 * N_main, cursor_update_idx=2)
        u2_orig = run_one_update(m1, opt1, ad1, 2, f"aa_{arm_name}_orig")
        fp_orig = ad.model_weight_fingerprint(m1)
        del m1, opt1, ad1
        torch.cuda.empty_cache()

        m2, opt2, ad2, _ = ad.build_qwen3_and_adamw(
            args.model_dir, dev=dev, declared_arm=arm_name,
            expected_dw_plan=dw_plan_arg, expected_dh_plan=dh_plan_arg, residual_w_stage2=True,
            chunk_tok=args.chunk_tok, seed_pair=args.seed_pair,
        )
        m2.train()
        ad.restore_full_state(snap2, m2, opt2, ad2, dev)
        u2_reload = run_one_update(m2, opt2, ad2, 2, f"aa_{arm_name}_reload")
        fp_reload = ad.model_weight_fingerprint(m2)
        del m2, opt2, ad2, snap2
        torch.cuda.empty_cache()

        loss_diff = abs(u2_orig["loss_mean"] - u2_reload["loss_mean"])
        gn_diff = abs(u2_orig["grad_norm"] - u2_reload["grad_norm"])
        sr_match = (u2_orig["sr_counter_after"] == u2_reload["sr_counter_after"])
        step_match = (u2_orig["adam_step_count"] == u2_reload["adam_step_count"] == 3)
        dig_match = (u2_orig["digests"] == u2_reload["digests"])
        w_l2_diff = abs(u2_orig["probes"]["lm_head_l2"] - u2_reload["probes"]["lm_head_l2"])
        aa_pass = bool(loss_diff < 5e-4 and gn_diff < 5e-3 and w_l2_diff < 1e-4 and sr_match and step_match and dig_match)
        aa_results[arm_name] = {
            "u2_orig": u2_orig,
            "u2_reload": u2_reload,
            "loss_abs_diff": loss_diff,
            "grad_norm_abs_diff": gn_diff,
            "lm_head_l2_abs_diff": w_l2_diff,
            "sr_counter_exact_match": sr_match,
            "adam_step_exact_match": step_match,
            "batch_digest_exact_match": dig_match,
            "weight_bit_exact": (fp_orig == fp_reload),
            "gate_pass": aa_pass,
        }
        emit(
            {
                "phase": "P1_AA_SAVE_RELOAD",
                "case_id": f"save_reload_next_update_{arm_name}",
                "loss_abs_diff": loss_diff,
                "grad_norm_abs_diff": gn_diff,
                "lm_head_l2_abs_diff": w_l2_diff,
                "sr_counter_after": u2_reload["sr_counter_after"],
                "sr_counter_exact_match": sr_match,
                "adam_step_exact_match": step_match,
                "batch_digest_exact_match": dig_match,
                "weight_bit_exact": (fp_orig == fp_reload),
                "gate_pass": aa_pass,
            }
        )

    # =========================================================================
    # GATE 4C: Full Update-1 (GA=8, 131,072 tok) End-to-End Trunk Grad Parity
    #          (Directly guards against v0.3.1 cross-token coherent bias!)
    # =========================================================================
    u1_grads = {}
    u1_loss = {}
    u1_gn = {}
    for arm_name, dw_p, dh_p in [("bf16", None, None), ("nvfp4_spike_split", expected_dw_plan, expected_dh_plan)]:
        torch.manual_seed(args.seed_pair)
        torch.cuda.manual_seed_all(args.seed_pair)
        m_u1, opt_u1, ad_u1, _ = ad.build_qwen3_and_adamw(
            args.model_dir, dev=dev, declared_arm=arm_name,
            expected_dw_plan=dw_p, expected_dh_plan=dh_p, residual_w_stage2=True,
            chunk_tok=args.chunk_tok, seed_pair=args.seed_pair,
        )
        m_u1.train()
        opt_u1.zero_grad(set_to_none=True)
        ad_u1.begin_update(f"p1_u1_trunk_{arm_name}", 1)
        ce_sum = 0.0
        for mi in range(args.ga):
            x_np, y_np, val_np, _, _, dig = plan.get_microbatch(0, mi)
            x_t = torch.from_numpy(x_np).to(dev)
            y_t = torch.from_numpy(y_np).to(dev)
            ad_u1.set_micro_context(mi)
            ce = ad_u1.forward_loss(x_t, y_t, sample_digest=dig, valid_tokens=int(val_np.sum()))
            (ce / float(args.ga)).backward()
            ce_sum += float(ce.detach().item())
        torch.cuda.synchronize()
        ad_u1.verify_and_finalize_update_receipts(expected_micros=args.ga)
        u1_loss[arm_name] = ce_sum / float(args.ga)
        sq = 0.0
        gmap = {}
        seen_p = set()
        for n, p in m_u1.named_parameters():
            if p.grad is not None and id(p) not in seen_p:
                seen_p.add(id(p))
                gf = p.grad.detach().float()
                sq += float((gf * gf).sum().item())
                gmap[n] = gf.cpu()
        u1_gn[arm_name] = math.sqrt(sq)
        u1_grads[arm_name] = gmap
        del m_u1, opt_u1, ad_u1
        torch.cuda.empty_cache()

    gn_a, gn_b = u1_gn["bf16"], u1_gn["nvfp4_spike_split"]
    gn_rel_diff = abs(gn_b / max(1e-12, gn_a) - 1.0)
    loss_u1_diff = abs(u1_loss["nvfp4_spike_split"] - u1_loss["bf16"])
    layer_norms = {n: float(g.double().norm().item()) for n, g in u1_grads["bf16"].items()}
    max_layer_gn = max(layer_norms.values()) if layer_norms else 1.0
    sig_thr = 1e-3 * max_layer_gn
    layer_cos_list = []
    key_layers = {}
    global_dot = 0.0
    global_sq_a = 0.0
    global_sq_b = 0.0
    for n, ga_t in u1_grads["bf16"].items():
        ga_d = ga_t.double()
        gb_d = u1_grads["nvfp4_spike_split"][n].double()
        na = layer_norms[n]
        nb = float(gb_d.norm().item())
        dot_v = float((ga_d * gb_d).sum().item())
        global_dot += dot_v
        global_sq_a += na * na
        global_sq_b += nb * nb
        diff_n = float((gb_d - ga_d).norm().item())
        cos_v = dot_v / max(1e-30, na * nb) if (na > 0 and nb > 0) else 1.0
        rel_v = diff_n / max(1e-30, na)
        if na >= sig_thr:
            layer_cos_list.append((cos_v, rel_v, n, na))
        if n in (
            "model.embed_tokens.weight",
            "model.layers.2.mlp.down_proj.weight",
            "model.layers.27.mlp.down_proj.weight",
            "model.norm.weight",
        ):
            key_layers[n] = {"cos_sim": cos_v, "rel_l2": rel_v, "norm_a": na, "norm_b": nb}
    layer_cos_list.sort(key=lambda x: x[0])
    min_sig_cos, worst_rel, worst_name, _ = layer_cos_list[0]
    global_grad_cos = global_dot / max(1e-30, math.sqrt(global_sq_a) * math.sqrt(global_sq_b))
    u1_gate_pass = bool(
        gn_rel_diff <= 0.02
        and global_grad_cos >= 0.98
        and min_sig_cos >= 0.90
        and loss_u1_diff <= 2e-4 * max(1.0, u1_loss["bf16"])
    )
    emit(
        {
            "phase": "P1_COHERENT_CROSS_TOKEN_BIAS",
            "case_id": "full_update1_ga8_131072tok_trunk_parity",
            "loss_arm_a": u1_loss["bf16"],
            "loss_arm_b": u1_loss["nvfp4_spike_split"],
            "loss_abs_diff": loss_u1_diff,
            "grad_norm_arm_a": gn_a,
            "grad_norm_arm_b": gn_b,
            "grad_norm_ratio_b_over_a": gn_b / max(1e-12, gn_a),
            "grad_norm_rel_diff": gn_rel_diff,
            "global_596m_grad_cos": global_grad_cos,
            "min_significant_layer_cos": min_sig_cos,
            "worst_significant_layer_name": worst_name,
            "worst_significant_layer_rel_l2": worst_rel,
            "key_layers": key_layers,
            "thresholds": {
                "grad_norm_rel_diff_max": 0.02,
                "global_596m_grad_cos_min": 0.98,
                "min_significant_layer_cos_ge_0.1pct_max_norm": 0.90,
            },
            "gate_pass": u1_gate_pass,
        }
    )
    del u1_grads

    with gate_jsonl.open("w", encoding="utf-8", newline="\n") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    aa_summary = {
        "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "device_name": torch.cuda.get_device_name(0),
        "expected_dw_plan": expected_dw_plan,
        "expected_dh_plan": expected_dh_plan,
        "residual_w_stage2": True,
        "sampler_plan_sha256": plan.plan_sha256,
        "all_p1_gates_pass": all_gates_pass,
        "total_gate_records": len(records),
        "failed_cases": [f"{r['phase']}/{r['case_id']}" for r in records if not r.get("gate_pass", True)],
        "aa_save_reload": aa_results,
    }
    aa_json.write_text(json.dumps(aa_summary, indent=2) + "\n", encoding="utf-8")
    print(f"[P1_DONE] all_pass={all_gates_pass} total={len(records)} failed={aa_summary['failed_cases']}", flush=True)
    if not all_gates_pass:
        sys.exit(2)


if __name__ == "__main__":
    main()
