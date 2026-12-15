#!/usr/bin/env python3
"""
Blackwell `sm_120a` Native `UE8M0-MXFP8` (`1x32 VEC32_UE8M0`) Spike-Split Training Kernel Study
(`NS-Tau-P415-G4-v0.5-Infer1Plus6-And-UE8M0Train`, Track 2)

Stages:
  --stage p1       : Synthetic VEC32_UE8M0 bit-exact matmul + PTX decode probe, followed by
                     main-shape Qwen/Qwen3-0.6B-Base P1 gates (forward, dH/dW, coherent dH bias,
                     FP64 decoded dual-layout zero-sum on all 4096 rows, GA=4 + upstream 0.375,
                     Update-1 GA=8 596M trunk parity, deterministic A/A reload).
  --stage timing   : Same-card 5-block interleaved 3-way timing (`bf16` vs `nvfp4_res2` vs
                     `mxfp8_ue8m0`) for `head_only_frozen` & `e2e_fixed_segment`, plus decode
                     batch-size (`M=1..4096`) PTX/cuBLASLt bottleneck microbenchmark.
  --stage train64m : Full 0 -> 64M (`488` updates = `63,963,136` valid tokens) `UE8M0-MXFP8`
                     training on identical `FineWeb-Edu` `DeterministicBatchPlan(20261214)` &
                     `lr_schedule_488.json` as v0.4, saving milestones (`0M/8M/16M/32M/64M`)
                     and evaluating all milestones via pure-BF16 `scripts/run_eval_bf16.py`.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import statistics
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from spike_split_lmhead import adapter as ad
from spike_split_lmhead import mxfp8_ops as mx_ops
from spike_split_lmhead import ops as nv_ops

MILESTONE_UPDATES = {0: "0M", 61: "8M", 122: "16M", 244: "32M", 488: "64M"}


def append_jsonl(path: Path, row: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")


def query_gpu_telemetry() -> dict[str, Any]:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=clocks.sm,clocks.mem,power.draw,temperature.gpu,memory.used", "--format=csv,noheader,nounits"],
            text=True,
        ).strip()
        parts = [p.strip() for p in out.splitlines()[0].split(",")]
        return {
            "sm_clock_mhz": float(parts[0]),
            "mem_clock_mhz": float(parts[1]),
            "power_w": float(parts[2]),
            "temp_c": float(parts[3]),
            "smi_mem_used_mib": float(parts[4]),
        }
    except Exception as ex:
        return {"telemetry_err": repr(ex)}


def decode_e4m3_byte_lut_f64() -> np.ndarray:
    u8 = torch.arange(256, dtype=torch.uint8)
    return u8.view(torch.float8_e4m3fn).to(torch.float64).numpy()


def decode_ue8m0_byte_lut_f64() -> np.ndarray:
    e = np.arange(256, dtype=np.int64)
    out = np.empty((256,), dtype=np.float64)
    out[:255] = np.ldexp(1.0, (e[:255] - 127).astype(np.int32))
    out[255] = np.nan
    return out


def decode_swizzled_mxfp8_full_f64(q_e4_cpu: np.ndarray, sf_u8_cpu: np.ndarray) -> np.ndarray:
    """Exact FP64 decoder for small/medium 128x4 swizzled UE8M0-MXFP8 matrices [M, K]."""
    M, K = q_e4_cpu.shape
    nb = K // 32
    assert M % 128 == 0 and nb % 4 == 0
    e4_lut = decode_e4m3_byte_lut_f64()
    ue_lut = decode_ue8m0_byte_lut_f64()
    sf_flat = sf_u8_cpu.reshape(-1)
    r = np.arange(M, dtype=np.int64)[:, None]
    b = np.arange(nb, dtype=np.int64)[None, :]
    sf_idx = (
        (((r // 128) * (nb // 4) + (b // 4)) * 512)
        + ((r % 32) * 16)
        + (((r % 128) // 32) * 4)
        + (b % 4)
    )
    scales = ue_lut[sf_flat[sf_idx]]
    vals = e4_lut[q_e4_cpu] * np.repeat(scales, 32, axis=1)
    return vals


def decode_swizzled_mxfp8_row_sums_f64(
    q_e4_cpu: np.ndarray, sf_u8_cpu: np.ndarray, transpose_rows: bool = False
) -> Tuple[np.ndarray, np.ndarray, float]:
    """Chunked exact FP64 row-sum decoder for large [4096, 151936] or [151936, 4096] UE8M0-MXFP8."""
    M, K = q_e4_cpu.shape
    nb = K // 32
    assert M % 128 == 0 and nb % 4 == 0, f"Bad swizzle shape M={M} K={K} nb={nb}"
    e4_lut = decode_e4m3_byte_lut_f64()
    ue_lut = decode_ue8m0_byte_lut_f64()
    sf_flat = sf_u8_cpu.reshape(-1)
    b = np.arange(nb, dtype=np.int64)[None, :]

    row_sum = np.zeros((K if transpose_rows else M,), dtype=np.float64)
    row_abs = np.zeros((K if transpose_rows else M,), dtype=np.float64)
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
        scales = ue_lut[sf_flat[sf_idx]]
        vals = e4_lut[q_e4_cpu[r0:r1]] * np.repeat(scales, 32, axis=1)
        zero_cnt += int((vals == 0.0).sum())
        if not transpose_rows:
            row_sum[r0:r1] = vals.sum(axis=1)
            row_abs[r0:r1] = np.abs(vals).sum(axis=1)
        else:
            row_sum += vals.sum(axis=0)
            row_abs += np.abs(vals).sum(axis=0)
    return row_sum, row_abs, float(zero_cnt) / float(total_cnt)


def tensor_err_f64(cand: torch.Tensor, ref: torch.Tensor) -> dict[str, float]:
    c = cand.detach().double()
    r = ref.detach().double()
    diff = c - r
    ref_l2 = float(r.norm().item())
    cand_l2 = float(c.norm().item())
    diff_l2 = float(diff.norm().item())
    cos = float((c * r).sum().item()) / max(1e-30, cand_l2 * ref_l2)
    return {
        "ref_l2": ref_l2,
        "cand_l2": cand_l2,
        "rel_l2": diff_l2 / max(1e-30, ref_l2),
        "cos_sim": cos,
        "max_abs": float(diff.abs().max().item()),
    }


def fp32_oracle_from_bf16_logits(
    h_in: torch.Tensor, W_bf: torch.Tensor, targets: torch.Tensor, chunk_tok: int = 4096
) -> Tuple[float, torch.Tensor, torch.Tensor]:
    prev_tf32 = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    try:
        N, D = h_in.shape
        V = W_bf.shape[0]
        dev = h_in.device
        y_i64 = targets.to(torch.int64).contiguous()
        inv_n = 1.0 / float(N)
        loss_sum = 0.0
        dH_ref = torch.zeros((N, D), device=dev, dtype=torch.float32)
        dW_ref = torch.zeros((V, D), device=dev, dtype=torch.float32)
        W_f32 = W_bf.float()
        for s in range(0, N, chunk_tok):
            e = min(N, s + chunk_tok)
            hc = h_in[s:e].detach().to(torch.bfloat16).contiguous()
            yc = y_i64[s:e]
            lg = F.linear(hc, W_bf).float()
            loss_sum += float(F.cross_entropy(lg, yc, reduction="sum").item())
            p = torch.softmax(lg, dim=-1)
            p[torch.arange(e - s, device=dev), yc] -= 1.0
            p.mul_(inv_n)
            dH_ref[s:e] = torch.matmul(p, W_f32)
            dW_ref.add_(torch.matmul(p.T, hc.float()))
        return loss_sum * inv_n, dH_ref, dW_ref
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev_tf32


def run_stage_p1(model_dir: str, train_bin: str, out_dir: Path, chunk_tok: int = 4096) -> None:
    out_p = out_dir / "p1_mxfp8_gates.jsonl"
    if out_p.exists():
        out_p.unlink()
    dev = torch.device("cuda:0")
    ext = mx_ops.get_mxfp8_spike_split_ext(verbose=True)

    # ------------------------------------------------------------------
    # Gate 0: Synthetic Blackwell VEC32_UE8M0 Bit-Exact Swizzle & GEMM Probe
    # ------------------------------------------------------------------
    torch.manual_seed(20261215)
    M, N, K = 256, 256, 256
    # Deliberately mix widely varying row/block scales (1e-4 to 1e+2) to stress UE8M0!
    A_bf = (torch.randn(M, K, device=dev) * torch.exp2(torch.linspace(-12, 6, M, device=dev))[:, None]).to(torch.bfloat16)
    B_bf = (torch.randn(N, K, device=dev) * torch.exp2(torch.linspace(-10, 4, N, device=dev))[:, None]).to(torch.bfloat16)
    # quant_t_mxfp8(X [rows, cols]) -> XT [cols, rows], so pass A_bf.T [K, M] -> A_e4 [M, K]!
    A_e4, A_sf = ext.quant_t_mxfp8(A_bf.T.contiguous())
    B_e4, B_sf = ext.quant_t_mxfp8(B_bf.T.contiguous())

    A_dec = torch.from_numpy(decode_swizzled_mxfp8_full_f64(A_e4.cpu().numpy(), A_sf.cpu().numpy())).to(dev)
    B_dec = torch.from_numpy(decode_swizzled_mxfp8_full_f64(B_e4.cpu().numpy(), B_sf.cpu().numpy())).to(dev)
    quant_a_rel = tensor_err_f64(A_dec, A_bf.double())["rel_l2"]
    quant_b_rel = tensor_err_f64(B_dec, B_bf.double())["rel_l2"]

    C_gpu = ext.mxfp8_gemm(A_e4, A_sf, B_e4, B_sf, 1.0, True, None, 0.0, None)
    C_exact = A_dec @ B_dec.T
    gemm_exact_err = tensor_err_f64(C_gpu, C_exact)

    # Check host_alpha=0.375 and beta=1.0 accumulation
    C_init = torch.randn(M, N, device=dev, dtype=torch.float32)
    C_acc = C_init.clone()
    ext.mxfp8_gemm(A_e4, A_sf, B_e4, B_sf, 0.375, True, C_acc, 1.0, None)
    C_acc_ref = C_init.double() + 0.375 * C_exact
    gemm_accum_err = tensor_err_f64(C_acc, C_acc_ref)

    dh_native_fp32 = bool(ext.mxfp8_plan_uses_native_fp32(chunk_tok, 1024, 151936))
    dw_native_fp32 = bool(ext.mxfp8_plan_uses_native_fp32(151936, 1024, chunk_tok))

    g0 = {
        "gate": "synthetic_vec32_ue8m0_probe",
        "quant_a_rel_l2": quant_a_rel,
        "quant_b_rel_l2": quant_b_rel,
        "gemm_vs_fp64_decoded_rel_l2": gemm_exact_err["rel_l2"],
        "gemm_vs_fp64_decoded_max_abs": gemm_exact_err["max_abs"],
        "gemm_beta1_alpha0375_rel_l2": gemm_accum_err["rel_l2"],
        "dh_plan_native_fp32": dh_native_fp32,
        "dw_plan_native_fp32": dw_native_fp32,
        "pass": bool(quant_a_rel < 0.03 and quant_b_rel < 0.03 and gemm_exact_err["rel_l2"] < 1e-4 and gemm_accum_err["rel_l2"] < 1e-4),
    }
    append_jsonl(out_p, g0)
    print(f"[P1_G0_SYNTH] {json.dumps(g0)}", flush=True)
    if not g0["pass"]:
        raise RuntimeError(f"Synthetic VEC32_UE8M0 probe FAILED: {g0}")

    # ------------------------------------------------------------------
    # Load pinned Qwen/Qwen3-0.6B-Base + 3 real FineWeb-Edu batches
    # ------------------------------------------------------------------
    torch.manual_seed(20261214)
    torch.cuda.manual_seed_all(20261214)
    model, opt, _, meta = ad.build_qwen3_and_adamw(
        model_dir, dev=dev, declared_arm="bf16", expected_dw_plan=None, chunk_tok=chunk_tok, seed_pair=20261214
    )
    D, V = meta["hidden_size"], meta["vocab_size"]
    plan = ad.DeterministicBatchPlan(
        train_bin, micro_batch=8, seq_len=2048, ga=8, total_updates=4, seed_pair=20261214, vocab_size=V
    )
    W_bf = model.lm_head.weight.detach().to(torch.bfloat16).contiguous()
    cache = mx_ops.MXFP8WeightCache(ext)
    cache.refresh(W_bf)

    # Check single-stage W weight quant rel L2 on actual Qwen3-0.6B-Base LM-Head
    # (Sample first 4096 rows x 1024 to measure exact W^T quant error cleanly)
    W_dec_sample = decode_swizzled_mxfp8_full_f64(
        cache.w_mxfp8_t[:, :4096].cpu().numpy(),
        ext.quant_t_mxfp8(W_bf[:4096].contiguous())[1].cpu().numpy(),
    ).T
    w_quant_rel = tensor_err_f64(torch.from_numpy(W_dec_sample), W_bf[:4096].cpu().double())["rel_l2"]
    print(f"[W_MXFP8_SINGLE_STAGE] rel_l2(4096 rows)={w_quant_rel:.6f}", flush=True)

    # ------------------------------------------------------------------
    # Gate 1 & 2: Main-Shape Forward, Backward (dH, dW), Coherent dH Bias
    # ------------------------------------------------------------------
    h_batches = []
    for bi in range(3):
        xb, yb, _, _, _, dig = plan.get_microbatch(0, bi)
        xt = torch.from_numpy(xb).to(dev)
        yt = torch.from_numpy(yb).to(dev).reshape(-1)
        model.eval()
        with torch.no_grad():
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                h_b = model.model(input_ids=xt, use_cache=False).last_hidden_state.reshape(-1, D).detach().contiguous()
        h_batches.append((bi, h_b, yt, dig))

        l_ref, dh_ref, dw_ref = fp32_oracle_from_bf16_logits(h_b, W_bf, yt, chunk_tok=chunk_tok)

        # Arm A (BF16 chunked reference)
        h_a = h_b.detach().clone().requires_grad_(True)
        W_a = model.lm_head.weight.detach().clone().requires_grad_(True)
        l_a = nv_ops.compute_universal_lm_head_ce(h_a, W_a, yt, mode="bf16", chunk_tok=chunk_tok)
        l_a.backward()
        dh_a_err = tensor_err_f64(h_a.grad, dh_ref)
        dw_a_err = tensor_err_f64(W_a.grad, dw_ref)
        bias_a = float((h_a.grad.double() - dh_ref.double()).mean(dim=0).norm().item()) / max(1e-30, float(dh_ref.double().mean(dim=0).norm().item()))

        # Arm C (UE8M0-MXFP8 Spike-Split)
        h_c = h_b.detach().clone().requires_grad_(True)
        W_c = model.lm_head.weight.detach().clone().requires_grad_(True)
        l_c = mx_ops.compute_mxfp8_ue8m0_lm_head_ce(h_c, W_c, yt, cache=cache, chunk_tok=chunk_tok)
        l_c.backward()
        dh_c_err = tensor_err_f64(h_c.grad, dh_ref)
        dw_c_err = tensor_err_f64(W_c.grad, dw_ref)
        bias_c = float((h_c.grad.double() - dh_ref.double()).mean(dim=0).norm().item()) / max(1e-30, float(dh_ref.double().mean(dim=0).norm().item()))

        row = {
            "gate": f"main_shape_batch_{bi}",
            "digest": dig,
            "loss_ref": l_ref,
            "loss_bf16": float(l_a.item()),
            "loss_mxfp8": float(l_c.item()),
            "loss_abs_diff": abs(float(l_c.item()) - l_ref),
            "bf16_dh_rel_l2": dh_a_err["rel_l2"],
            "bf16_dw_rel_l2": dw_a_err["rel_l2"],
            "bf16_coherent_dh_bias": bias_a,
            "mxfp8_dh_rel_l2": dh_c_err["rel_l2"],
            "mxfp8_dh_cos": dh_c_err["cos_sim"],
            "mxfp8_dw_rel_l2": dw_c_err["rel_l2"],
            "mxfp8_dw_cos": dw_c_err["cos_sim"],
            "mxfp8_coherent_dh_bias": bias_c,
            "mxfp8_coh_bias_ratio_vs_bf16": bias_c / max(1e-30, bias_a),
            "mxfp8_coh_bias_le_008": bool(bias_c <= 0.08),
            "w_mxfp8_single_stage_rel_l2_4096": w_quant_rel if bi == 0 else None,
            "pass": bool(
                abs(float(l_c.item()) - l_ref) <= 2e-4
                and dh_c_err["rel_l2"] <= 0.05
                and dh_c_err["cos_sim"] >= 0.995
                and dw_c_err["rel_l2"] <= 0.05
                and dw_c_err["cos_sim"] >= 0.995
                and bias_c <= 0.12
            ),
        }
        append_jsonl(out_p, row)
        print(
            f"[P1_BATCH_{bi}] dH_rel={dh_c_err['rel_l2']:.5f} (cos={dh_c_err['cos_sim']:.6f}) "
            f"dW_rel={dw_c_err['rel_l2']:.5f} (cos={dw_c_err['cos_sim']:.6f}) "
            f"coh_bias={bias_c:.5f} (bf16={bias_a:.5f}) pass={row['pass']}",
            flush=True,
        )
        if not row["pass"]:
            raise RuntimeError(f"Main-shape P1 batch {bi} FAILED: {row}")

    # ------------------------------------------------------------------
    # Gate 3: FP64 Decoded Dual-Layout Zero-Sum Residual Audit (ALL 4096 rows)
    # ------------------------------------------------------------------
    _, h0, y0, _ = h_batches[0]
    hc0 = h0[:chunk_tok].to(torch.bfloat16).contiguous()
    yc0 = y0[:chunk_tok].to(torch.int32).contiguous()
    lg0 = F.linear(hc0, W_bf)
    (
        _, _, py_val, t1_idx, t1_val, row_s, q_sum_r, q_sum_c, q_e4, q_sf, qt_e4, qt_sf
    ) = ext.ce_spike_split_dual_mxfp8(lg0, yc0, True, True)
    dh_tail = ext.mxfp8_gemm(q_e4, q_sf, cache.w_mxfp8_t, cache.w_mxfp8_sf_t, 1.0, dh_native_fp32, None, 0.0, None)
    _, _, rs_r_gpu, rs_c_gpu = ext.head_dh_and_hscale_mxfp8(
        dh_tail, hc0, W_bf, yc0, py_val, t1_idx, t1_val, row_s, q_sum_r, q_sum_c,
        1.0 / float(chunk_tok), True, None, True
    )
    torch.cuda.synchronize()
    sum_r_dec, _, zfrac_r = decode_swizzled_mxfp8_row_sums_f64(q_e4.cpu().numpy(), q_sf.cpu().numpy(), transpose_rows=False)
    sum_c_dec, _, zfrac_c = decode_swizzled_mxfp8_row_sums_f64(qt_e4.cpu().numpy(), qt_sf.cpu().numpy(), transpose_rows=True)
    py_np = py_val.cpu().numpy().astype(np.float64)
    t1_np = t1_val.cpu().numpy().astype(np.float64)
    rs_r_np = rs_r_gpu.cpu().numpy().astype(np.float64)
    rs_c_np = rs_c_gpu.cpu().numpy().astype(np.float64)
    spike_sum = (py_np - 1.0) + t1_np
    res_r = np.abs(spike_sum + rs_r_np * sum_r_dec)
    res_c = np.abs(spike_sum + rs_c_np * sum_c_dec)
    g3 = {
        "gate": "fp64_decoded_dual_zerosum_4096",
        "max_abs_res_r_dh": float(res_r.max()),
        "p99_abs_res_r_dh": float(np.percentile(res_r, 99)),
        "max_abs_res_c_dw": float(res_c.max()),
        "p99_abs_res_c_dw": float(np.percentile(res_c, 99)),
        "tail_zero_frac_r": zfrac_r,
        "tail_zero_frac_c": zfrac_c,
        "pass": bool(float(res_r.max()) <= 1e-4 and float(res_c.max()) <= 1e-4),
    }
    append_jsonl(out_p, g3)
    print(f"[P1_G3_ZEROSUM] {json.dumps(g3)}", flush=True)
    if not g3["pass"]:
        raise RuntimeError(f"FP64 Dual Zero-Sum audit FAILED: {g3}")

    # ------------------------------------------------------------------
    # Gate 4: Non-Unit Upstream (0.375) + Update-1 Full 596M GA=8 Trunk Parity
    # ------------------------------------------------------------------
    h_u = h0.detach().clone().requires_grad_(True)
    W_u = model.lm_head.weight.detach().clone().requires_grad_(True)
    l_u = mx_ops.compute_mxfp8_ue8m0_lm_head_ce(h_u, W_u, y0, cache=cache, chunk_tok=chunk_tok)
    l_u.backward(torch.tensor(0.375, device=dev))
    _, dh0_ref, dw0_ref = fp32_oracle_from_bf16_logits(h0, W_bf, y0, chunk_tok=chunk_tok)
    up_dh_rel = tensor_err_f64(h_u.grad, dh0_ref * 0.375)["rel_l2"]
    up_dw_rel = tensor_err_f64(W_u.grad, dw0_ref * 0.375)["rel_l2"]

    # Full 596M Update-1 GA=8 comparison: BF16 vs UE8M0-MXFP8
    base_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    grads_by_arm = {}
    for arm_tag in ("bf16", "mxfp8_ue8m0"):
        model.load_state_dict(base_state, strict=True)
        model.train()
        opt.zero_grad(set_to_none=True)
        if arm_tag == "mxfp8_ue8m0":
            cache.refresh(model.lm_head.weight)
        for m_i in range(8):
            xb, yb, _, _, _, _ = plan.get_microbatch(0, m_i)
            xt = torch.from_numpy(xb).to(dev)
            yt = torch.from_numpy(yb).to(dev).reshape(-1)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                h_out = model.model(input_ids=xt, use_cache=False).last_hidden_state.reshape(-1, D)
            if arm_tag == "bf16":
                loss = nv_ops.compute_universal_lm_head_ce(h_out, model.lm_head.weight, yt, mode="bf16", chunk_tok=chunk_tok)
            else:
                loss = mx_ops.compute_mxfp8_ue8m0_lm_head_ce(h_out, model.lm_head.weight, yt, cache=cache, chunk_tok=chunk_tok)
            (loss / 8.0).backward()
        grads_by_arm[arm_tag] = {n: p.grad.detach().cpu().clone() for n, p in model.named_parameters() if p.grad is not None}

    dot = 0.0
    na2 = 0.0
    nb2 = 0.0
    for n, ga in grads_by_arm["bf16"].items():
        gb = grads_by_arm["mxfp8_ue8m0"][n]
        a64 = ga.double()
        b64 = gb.double()
        dot += float((a64 * b64).sum().item())
        na2 += float((a64 * a64).sum().item())
        nb2 += float((b64 * b64).sum().item())
    gn_a = math.sqrt(na2)
    gn_b = math.sqrt(nb2)
    global_cos = dot / max(1e-30, gn_a * gn_b)
    gn_rel = abs(gn_b - gn_a) / max(1e-30, gn_a)
    lm_head_cos = tensor_err_f64(grads_by_arm["mxfp8_ue8m0"]["model.embed_tokens.weight"], grads_by_arm["bf16"]["model.embed_tokens.weight"])["cos_sim"]

    # Deterministic A/A test:
    # (a) Isolated LM-Head A/A on frozen h0 (excludes 28-layer SDPA backward non-determinism)
    aa_head_dh, aa_head_dw = [], []
    for _ in range(2):
        hh = h0.detach().clone().requires_grad_(True)
        ww = model.lm_head.weight.detach().clone().requires_grad_(True)
        lh = mx_ops.compute_mxfp8_ue8m0_lm_head_ce(hh, ww, y0, cache=cache, chunk_tok=chunk_tok)
        lh.backward()
        aa_head_dh.append(hh.grad.detach().cpu().clone())
        aa_head_dw.append(ww.grad.detach().cpu().clone())
    aa_head_dh_err = tensor_err_f64(aa_head_dh[0], aa_head_dh[1])
    aa_head_dw_err = tensor_err_f64(aa_head_dw[0], aa_head_dw[1])

    # (b) Full-model A/A (includes tied embed_tokens + 28-layer SDPA backward)
    model.load_state_dict(base_state, strict=True)
    cache.refresh(model.lm_head.weight)
    xb, yb, _, _, _, _ = plan.get_microbatch(0, 0)
    xt, yt = torch.from_numpy(xb).to(dev), torch.from_numpy(yb).to(dev).reshape(-1)
    aa_grads, aa_losses, aa_gns = [], [], []
    for _ in range(2):
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            h_out = model.model(input_ids=xt, use_cache=False).last_hidden_state.reshape(-1, D)
        loss = mx_ops.compute_mxfp8_ue8m0_lm_head_ce(h_out, model.lm_head.weight, yt, cache=cache, chunk_tok=chunk_tok)
        loss.backward()
        aa_losses.append(float(loss.detach().item()))
        aa_gns.append(math.sqrt(sum(float(p.grad.detach().double().pow(2).sum().item()) for p in model.parameters() if p.grad is not None)))
        aa_grads.append(model.lm_head.weight.grad.detach().cpu().clone())
    aa_err = tensor_err_f64(aa_grads[0], aa_grads[1])
    aa_loss_diff = abs(aa_losses[0] - aa_losses[1])
    aa_gn_rel = abs(aa_gns[0] - aa_gns[1]) / max(1e-30, aa_gns[0])

    g4 = {
        "gate": "update1_596m_trunk_parity_and_aa",
        "upstream_0375_dh_rel_l2": up_dh_rel,
        "upstream_0375_dw_rel_l2": up_dw_rel,
        "bf16_u1_grad_norm": gn_a,
        "mxfp8_u1_grad_norm": gn_b,
        "u1_grad_norm_rel_diff": gn_rel,
        "u1_global_596m_grad_cos_fp64": global_cos,
        "u1_tied_embed_grad_cos_fp64": lm_head_cos,
        "aa_head_only_dh_rel_l2": aa_head_dh_err["rel_l2"],
        "aa_head_only_dw_rel_l2": aa_head_dw_err["rel_l2"],
        "aa_head_only_dh_max_abs": aa_head_dh_err["max_abs"],
        "aa_full_model_loss_abs_diff": aa_loss_diff,
        "aa_full_model_grad_norm_rel_diff": aa_gn_rel,
        "aa_full_model_tied_embed_rel_l2": aa_err["rel_l2"],
        "aa_full_model_tied_embed_cos": aa_err["cos_sim"],
        "pass": bool(
            up_dh_rel <= 0.05
            and up_dw_rel <= 0.05
            and gn_rel <= 0.02
            and global_cos >= 0.98
            and lm_head_cos >= 0.995
            and aa_head_dh_err["rel_l2"] <= 1e-6
            and aa_head_dw_err["rel_l2"] <= 1e-5
            and aa_loss_diff <= 1e-5
            and aa_gn_rel <= 1e-3
            and aa_err["cos_sim"] >= 0.9999
        ),
    }
    append_jsonl(out_p, g4)
    print(f"[P1_G4_TRUNK_AA] {json.dumps(g4)}", flush=True)
    if not g4["pass"]:
        raise RuntimeError(f"Update-1 trunk parity / AA FAILED: {g4}")
    print("[P1_MXFP8_ALL_GATES_PASSED]", flush=True)


def run_stage_timing(model_dir: str, train_bin: str, out_dir: Path, chunk_tok: int = 4096) -> None:
    out_p = out_dir / "timing_3way_abba.jsonl"
    if out_p.exists():
        out_p.unlink()
    dev = torch.device("cuda:0")
    ext_nv = nv_ops.get_spike_split_ext()
    ext_mx = mx_ops.get_mxfp8_spike_split_ext()

    torch.manual_seed(20261214)
    torch.cuda.manual_seed_all(20261214)
    model, opt, adapter_a, meta = ad.build_qwen3_and_adamw(
        model_dir, dev=dev, declared_arm="bf16", expected_dw_plan=None, chunk_tok=chunk_tok, seed_pair=20261214
    )
    D, V = meta["hidden_size"], meta["vocab_size"]
    base_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    plan = ad.DeterministicBatchPlan(
        train_bin, micro_batch=8, seq_len=2048, ga=8, total_updates=4, seed_pair=20261214, vocab_size=V
    )
    sched = ad.build_locked_lr_schedule(total_updates=488)

    x0_np, y0_np, _, _, _, head_dig = plan.get_microbatch(0, 0)
    x0_t = torch.from_numpy(x0_np).to(dev)
    y0_t = torch.from_numpy(y0_np).to(dev).reshape(-1)
    model.eval()
    with torch.no_grad():
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            h_frozen = model.model(input_ids=x0_t, use_cache=False).last_hidden_state.reshape(-1, D).detach().contiguous()
    W_frozen = model.lm_head.weight.detach().clone()

    nv_cache = nv_ops.LMHeadWeightCache(mode="nvfp4_spike_split", apply_h16=False, residual_w_stage2=True)
    mx_cache = mx_ops.MXFP8WeightCache(ext_mx)
    bf_cache = nv_ops.LMHeadWeightCache(mode="bf16")

    def run_head_once(arm: str, h_t: torch.Tensor, W_t: torch.Tensor, sr_seed: int) -> None:
        if arm == "A_bf16":
            l = nv_ops.compute_universal_lm_head_ce(h_t, W_t, y0_t, mode="bf16", cache=bf_cache, chunk_tok=chunk_tok)
        elif arm == "B_nvfp4_res2":
            l = nv_ops.compute_universal_lm_head_ce(
                h_t, W_t, y0_t, mode="nvfp4_spike_split", cache=nv_cache, chunk_tok=chunk_tok,
                zero_sum_renorm=True, use_sr=True, apply_h16=False, independent_dw_zerosum=True,
                fixed_sr_seed=sr_seed, residual_w_stage2=True,
            )
        else:
            l = mx_ops.compute_mxfp8_ue8m0_lm_head_ce(
                h_t, W_t, y0_t, cache=mx_cache, chunk_tok=chunk_tok, zero_sum_renorm=True, independent_dw_zerosum=True
            )
        l.backward()

    def refresh_arm(arm: str, W_t: torch.Tensor) -> None:
        if arm == "A_bf16":
            bf_cache.refresh(W_t)
        elif arm == "B_nvfp4_res2":
            nv_cache.refresh(W_t)
        else:
            mx_cache.refresh(W_t)

    # 5 Latin-balanced 6-slot palindrome blocks (every arm runs 2x per block, balanced positions)
    ORDERS = [
        ["A_bf16", "B_nvfp4_res2", "C_mxfp8_ue8m0", "C_mxfp8_ue8m0", "B_nvfp4_res2", "A_bf16"],
        ["B_nvfp4_res2", "C_mxfp8_ue8m0", "A_bf16", "A_bf16", "C_mxfp8_ue8m0", "B_nvfp4_res2"],
        ["C_mxfp8_ue8m0", "A_bf16", "B_nvfp4_res2", "B_nvfp4_res2", "A_bf16", "C_mxfp8_ue8m0"],
        ["A_bf16", "C_mxfp8_ue8m0", "B_nvfp4_res2", "B_nvfp4_res2", "C_mxfp8_ue8m0", "A_bf16"],
        ["C_mxfp8_ue8m0", "B_nvfp4_res2", "A_bf16", "A_bf16", "B_nvfp4_res2", "C_mxfp8_ue8m0"],
    ]

    # Warmup all 3 arms
    for arm in ("A_bf16", "B_nvfp4_res2", "C_mxfp8_ue8m0"):
        refresh_arm(arm, W_frozen)
        for wi in range(2):
            h_t = h_frozen.detach().clone().requires_grad_(True)
            W_t = W_frozen.detach().clone().requires_grad_(True)
            run_head_once(arm, h_t, W_t, 100 + wi)
        torch.cuda.synchronize()

    # Suite 1: Head-only frozen (8 iters/trial)
    head_iters = 8
    tok_micro = 8 * 2048
    head_trials = []
    for b_idx, order in enumerate(ORDERS, start=1):
        for pos, arm in enumerate(order):
            h_t = h_frozen.detach().clone().requires_grad_(True)
            W_t = W_frozen.detach().clone().requires_grad_(True)
            refresh_arm(arm, W_t)
            run_head_once(arm, h_t, W_t, 500 + b_idx * 10 + pos)
            h_t.grad = None
            W_t.grad = None
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            ev0, ev1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            t0 = time.perf_counter()
            ev0.record()
            for it in range(head_iters):
                h_t.grad = None
                W_t.grad = None
                run_head_once(arm, h_t, W_t, 10000 + b_idx * 100 + pos * 10 + it)
            ev1.record()
            torch.cuda.synchronize()
            wall_s = time.perf_counter() - t0
            gpu_ms = float(ev0.elapsed_time(ev1))
            rec = {
                "record_type": "timing_trial",
                "suite": "head_only_frozen_3way",
                "block_idx": b_idx,
                "position_idx": pos,
                "arm": arm,
                "wall_s": wall_s,
                "gpu_ms": gpu_ms,
                "valid_tokens": tok_micro * head_iters,
                "valid_tokens_per_s_wall": (tok_micro * head_iters) / wall_s,
                "peak_alloc_gb": torch.cuda.max_memory_allocated() / 1e9,
                "telemetry": query_gpu_telemetry(),
            }
            head_trials.append(rec)
            append_jsonl(out_p, rec)
        print(f"  [TIMING_HEAD_3WAY] block {b_idx}/5 done", flush=True)

    # Suite 2: E2E fixed segment (K=2 updates, GA=8, 262,144 tok/trial)
    e2e_batches = []
    for u_i in range(2):
        u_list = []
        for m_i in range(8):
            xb, yb, _, _, _, _ = plan.get_microbatch(u_i, m_i)
            u_list.append((torch.from_numpy(xb).pin_memory(), torch.from_numpy(yb).pin_memory()))
        e2e_batches.append(u_list)

    decay_p, nodecay_p = [], []
    seen_p: set[int] = set()
    for name_p, p in model.named_parameters():
        if not p.requires_grad or id(p) in seen_p:
            continue
        seen_p.add(id(p))
        if p.ndim < 2 or "norm" in name_p or "bias" in name_p or "embed_tokens" in name_p or "lm_head" in name_p:
            nodecay_p.append(p)
        else:
            decay_p.append(p)

    e2e_trials = []
    for b_idx, order in enumerate(ORDERS, start=1):
        for pos, arm in enumerate(order):
            model.load_state_dict(base_state, strict=True)
            opt_f = torch.optim.AdamW(
                [{"params": decay_p, "weight_decay": 0.05}, {"params": nodecay_p, "weight_decay": 0.0}],
                lr=float(sched["peak_lr"]), betas=(0.9, 0.95), eps=1e-8, fused=True,
            )
            refresh_arm(arm, model.lm_head.weight)
            model.train()
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            ev0, ev1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            t0 = time.perf_counter()
            ev0.record()
            for u_i in range(2):
                lr_u = float(sched["updates"][u_i]["lr"])
                for pg in opt_f.param_groups:
                    pg["lr"] = lr_u
                opt_f.zero_grad(set_to_none=True)
                for m_i, (xb_p, yb_p) in enumerate(e2e_batches[u_i]):
                    xt = xb_p.to(dev, non_blocking=True)
                    yt = yb_p.to(dev, non_blocking=True).reshape(-1)
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        h_out = model.model(input_ids=xt, use_cache=False).last_hidden_state.reshape(-1, D)
                    if arm == "A_bf16":
                        loss = nv_ops.compute_universal_lm_head_ce(h_out, model.lm_head.weight, yt, mode="bf16", cache=bf_cache, chunk_tok=chunk_tok)
                    elif arm == "B_nvfp4_res2":
                        loss = nv_ops.compute_universal_lm_head_ce(
                            h_out, model.lm_head.weight, yt, mode="nvfp4_spike_split", cache=nv_cache, chunk_tok=chunk_tok,
                            zero_sum_renorm=True, use_sr=True, apply_h16=False, independent_dw_zerosum=True,
                            fixed_sr_seed=20000 + u_i * 10 + m_i, residual_w_stage2=True,
                        )
                    else:
                        loss = mx_ops.compute_mxfp8_ue8m0_lm_head_ce(
                            h_out, model.lm_head.weight, yt, cache=mx_cache, chunk_tok=chunk_tok,
                            zero_sum_renorm=True, independent_dw_zerosum=True,
                        )
                    (loss / 8.0).backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt_f.step()
                refresh_arm(arm, model.lm_head.weight)
            ev1.record()
            torch.cuda.synchronize()
            wall_s = time.perf_counter() - t0
            gpu_ms = float(ev0.elapsed_time(ev1))
            tot_tok = 2 * 8 * tok_micro
            rec = {
                "record_type": "timing_trial",
                "suite": "e2e_fixed_segment_3way",
                "block_idx": b_idx,
                "position_idx": pos,
                "arm": arm,
                "wall_s": wall_s,
                "gpu_ms": gpu_ms,
                "valid_tokens": tot_tok,
                "valid_tokens_per_s_wall": tot_tok / wall_s,
                "peak_alloc_gb": torch.cuda.max_memory_allocated() / 1e9,
                "telemetry": query_gpu_telemetry(),
            }
            e2e_trials.append(rec)
            append_jsonl(out_p, rec)
        print(f"  [TIMING_E2E_3WAY] block {b_idx}/5 done", flush=True)

    # Summarize 3-way timing
    for s_name, trials in (("head_only_frozen_3way", head_trials), ("e2e_fixed_segment_3way", e2e_trials)):
        by_b: Dict[int, Dict[str, List[float]]] = {}
        peak_by_arm: Dict[str, List[float]] = {}
        for r in trials:
            by_b.setdefault(r["block_idx"], {}).setdefault(r["arm"], []).append(r["valid_tokens_per_s_wall"])
            peak_by_arm.setdefault(r["arm"], []).append(r["peak_alloc_gb"])
        ratios_b = [statistics.median(by_b[b]["B_nvfp4_res2"]) / statistics.median(by_b[b]["A_bf16"]) for b in sorted(by_b)]
        ratios_c = [statistics.median(by_b[b]["C_mxfp8_ue8m0"]) / statistics.median(by_b[b]["A_bf16"]) for b in sorted(by_b)]
        ratios_c_over_b = [statistics.median(by_b[b]["C_mxfp8_ue8m0"]) / statistics.median(by_b[b]["B_nvfp4_res2"]) for b in sorted(by_b)]
        summ = {
            "record_type": "timing_3way_summary",
            "suite": s_name,
            "a_bf16_med_tps": statistics.median([statistics.median(by_b[b]["A_bf16"]) for b in sorted(by_b)]),
            "b_nvfp4_res2_med_tps": statistics.median([statistics.median(by_b[b]["B_nvfp4_res2"]) for b in sorted(by_b)]),
            "c_mxfp8_ue8m0_med_tps": statistics.median([statistics.median(by_b[b]["C_mxfp8_ue8m0"]) for b in sorted(by_b)]),
            "p50_ratio_nvfp4_over_bf16": statistics.median(ratios_b),
            "p50_ratio_mxfp8_over_bf16": statistics.median(ratios_c),
            "p50_ratio_mxfp8_over_nvfp4": statistics.median(ratios_c_over_b),
            "mxfp8_blocks_gt_1_0": sum(1 for x in ratios_c if x > 1.0),
            "peak_alloc_gb_by_arm": {k: round(max(v), 3) for k, v in peak_by_arm.items()},
        }
        append_jsonl(out_p, summ)
        print(f"[TIMING_SUMMARY:{s_name}] {json.dumps(summ)}", flush=True)

    # Suite 3: Forward Decode Latency & PTX/cuBLASLt Bottleneck Diagnostic (M = 1, 4, 8, 16, 128, 4096)
    W_bf = W_frozen.to(torch.bfloat16).contiguous()
    # Pre-quantize W [V, D] in row-major MXFP8 via quant_t_mxfp8(W.T) -> W_e4 [V, D]
    W_e4_rm, W_sf_rm = ext_mx.quant_t_mxfp8(W_bf.T.contiguous())
    diag_rows = []
    for M_req in (1, 4, 8, 16, 128, 4096):
        h_bf = torch.randn(M_req, D, device=dev, dtype=torch.bfloat16)
        M_pad = ((M_req + 127) // 128) * 128
        h_pad = torch.zeros(M_pad, D, device=dev, dtype=torch.bfloat16)
        h_pad[:M_req] = h_bf
        h_e4, h_sf = ext_mx.quant_t_mxfp8(h_pad.T.contiguous())
        # Warmup
        for _ in range(10):
            _ = F.linear(h_bf, W_bf)
            _ = ext_mx.mxfp8_gemm(h_e4, h_sf, W_e4_rm, W_sf_rm, 1.0, False, None, 0.0, None)
        torch.cuda.synchronize()
        iters = 100 if M_req <= 16 else 40
        ev0, ev1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        ev0.record()
        for _ in range(iters):
            _ = F.linear(h_bf, W_bf)
        ev1.record()
        torch.cuda.synchronize()
        bf16_ms = float(ev0.elapsed_time(ev1)) / iters

        ev0.record()
        for _ in range(iters):
            _ = ext_mx.mxfp8_gemm(h_e4, h_sf, W_e4_rm, W_sf_rm, 1.0, False, None, 0.0, None)
        ev1.record()
        torch.cuda.synchronize()
        lt_mxfp8_ms = float(ev0.elapsed_time(ev1)) / iters

        drow = {
            "record_type": "fwd_bottleneck_diagnostic",
            "M_req": M_req,
            "M_cublaslt_padded": M_pad,
            "bf16_flin_ms": round(bf16_ms, 4),
            "cublaslt_mxfp8_padded_ms": round(lt_mxfp8_ms, 4),
            "speedup_lt_over_bf16": round(bf16_ms / lt_mxfp8_ms, 3),
            "bf16_bw_floor_ms_1792gbs": round((V * D * 2) / 1.792e9, 4),
            "mxfp8_bw_floor_ms_1792gbs": round((V * D + V * (D // 32)) / 1.792e9, 4),
            "nvfp4_bw_floor_ms_1792gbs": round((V * (D // 2) + V * (D // 16)) / 1.792e9, 4),
        }
        diag_rows.append(drow)
        append_jsonl(out_p, drow)
    print(f"[FWD_BOTTLENECK_DIAG] {json.dumps(diag_rows)}", flush=True)


def run_stage_train64m(model_dir: str, data_dir: Path, out_dir: Path, snap_dir: Path, chunk_tok: int = 4096) -> None:
    train_dir = out_dir / "mxfp8_train"
    train_dir.mkdir(parents=True, exist_ok=True)
    snap_dir.mkdir(parents=True, exist_ok=True)
    updates_p = train_dir / "updates.jsonl"
    eval_p = train_dir / "eval.jsonl"
    run_p = train_dir / "run.json"
    for p in (updates_p, eval_p):
        if p.exists():
            p.unlink()

    dev = torch.device("cuda:0")
    real_ext = mx_ops.get_mxfp8_spike_split_ext()
    proxy = mx_ops.MXFP8InstrumentedProxy(real_ext)
    cache = mx_ops.MXFP8WeightCache(proxy)

    torch.manual_seed(20261214)
    torch.cuda.manual_seed_all(20261214)
    model, opt, _, meta = ad.build_qwen3_and_adamw(
        model_dir, dev=dev, declared_arm="bf16", expected_dw_plan=None, chunk_tok=chunk_tok, seed_pair=20261214
    )
    D, V = meta["hidden_size"], meta["vocab_size"]
    train_bin = str(data_dir / "train_fineweb_edu.u32.bin")
    plan = ad.DeterministicBatchPlan(
        train_bin, micro_batch=8, seq_len=2048, ga=8, total_updates=488, seed_pair=20261214, vocab_size=V
    )
    sched = ad.build_locked_lr_schedule(total_updates=488)
    cache.refresh(model.lm_head.weight)

    saved_eval_snaps: List[Tuple[int, str, Path]] = []

    def save_eval_snap(u: int, lbl: str) -> None:
        p = snap_dir / f"M_u{u:04d}_{lbl}_eval.pt"
        eval_state = {
            "fmt": "spike_split_qwen3_eval_bf16_weights_v1",
            "model": {k: v.detach().cpu().to(torch.bfloat16) for k, v in model.state_dict().items()},
            "successful_updates": int(u),
            "committed_valid_tokens": int(u * 131072),
            "weight_fingerprint_fp32_sha256": ad.model_weight_fingerprint(model),
        }
        torch.save(eval_state, p)
        saved_eval_snaps.append((u, lbl, p))
        print(f"[MXFP8_SNAP] u={u} ({lbl}) -> {p.name}", flush=True)

    save_eval_snap(0, "0M")
    t_start = time.perf_counter()
    model.train()
    nan_count = 0

    for u_idx in range(488):
        u_num = u_idx + 1
        lr_u = float(sched["updates"][u_idx]["lr"])
        for pg in opt.param_groups:
            pg["lr"] = lr_u
        opt.zero_grad(set_to_none=True)

        t_u0 = time.perf_counter()
        loss_sum = 0.0
        for m_i in range(8):
            xb, yb, _, _, _, _ = plan.get_microbatch(u_idx, m_i)
            xt = torch.from_numpy(xb).to(dev, non_blocking=True)
            yt = torch.from_numpy(yb).to(dev, non_blocking=True).reshape(-1)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                h_out = model.model(input_ids=xt, use_cache=False).last_hidden_state.reshape(-1, D)
            loss = mx_ops.compute_mxfp8_ue8m0_lm_head_ce(
                h_out, model.lm_head.weight, yt, cache=cache, ext_override=proxy,
                chunk_tok=chunk_tok, zero_sum_renorm=True, independent_dw_zerosum=True,
            )
            lv = float(loss.detach().item())
            if not math.isfinite(lv):
                nan_count += 1
                raise RuntimeError(f"Non-finite loss at u={u_num} m={m_i}: {lv}")
            loss_sum += lv / 8.0
            (loss / 8.0).backward()

        gn = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0).item())
        if not math.isfinite(gn):
            nan_count += 1
            raise RuntimeError(f"Non-finite grad_norm at u={u_num}: {gn}")
        opt.step()
        cache.refresh(model.lm_head.weight)
        torch.cuda.synchronize()
        dt_u = time.perf_counter() - t_u0

        append_jsonl(
            updates_p,
            {
                "update": u_num,
                "committed_valid_tokens": u_num * 131072,
                "lr": lr_u,
                "train_loss": loss_sum,
                "grad_norm": gn,
                "step_wall_s": dt_u,
                "tps_wall": 131072.0 / dt_u,
                "cum_ce_calls": proxy.total_ce_calls,
                "cum_gemm_calls": proxy.total_gemm_calls,
                "dh_native_fp32": proxy.last_dh_native_fp32,
                "dw_native_fp32": proxy.last_dw_native_fp32,
            },
        )
        if u_num == 1 or u_num % 25 == 0 or u_num in MILESTONE_UPDATES:
            print(
                f"  [MXFP8_TRAIN] u={u_num:3d}/488 ({u_num*131072/1e6:5.2f}M) "
                f"loss={loss_sum:.5f} gn={gn:.4f} tps={131072.0/dt_u:,.0f} "
                f"gemms={proxy.total_gemm_calls}",
                flush=True,
            )
        if u_num in MILESTONE_UPDATES:
            save_eval_snap(u_num, MILESTONE_UPDATES[u_num])

    wall_total = time.perf_counter() - t_start
    run_meta = {
        "protocol": "NS-Tau-P415-G4-v0.5-Infer1Plus6-And-UE8M0Train",
        "arm": "mxfp8_ue8m0_spike_split",
        "device_name": torch.cuda.get_device_name(0),
        "successful_updates": 488,
        "committed_valid_tokens": 488 * 131072,
        "wall_s": round(wall_total, 2),
        "mean_tps": round((488 * 131072) / wall_total, 1),
        "total_ce_calls": proxy.total_ce_calls,
        "total_mxfp8_gemm_calls": proxy.total_gemm_calls,
        "dh_gemm_calls": proxy.dh_gemm_calls,
        "dw_gemm_calls": proxy.dw_gemm_calls,
        "dh_native_fp32": proxy.last_dh_native_fp32,
        "dw_native_fp32": proxy.last_dw_native_fp32,
        "nan_or_skip_count": nan_count,
        "batch_plan_sha256": plan.plan_sha256,
        "lr_schedule_sha256": sched["schedule_sha256"],
        "final_weight_fingerprint_sha256": ad.model_weight_fingerprint(model),
    }
    run_p.write_text(json.dumps(run_meta, indent=2) + "\n", encoding="utf-8")
    print(f"[MXFP8_TRAIN_DONE] {json.dumps(run_meta)}", flush=True)

    # Free training state before pure-BF16 5-domain evaluation
    del model, opt, cache
    torch.cuda.empty_cache()

    for u, lbl, snap_p in saved_eval_snaps:
        cmd = [
            sys.executable, "-u", str(REPO_ROOT / "scripts" / "run_eval_bf16.py"),
            "--model-dir", model_dir,
            "--data-dir", str(data_dir),
            "--ckpt", str(snap_p),
            "--out-jsonl", str(eval_p),
            "--blind-arm-id", "M",
            "--evaluator-pseudonym", "g4_card_1",
            "--milestone-label", lbl,
        ]
        print(f"=== EVAL MXFP8 {lbl} (u={u}) ===", flush=True)
        subprocess.check_call(cmd)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=["p1", "timing", "train64m", "all"])
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--snap-dir", default="./v05_mxfp8_snaps")
    ap.add_argument("--chunk-tok", type=int, default=4096)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    data_dir = Path(args.data_dir)
    train_bin = str(data_dir / "train_fineweb_edu.u32.bin")

    if args.stage in ("p1", "all"):
        run_stage_p1(args.model_dir, train_bin, out_dir, chunk_tok=args.chunk_tok)
    if args.stage in ("timing", "all"):
        run_stage_timing(args.model_dir, train_bin, out_dir, chunk_tok=args.chunk_tok)
    if args.stage in ("train64m", "all"):
        run_stage_train64m(args.model_dir, data_dir, out_dir, Path(args.snap_dir), chunk_tok=args.chunk_tok)


if __name__ == "__main__":
    main()
