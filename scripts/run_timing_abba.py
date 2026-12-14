#!/usr/bin/env python3
"""
Same-Card Interleaved ABBA/BAAB Timing Harness for Qwen/Qwen3-0.6B-Base (Spec §6).

Measures TWO strictly separated timing objects on the SAME physical Blackwell GPU:
  1. `head_only_frozen`: Identical frozen C0 (H [16384, 1024], W [151936, 1024], targets)
     full head forward+backward across 5 blocks (odd=ABBA, even=BAAB).
  2. `e2e_fixed_segment`: Restores identical C0 + fresh AdamW + RNG + cache before EVERY
     letter (A or B), then executes `K=2` full updates (trunk -> head -> backward -> fence
     -> clip -> AdamW.step -> cache refresh -> fence) over identical locked CPU token plan.
"""
from __future__ import annotations

import argparse
import json
import statistics
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from spike_split_lmhead import adapter as ad
from spike_split_lmhead import ops as ss_ops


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


def block_order(block_idx: int) -> List[str]:
    return ["A", "B", "B", "A"] if (block_idx % 2 == 1) else ["B", "A", "A", "B"]


def summarize_paired_blocks(rows: List[dict], suite_name: str, card_pseudonym: str) -> dict[str, Any]:
    by_blk: Dict[int, Dict[str, List[float]]] = {}
    for r in rows:
        if r.get("suite") != suite_name or r.get("is_warmup"):
            continue
        b = int(r["block_idx"])
        by_blk.setdefault(b, {"A": [], "B": []})[r["arm_letter"]].append(float(r["valid_tokens_per_s_wall"]))
    block_ratios = []
    for b in sorted(by_blk):
        a_vals = by_blk[b]["A"]
        b_vals = by_blk[b]["B"]
        if len(a_vals) == 2 and len(b_vals) == 2:
            a_med = statistics.median(a_vals)
            b_med = statistics.median(b_vals)
            block_ratios.append({"block_idx": b, "a_med_tps": a_med, "b_med_tps": b_med, "ratio_b_over_a": b_med / a_med})
    ratios = [x["ratio_b_over_a"] for x in block_ratios]
    p50 = statistics.median(ratios) if ratios else None
    n_gt_1 = sum(1 for r in ratios if r > 1.0)
    return {
        "record_type": "timing_card_summary",
        "suite": suite_name,
        "card_pseudonym": card_pseudonym,
        "n_complete_blocks": len(block_ratios),
        "block_ratios": block_ratios,
        "p50_ratio_b_over_a": p50,
        "min_ratio_b_over_a": min(ratios) if ratios else None,
        "max_ratio_b_over_a": max(ratios) if ratios else None,
        "blocks_gt_1_0": n_gt_1,
        "speed_gate_ge_1_05_and_4of5": bool(
            len(block_ratios) >= 5 and p50 is not None and p50 >= 1.05 and n_gt_1 >= 4
        ),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--train-bin", required=True)
    ap.add_argument("--out-jsonl", required=True)
    ap.add_argument("--card-pseudonym", required=True)
    ap.add_argument("--seed-pair", type=int, default=20261214)
    ap.add_argument("--n-blocks", type=int, default=5)
    ap.add_argument("--head-iters", type=int, default=8)
    ap.add_argument("--e2e-updates", type=int, default=2)
    ap.add_argument("--micro-batch", type=int, default=8)
    ap.add_argument("--seq-len", type=int, default=2048)
    ap.add_argument("--ga", type=int, default=8)
    ap.add_argument("--chunk-tok", type=int, default=4096)
    args = ap.parse_args()

    out_p = Path(args.out_jsonl)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    dev = torch.device("cuda:0")

    t_cold0 = time.perf_counter()
    ext = ss_ops.get_spike_split_ext()
    cold_ext_s = time.perf_counter() - t_cold0

    torch.manual_seed(args.seed_pair)
    torch.cuda.manual_seed_all(args.seed_pair)
    model, opt, adapter_a, meta = ad.build_qwen3_and_adamw(
        args.model_dir, dev=dev, declared_arm="bf16", expected_dw_plan=None,
        chunk_tok=args.chunk_tok, seed_pair=args.seed_pair,
    )
    D, V = meta["hidden_size"], meta["vocab_size"]
    dw_native = bool(ext.nvfp4_plan_uses_native_fp32(V, D, args.chunk_tok))
    dh_native = bool(ext.nvfp4_plan_uses_native_fp32(args.chunk_tok, D, V))
    expected_dw_plan = "native_fp32" if dw_native else "bf16_scratch_accum_f32"
    expected_dh_plan = "native_fp32" if dh_native else "bf16_scratch_accum_f32"

    base_state = ad.capture_full_state(model, opt, adapter_a, successful_updates=0, committed_valid_tokens=0, cursor_update_idx=0)
    restore_sha = meta["weight_fingerprint_sha256"]

    plan = ad.DeterministicBatchPlan(
        args.train_bin, micro_batch=args.micro_batch, seq_len=args.seq_len,
        ga=args.ga, total_updates=max(4, args.e2e_updates + 1), seed_pair=args.seed_pair, vocab_size=V,
    )
    sched = ad.build_locked_lr_schedule(total_updates=488)
    tokens_per_micro = args.micro_batch * args.seq_len
    tokens_per_update = tokens_per_micro * args.ga

    x0_np, y0_np, _, _, _, head_dig = plan.get_microbatch(0, 0)
    x0_t = torch.from_numpy(x0_np).to(dev)
    y0_t = torch.from_numpy(y0_np).to(dev).reshape(-1)
    model.eval()
    with torch.no_grad():
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            h_frozen = model.model(input_ids=x0_t, use_cache=False).last_hidden_state.reshape(-1, D).detach().contiguous()
    W_frozen = model.lm_head.weight.detach().clone()

    e2e_batches = []
    e2e_digests = []
    for u_i in range(args.e2e_updates):
        u_list = []
        for m_i in range(args.ga):
            xb, yb, _, _, _, dig = plan.get_microbatch(u_i, m_i)
            u_list.append((torch.from_numpy(xb).pin_memory(), torch.from_numpy(yb).pin_memory(), dig))
            e2e_digests.append(dig)
        e2e_batches.append(u_list)
    e2e_workload_sha = ad.sha256_bytes("|".join(e2e_digests).encode("utf-8"))

    adapters = {
        "A": adapter_a,
        "B": ad.PairedQwen3HeadAdapter(
            model, declared_arm="nvfp4_spike_split",
            expected_dw_plan=expected_dw_plan, expected_dh_plan=expected_dh_plan,
            residual_w_stage2=True, chunk_tok=args.chunk_tok, seed_pair=args.seed_pair,
        ),
    }

    rows: List[dict] = []

    # =========================================================================
    # SUITE 1: Head-Only Frozen Full Forward+Backward (ABBA/BAAB x 5 blocks)
    # =========================================================================
    print(f"[TIMING:{args.card_pseudonym}] Suite 1 head_only_frozen warmup...", flush=True)
    for letter in ("A", "B"):
        adap = adapters[letter]
        adap.proxy.in_cache_refresh = True
        try:
            adap.head_cache.refresh(W_frozen)
        finally:
            adap.proxy.in_cache_refresh = False
        t_w0 = time.perf_counter()
        for wi in range(2):
            h_t = h_frozen.detach().clone().requires_grad_(True)
            W_t = W_frozen.detach().clone().requires_grad_(True)
            adap.begin_update(f"head_warm_{letter}", wi + 1)
            adap.set_micro_context(0, fixed_sr_override=100 + wi)
            loss = adap.actual_head_dispatch(h_t, W_t, y0_t, chunk_tok=args.chunk_tok)
            loss.backward()
            torch.cuda.synchronize()
            adap.verify_and_finalize_update_receipts(expected_micros=1)
        rows.append(
            {
                "record_type": "timing_trial",
                "suite": "head_only_frozen",
                "card_pseudonym": args.card_pseudonym,
                "block_idx": 0,
                "position_idx": 0,
                "arm_letter": letter,
                "declared_arm": adap.declared_arm,
                "is_warmup": True,
                "cold_ext_s": cold_ext_s,
                "warmup_wall_s": time.perf_counter() - t_w0,
                "restore_sha256": restore_sha,
                "workload_sha256": head_dig,
                "dw_plan": expected_dw_plan if letter == "B" else "bf16_matmul_fp32_accum",
                "uses_dw_scratch": bool(letter == "B" and expected_dw_plan != "native_fp32"),
                "telemetry": query_gpu_telemetry(),
            }
        )

    for b_idx in range(1, args.n_blocks + 1):
        order = block_order(b_idx)
        for pos, letter in enumerate(order):
            adap = adapters[letter]
            h_t = h_frozen.detach().clone().requires_grad_(True)
            W_t = W_frozen.detach().clone().requires_grad_(True)
            adap.proxy.in_cache_refresh = True
            try:
                adap.head_cache.refresh(W_t)
            finally:
                adap.proxy.in_cache_refresh = False
            # 1 untimed pre-iter
            adap.begin_update(f"head_pre_b{b_idx}_{pos}_{letter}", 0)
            adap.set_micro_context(0, fixed_sr_override=500 + b_idx * 10 + pos)
            adap.actual_head_dispatch(h_t, W_t, y0_t, chunk_tok=args.chunk_tok).backward()
            h_t.grad = None
            W_t.grad = None
            torch.cuda.synchronize()
            adap.verify_and_finalize_update_receipts(expected_micros=1)

            torch.cuda.reset_peak_memory_stats()
            ev0, ev1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            ev0.record()
            adap.begin_update(f"head_b{b_idx}_{pos}_{letter}", 1)
            for it in range(args.head_iters):
                h_t.grad = None
                W_t.grad = None
                adap.set_micro_context(it, fixed_sr_override=10000 + b_idx * 100 + pos * 20 + it)
                adap.actual_head_dispatch(h_t, W_t, y0_t, chunk_tok=args.chunk_tok).backward()
            ev1.record()
            torch.cuda.synchronize()
            wall_s = time.perf_counter() - t0
            gpu_ms = float(ev0.elapsed_time(ev1))
            recs = adap.verify_and_finalize_update_receipts(expected_micros=args.head_iters)
            tot_tok = tokens_per_micro * args.head_iters
            rows.append(
                {
                    "record_type": "timing_trial",
                    "suite": "head_only_frozen",
                    "card_pseudonym": args.card_pseudonym,
                    "block_idx": b_idx,
                    "position_idx": pos,
                    "block_pattern": "".join(order),
                    "arm_letter": letter,
                    "declared_arm": adap.declared_arm,
                    "is_warmup": False,
                    "restore_sha256": restore_sha,
                    "workload_sha256": head_dig,
                    "n_iters": args.head_iters,
                    "valid_tokens": tot_tok,
                    "gpu_event_ms": gpu_ms,
                    "wall_ms": wall_s * 1000.0,
                    "ms_per_micro_gpu": gpu_ms / args.head_iters,
                    "ms_per_micro_wall": (wall_s * 1000.0) / args.head_iters,
                    "valid_tokens_per_s_wall": tot_tok / wall_s,
                    "valid_tokens_per_s_gpu": tot_tok / (gpu_ms / 1000.0),
                    "peak_alloc_gb": torch.cuda.max_memory_allocated() / 1e9,
                    "peak_reserved_gb": torch.cuda.max_memory_reserved() / 1e9,
                    "nvfp4_hits_total": sum(r["actual_nvfp4_hits"] for r in recs),
                    "bf16_hits_total": sum(r["actual_bf16_hits"] for r in recs),
                    "dw_plan": recs[0]["dw_plan"],
                    "dh_plan": recs[0]["dh_plan"],
                    "residual_w_stage2": recs[0]["residual_w_stage2"],
                    "uses_dw_scratch": bool(letter == "B" and expected_dw_plan != "native_fp32"),
                    "fallback_count": sum(1 for r in recs if r["fallback_code"] is not None),
                    "telemetry": query_gpu_telemetry(),
                }
            )
        print(
            f"  [head_only b{b_idx} {''.join(order)}] "
            + " ".join(f"{r['arm_letter']}={r['ms_per_micro_gpu']:.2f}ms" for r in rows[-4:]),
            flush=True,
        )

    del h_frozen, W_frozen
    torch.cuda.empty_cache()

    # =========================================================================
    # SUITE 2: End-to-End Fixed Segment (trunk->head->bwd->clip->AdamW->cache)
    # =========================================================================
    def run_e2e_segment(letter: str, tag: str, n_upd: int) -> dict[str, Any]:
        adap = adapters[letter]
        model.train()
        ad.restore_full_state(base_state, model, opt, adap, dev)

        torch.cuda.reset_peak_memory_stats()
        ev0, ev1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        ev0.record()

        all_recs = []
        losses = []
        for u_i in range(n_upd):
            ent = sched["updates"][u_i]
            ad.set_adamw_lr(opt, ent["lr"])
            opt.zero_grad(set_to_none=True)
            adap.begin_update(tag, u_i + 1)
            ce_sum = 0.0
            for m_i, (xb_cpu, yb_cpu, dig) in enumerate(e2e_batches[u_i]):
                adap.set_micro_context(m_i)
                x_t = xb_cpu.to(dev, non_blocking=True)
                y_t = yb_cpu.to(dev, non_blocking=True)
                ce = adap.forward_loss(x_t, y_t, sample_digest=dig, valid_tokens=tokens_per_micro)
                (ce / float(args.ga)).backward()
                ce_sum += float(ce.detach().item())
            torch.cuda.synchronize()
            recs = adap.verify_and_finalize_update_receipts(expected_micros=args.ga)
            all_recs.extend(recs)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            adap.refresh_caches()
            torch.cuda.synchronize()
            losses.append(ce_sum / float(args.ga))

        ev1.record()
        torch.cuda.synchronize()
        wall_s = time.perf_counter() - t0
        gpu_ms = float(ev0.elapsed_time(ev1))
        return {
            "wall_s": wall_s,
            "gpu_ms": gpu_ms,
            "valid_tokens": n_upd * tokens_per_update,
            "losses": losses,
            "peak_alloc_gb": torch.cuda.max_memory_allocated() / 1e9,
            "peak_reserved_gb": torch.cuda.max_memory_reserved() / 1e9,
            "nvfp4_hits_total": sum(r["actual_nvfp4_hits"] for r in all_recs),
            "bf16_hits_total": sum(r["actual_bf16_hits"] for r in all_recs),
            "dw_plan": all_recs[0]["dw_plan"],
            "dh_plan": all_recs[0]["dh_plan"],
            "residual_w_stage2": all_recs[0]["residual_w_stage2"],
            "fallback_count": sum(1 for r in all_recs if r["fallback_code"] is not None),
            "cache_version_end": adap.cache_version,
        }

    print(f"[TIMING:{args.card_pseudonym}] Suite 2 e2e_fixed_segment warmup...", flush=True)
    for letter in ("A", "B"):
        wres = run_e2e_segment(letter, f"e2e_warm_{letter}", 1)
        rows.append(
            {
                "record_type": "timing_trial",
                "suite": "e2e_fixed_segment",
                "card_pseudonym": args.card_pseudonym,
                "block_idx": 0,
                "position_idx": 0,
                "arm_letter": letter,
                "declared_arm": adapters[letter].declared_arm,
                "is_warmup": True,
                "warmup_wall_s": wres["wall_s"],
                "restore_sha256": restore_sha,
                "workload_sha256": e2e_workload_sha,
                "dw_plan": wres["dw_plan"],
                "uses_dw_scratch": bool(letter == "B" and expected_dw_plan != "native_fp32"),
                "telemetry": query_gpu_telemetry(),
            }
        )

    for b_idx in range(1, args.n_blocks + 1):
        order = block_order(b_idx)
        for pos, letter in enumerate(order):
            res = run_e2e_segment(letter, f"e2e_b{b_idx}_{pos}_{letter}", args.e2e_updates)
            rows.append(
                {
                    "record_type": "timing_trial",
                    "suite": "e2e_fixed_segment",
                    "card_pseudonym": args.card_pseudonym,
                    "block_idx": b_idx,
                    "position_idx": pos,
                    "block_pattern": "".join(order),
                    "arm_letter": letter,
                    "declared_arm": adapters[letter].declared_arm,
                    "is_warmup": False,
                    "restore_sha256": restore_sha,
                    "workload_sha256": e2e_workload_sha,
                    "n_updates": args.e2e_updates,
                    "valid_tokens": res["valid_tokens"],
                    "gpu_event_ms": res["gpu_ms"],
                    "wall_ms": res["wall_s"] * 1000.0,
                    "valid_tokens_per_s_wall": res["valid_tokens"] / res["wall_s"],
                    "valid_tokens_per_s_gpu": res["valid_tokens"] / (res["gpu_ms"] / 1000.0),
                    "losses": [round(x, 6) for x in res["losses"]],
                    "peak_alloc_gb": res["peak_alloc_gb"],
                    "peak_reserved_gb": res["peak_reserved_gb"],
                    "nvfp4_hits_total": res["nvfp4_hits_total"],
                    "bf16_hits_total": res["bf16_hits_total"],
                    "dw_plan": res["dw_plan"],
                    "uses_dw_scratch": bool(letter == "B" and expected_dw_plan != "native_fp32"),
                    "fallback_count": res["fallback_count"],
                    "cache_version_end": res["cache_version_end"],
                    "telemetry": query_gpu_telemetry(),
                }
            )
        print(
            f"  [e2e b{b_idx} {''.join(order)}] "
            + " ".join(f"{r['arm_letter']}={r['valid_tokens_per_s_wall']:,.0f}tok/s" for r in rows[-4:]),
            flush=True,
        )

    sum_head = summarize_paired_blocks(rows, "head_only_frozen", args.card_pseudonym)
    sum_e2e = summarize_paired_blocks(rows, "e2e_fixed_segment", args.card_pseudonym)
    rows.append(sum_head)
    rows.append(sum_e2e)

    with out_p.open("a", encoding="utf-8", newline="\n") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    print(
        f"[TIMING_DONE:{args.card_pseudonym}] "
        f"head_p50={sum_head['p50_ratio_b_over_a']:.4f} ({sum_head['blocks_gt_1_0']}/5) | "
        f"e2e_p50={sum_e2e['p50_ratio_b_over_a']:.4f} ({sum_e2e['blocks_gt_1_0']}/5)",
        flush=True,
    )


if __name__ == "__main__":
    main()
