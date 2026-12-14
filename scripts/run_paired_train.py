#!/usr/bin/env python3
"""
Controlled Single-Arm Paired Trainer for Qwen/Qwen3-0.6B-Base (Spec v0.3-Public-Qwen3).

Runs ONE blind arm (`X` or `Y`) on a single dedicated Blackwell G4 GPU:
- Restores from pinned public `Qwen/Qwen3-0.6B-Base` (`state_mode = weight_restart_fresh_opt`)
  or resumes seamlessly from a committed milestone full-state snapshot (`u0061_8M.pt`).
- Uses FP32 master weights + BF16 autocast trunk + `torch.optim.AdamW(fused=True)` identically
  on both arms, differing ONLY in the LM-Head VJP (`bf16` vs `nvfp4_spike_split`, `direct_grad_accum=False`).
- Milestones (`131,072` valid tokens/update, `mb=8, T=2048, GA=8`):
    * `0M` : `0` updates (`0` tok)
    * `8M` : `61` updates (`7,995,392` tok) — pilot go/no-go gate
    * `16M`: `122` updates (`15,990,784` tok)
    * `32M`: `244` updates (`31,981,568` tok)
    * `64M`: `488` updates (`63,963,136` tok) — primary endpoint inside 60-minute cap
- Immediately aborts on any NaN/Inf, DispatchContractViolation, stale cache, or time cap,
  preserving the last committed snapshot and failure record.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
import traceback
from pathlib import Path
from typing import List

import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from spike_split_lmhead import adapter as ad

MILESTONE_UPDATES = {0: "0M", 61: "8M", 122: "16M", 244: "32M", 488: "64M"}


def append_jsonl(path: Path, row: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")


def save_milestone_snapshot(
    snap_dir: Path,
    *,
    blind_arm_id: str,
    model: torch.nn.Module,
    opt: torch.optim.AdamW,
    adapter: ad.PairedQwen3HeadAdapter,
    successful_updates: int,
    committed_valid_tokens: int,
    cursor_update_idx: int,
    snap_index_path: Path,
    milestone_label: str,
) -> Path:
    snap_dir.mkdir(parents=True, exist_ok=True)
    state = ad.capture_full_state(
        model,
        opt,
        adapter,
        successful_updates=successful_updates,
        committed_valid_tokens=committed_valid_tokens,
        cursor_update_idx=cursor_update_idx,
        extra={"blind_arm_id": blind_arm_id, "milestone_label": milestone_label},
    )
    out_p = snap_dir / f"{blind_arm_id}_u{successful_updates:04d}_{milestone_label}.pt"
    tmp_p = out_p.with_suffix(".pt.tmp")
    torch.save(state, tmp_p)
    os.replace(tmp_p, out_p)
    sha = ad.sha256_file(out_p)
    w_fp = ad.model_weight_fingerprint(model)

    # Compact exact BF16-cast eval payload (exact same weights evaluated by run_eval_bf16.py: ~1.19 GB!)
    eval_state = {
        "fmt": "spike_split_qwen3_eval_bf16_weights_v1",
        "model": {k: v.to(torch.bfloat16) for k, v in state["model"].items()},
        "successful_updates": int(successful_updates),
        "committed_valid_tokens": int(committed_valid_tokens),
        "weight_fingerprint_fp32_sha256": w_fp,
        "full_snapshot_sha256": sha,
    }
    eval_p = snap_dir / f"{blind_arm_id}_u{successful_updates:04d}_{milestone_label}_eval.pt"
    eval_tmp = eval_p.with_suffix(".pt.tmp")
    torch.save(eval_state, eval_tmp)
    os.replace(eval_tmp, eval_p)
    eval_sha = ad.sha256_file(eval_p)

    append_jsonl(
        snap_index_path,
        {
            "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "blind_arm_id": blind_arm_id,
            "milestone_label": milestone_label,
            "successful_updates": int(successful_updates),
            "committed_valid_tokens": int(committed_valid_tokens),
            "cursor_update_idx": int(cursor_update_idx),
            "snapshot_file": out_p.name,
            "snapshot_sha256": sha,
            "eval_snapshot_file": eval_p.name,
            "eval_snapshot_sha256": eval_sha,
            "weight_fingerprint_sha256": w_fp,
            "cache_version": int(adapter.cache_version),
            "has_full_optimizer_state": True,
            "has_cpu_and_cuda_rng": True,
        },
    )
    print(
        f"[SNAPSHOT_SAVED] arm={blind_arm_id} mark={milestone_label} "
        f"u={successful_updates} tok={committed_valid_tokens} eval_sha={eval_sha[:12]}",
        flush=True,
    )
    return out_p


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--train-bin", required=True)
    ap.add_argument("--lr-schedule", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--snap-dir", required=True)
    ap.add_argument("--pair-id", required=True)
    ap.add_argument("--blind-arm-id", required=True, choices=["X", "Y"])
    ap.add_argument("--declared-arm", required=True, choices=["bf16", "nvfp4_spike_split"])
    ap.add_argument("--expected-dw-plan", default="none")
    ap.add_argument("--expected-dh-plan", default="none")
    ap.add_argument("--attempt-id", required=True)
    ap.add_argument("--manifest-sha256", required=True)
    ap.add_argument("--device-pseudonym", required=True)
    ap.add_argument("--seed-pair", type=int, default=20261214)
    ap.add_argument("--micro-batch", type=int, default=8)
    ap.add_argument("--seq-len", type=int, default=2048)
    ap.add_argument("--ga", type=int, default=8)
    ap.add_argument("--chunk-tok", type=int, default=4096)
    ap.add_argument("--target-updates", type=int, default=488)
    ap.add_argument("--resume-snapshot", default="")
    ap.add_argument("--max-minutes", type=float, default=60.0)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    snap_dir = Path(args.snap_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    snap_dir.mkdir(parents=True, exist_ok=True)

    run_json_p = out_dir / "run.json"
    micros_p = out_dir / "micros.jsonl"
    updates_p = out_dir / "updates.jsonl"
    snap_idx_p = out_dir / "snapshot_index.jsonl"
    ledger_p = out_dir / "attempt_ledger.jsonl"

    dev = torch.device("cuda:0")
    sched = json.loads(Path(args.lr_schedule).read_text(encoding="utf-8"))
    exp_dwp = None if args.declared_arm == "bf16" else args.expected_dw_plan
    exp_dhp = None if (args.declared_arm == "bf16" or args.expected_dh_plan == "none") else args.expected_dh_plan

    torch.manual_seed(args.seed_pair)
    torch.cuda.manual_seed_all(args.seed_pair)
    model, opt, adapter, meta = ad.build_qwen3_and_adamw(
        args.model_dir,
        dev=dev,
        declared_arm=args.declared_arm,
        expected_dw_plan=exp_dwp,
        expected_dh_plan=exp_dhp,
        residual_w_stage2=True,
        chunk_tok=args.chunk_tok,
        seed_pair=args.seed_pair,
        peak_lr=float(sched["peak_lr"]),
        weight_decay=float(sched["weight_decay"]),
    )
    V = meta["vocab_size"]
    D = meta["hidden_size"]

    plan = ad.DeterministicBatchPlan(
        args.train_bin,
        micro_batch=args.micro_batch,
        seq_len=args.seq_len,
        ga=args.ga,
        total_updates=488,
        seed_pair=args.seed_pair,
        vocab_size=V,
    )

    start_utc = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    t_mono_start = time.monotonic()

    successful_updates = 0
    committed_valid_tokens = 0
    cursor_update_idx = 0
    attempted_steps = 0
    completed_microbatches = 0

    if args.resume_snapshot:
        st = torch.load(args.resume_snapshot, map_location="cpu", weights_only=False)
        restored = ad.restore_full_state(st, model, opt, adapter, dev)
        successful_updates = restored["successful_updates"]
        committed_valid_tokens = restored["committed_valid_tokens"]
        cursor_update_idx = restored["cursor_update_idx"]
        print(
            f"[RESUMED] arm={args.blind_arm_id} from={Path(args.resume_snapshot).name} "
            f"u={successful_updates} tok={committed_valid_tokens} sr_cnt={adapter.sr_counter}",
            flush=True,
        )
    else:
        save_milestone_snapshot(
            snap_dir,
            blind_arm_id=args.blind_arm_id,
            model=model,
            opt=opt,
            adapter=adapter,
            successful_updates=0,
            committed_valid_tokens=0,
            cursor_update_idx=0,
            snap_index_path=snap_idx_p,
            milestone_label="0M",
        )

    append_jsonl(
        ledger_p,
        {
            "utc": start_utc,
            "event": "attempt_start",
            "pair_id": args.pair_id,
            "blind_arm_id": args.blind_arm_id,
            "attempt_id": args.attempt_id,
            "device_pseudonym": args.device_pseudonym,
            "resume_snapshot": Path(args.resume_snapshot).name if args.resume_snapshot else None,
            "start_successful_updates": successful_updates,
            "target_updates": args.target_updates,
            "max_minutes": args.max_minutes,
        },
    )

    model.train()
    exit_code = 0
    exit_reason = "completed_target_updates"
    last_good_snap_name = f"{args.blind_arm_id}_u{successful_updates:04d}_{MILESTONE_UPDATES.get(successful_updates, 'init')}.pt"

    try:
        while successful_updates < args.target_updates:
            elap_min = (time.monotonic() - t_mono_start) / 60.0
            if args.max_minutes > 0 and elap_min >= args.max_minutes:
                exit_reason = f"time_cap_reached_{args.max_minutes}m_at_u{successful_updates}"
                break

            u_idx = cursor_update_idx
            attempted_steps += 1
            next_u_num = successful_updates + 1
            ent = sched["updates"][u_idx]
            assert int(ent["update"]) == next_u_num, f"Schedule misalignment: {ent['update']} != {next_u_num}"

            lr_cur = float(ent["lr"])
            ad.set_adamw_lr(opt, lr_cur)
            opt.zero_grad(set_to_none=True)

            tok_before = committed_valid_tokens
            cursor_before = cursor_update_idx

            ev0, ev1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            t_u0 = time.monotonic()
            ev0.record()

            adapter.begin_update(args.attempt_id, next_u_num)
            ce_num_sum = 0.0
            valid_tok_update = 0
            micro_digests: List[str] = []

            for m_i in range(args.ga):
                x_np, y_np, val_np, _, _, dig = plan.get_microbatch(u_idx, m_i)
                v_tok = int(val_np.sum())
                if v_tok != args.micro_batch * args.seq_len:
                    raise RuntimeError(f"Unexpected invalid target at u={u_idx} m={m_i}: valid={v_tok}")
                micro_digests.append(dig)
                x_t = torch.from_numpy(x_np).to(dev, non_blocking=True)
                y_t = torch.from_numpy(y_np).to(dev, non_blocking=True)
                adapter.set_micro_context(m_i)
                ce = adapter.forward_loss(x_t, y_t, sample_digest=dig, valid_tokens=v_tok)
                (ce / float(args.ga)).backward()
                ce_num_sum += float(ce.detach().item()) * float(v_tok)
                valid_tok_update += v_tok
                completed_microbatches += 1

            # Shared CUDA stream fence BEFORE receipt verification & optimizer.step()
            torch.cuda.synchronize()
            verified_micros = adapter.verify_and_finalize_update_receipts(expected_micros=args.ga)
            for mr in verified_micros:
                append_jsonl(micros_p, {"blind_arm_id": args.blind_arm_id, **mr})

            loss_mean = ce_num_sum / float(valid_tok_update)
            if not math.isfinite(loss_mean):
                raise RuntimeError(f"HARD_STOP_NONFINITE_LOSS: u={next_u_num} loss={loss_mean}")

            gn_pre = float(torch.nn.utils.clip_grad_norm_(model.parameters(), float(sched["grad_clip_norm"])).item())
            if not math.isfinite(gn_pre):
                raise RuntimeError(f"HARD_STOP_NONFINITE_GRAD_NORM: u={next_u_num} gn_pre={gn_pre}")
            clipped = bool(gn_pre > float(sched["grad_clip_norm"]))
            gn_post = min(gn_pre, float(sched["grad_clip_norm"]))

            opt.step()
            exp_cv = adapter.cache_version + 1
            adapter.refresh_caches()
            is_milestone = next_u_num in MILESTONE_UPDATES
            post = ad.verify_post_step_invariants(
                model, opt, adapter, expected_cache_version=exp_cv, full_finiteness=is_milestone
            )

            ev1.record()
            torch.cuda.synchronize()
            gpu_ms = float(ev0.elapsed_time(ev1))
            wall_s = time.monotonic() - t_u0

            successful_updates = next_u_num
            cursor_update_idx = cursor_before + 1
            committed_valid_tokens = tok_before + valid_tok_update

            append_jsonl(
                updates_p,
                {
                    "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                    "pair_id": args.pair_id,
                    "blind_arm_id": args.blind_arm_id,
                    "attempt_id": args.attempt_id,
                    "attempted_step": attempted_steps,
                    "successful_update": successful_updates,
                    "committed": True,
                    "cursor_before": cursor_before,
                    "cursor_after": cursor_update_idx,
                    "valid_tokens_before": tok_before,
                    "valid_tokens_after": committed_valid_tokens,
                    "update_valid_tokens": valid_tok_update,
                    "n_micros_verified": len(verified_micros),
                    "micro_sample_digests_sha256": ad.sha256_bytes("|".join(micro_digests).encode("utf-8")),
                    "loss_nll_sum": ce_num_sum,
                    "loss_denom_valid_tokens": valid_tok_update,
                    "loss_mean_nats": loss_mean,
                    "lr": lr_cur,
                    "grad_norm_pre_clip": gn_pre,
                    "grad_norm_post_clip": gn_post,
                    "clipped": clipped,
                    "nan_or_skip": False,
                    "cache_version": post["cache_version"],
                    "adam_step_count": post["adam_step_count"],
                    "full_finiteness_checked": post["full_finiteness_checked"],
                    "param_probes": post["probes"],
                    "elapsed_wall_s": round(wall_s, 4),
                    "elapsed_gpu_ms": round(gpu_ms, 2),
                },
            )

            if successful_updates == 1 or successful_updates % 10 == 0 or is_milestone or successful_updates == args.target_updates:
                print(
                    f"[{args.blind_arm_id}] u={successful_updates:3d}/{args.target_updates} "
                    f"tok={committed_valid_tokens/1e6:5.2f}M loss={loss_mean:.5f} "
                    f"gn={gn_pre:.3f} lr={lr_cur:.2e} tps={valid_tok_update/max(1e-6,wall_s):,.0f}",
                    flush=True,
                )

            if is_milestone:
                snap_p = save_milestone_snapshot(
                    snap_dir,
                    blind_arm_id=args.blind_arm_id,
                    model=model,
                    opt=opt,
                    adapter=adapter,
                    successful_updates=successful_updates,
                    committed_valid_tokens=committed_valid_tokens,
                    cursor_update_idx=cursor_update_idx,
                    snap_index_path=snap_idx_p,
                    milestone_label=MILESTONE_UPDATES[successful_updates],
                )
                last_good_snap_name = snap_p.name

    except BaseException as ex:
        exit_code = 1
        exit_reason = f"HARD_STOP:{type(ex).__name__}:{str(ex)}"
        print(f"[{args.blind_arm_id}][HARD_STOP] {exit_reason}\n{traceback.format_exc()}", flush=True)
        if isinstance(ex, ad.DispatchContractViolation) and ex.receipt:
            append_jsonl(micros_p, {"blind_arm_id": args.blind_arm_id, "failed_receipt": True, **ex.receipt})
        append_jsonl(
            updates_p,
            {
                "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                "pair_id": args.pair_id,
                "blind_arm_id": args.blind_arm_id,
                "attempt_id": args.attempt_id,
                "attempted_step": attempted_steps,
                "successful_update": successful_updates,
                "committed": False,
                "rollback_to_cursor": cursor_update_idx,
                "rollback_to_valid_tokens": committed_valid_tokens,
                "nan_or_skip": True,
                "failure_reason": exit_reason,
            },
        )
        append_jsonl(
            ledger_p,
            {
                "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                "event": "hard_stop",
                "blind_arm_id": args.blind_arm_id,
                "attempt_id": args.attempt_id,
                "successful_updates": successful_updates,
                "committed_valid_tokens": committed_valid_tokens,
                "last_committed_snapshot": last_good_snap_name,
                "reason": exit_reason,
            },
        )

    end_utc = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    run_meta = {
        "protocol": "NS-Tau-P415-G4-v0.3.1-Public-Qwen3-SingleG4",
        "pair_id": args.pair_id,
        "blind_arm_id": args.blind_arm_id,
        "attempt_id": args.attempt_id,
        "manifest_sha256": args.manifest_sha256,
        "state_mode": "weight_restart_fresh_opt",
        "seed_pair": args.seed_pair,
        "primary_metric": "nats_per_token",
        "device_pseudonym": args.device_pseudonym,
        "device_name": torch.cuda.get_device_name(0),
        "torch_version": torch.__version__,
        "torch_cuda_version": torch.version.cuda,
        "shape": {
            "micro_batch": args.micro_batch,
            "seq_len": args.seq_len,
            "N": args.micro_batch * args.seq_len,
            "D": D,
            "V": V,
            "chunk_tok": args.chunk_tok,
            "GA": args.ga,
        },
        "sampler_plan_sha256": plan.plan_sha256,
        "schedule_sha256": sched["schedule_sha256"],
        "c0_weight_fingerprint_sha256": meta["weight_fingerprint_sha256"],
        "start_utc": start_utc,
        "end_utc": end_utc,
        "elapsed_total_s": round(time.monotonic() - t_mono_start, 3),
        "attempted_steps": attempted_steps,
        "completed_microbatches": completed_microbatches,
        "successful_updates": successful_updates,
        "committed_valid_tokens": committed_valid_tokens,
        "target_updates": args.target_updates,
        "max_minutes": args.max_minutes,
        "exit_code": exit_code,
        "exit_reason": exit_reason,
        "last_committed_snapshot": last_good_snap_name,
    }
    run_json_p.write_text(json.dumps(run_meta, indent=2) + "\n", encoding="utf-8")
    append_jsonl(
        ledger_p,
        {
            "utc": end_utc,
            "event": "attempt_end",
            "blind_arm_id": args.blind_arm_id,
            "attempt_id": args.attempt_id,
            "exit_code": exit_code,
            "exit_reason": exit_reason,
            "successful_updates": successful_updates,
            "committed_valid_tokens": committed_valid_tokens,
        },
    )
    print(f"[TRAIN_EXIT] arm={args.blind_arm_id} rc={exit_code} u={successful_updates} tok={committed_valid_tokens} reason={exit_reason}", flush=True)
    if exit_code != 0:
        sys.exit(exit_code)


if __name__ == "__main__":
    main()
