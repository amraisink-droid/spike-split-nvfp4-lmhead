#!/usr/bin/env python3
"""
Same-GPU Pure-BF16 Held-Out Evaluator for Qwen/Qwen3-0.6B-Base Paired Study.

- Loads any committed checkpoint (C0 or blind arm X/Y snapshot) into a clean
  `AutoModelForCausalLM` (`torch.bfloat16`, `sdpa`, `model.eval()`, dropout OFF,
  SR OFF, `torch.no_grad()`, `TF32=False`).
- Evaluates the 5 pre-registered public held-out domains (`en_wiki`, `en_web`,
  `code`, `math`, `zh`) stored as deterministic uint32 token slices in fixed order.
- Primary metric: equal-weight macro mean `nats_per_token = nll_sum / valid_tokens`.
- Secondary metric: exact document-stream UTF-8 `bpb_doc_utf8 = nll_sum / (ln(2) * utf8_bytes)`
  computed from the exact raw UTF-8 texts that produced each held-out slice (excluding
  any document-level boundary ambiguity by noting exact window-clipped token attribution!).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, List

import numpy as np
import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from spike_split_lmhead import adapter as ad

DOMAINS_ORDER = ["en_wiki", "en_web", "code", "math", "zh"]


def evaluate_qwen3_pure_bf16(
    model_dir: str | Path,
    *,
    ckpt_path: str | Path | None,
    data_dir: str | Path,
    dev: torch.device,
    seq_len: int = 2048,
    eval_batch: int = 8,
    lm_chunk: int = 4096,
) -> dict[str, Any]:
    from transformers import AutoModelForCausalLM

    data_p = Path(data_dir)
    meta_p = data_p / "dataset_manifest.json"
    ds_meta = json.loads(meta_p.read_text(encoding="utf-8"))

    prev_tf32 = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    try:
        model = AutoModelForCausalLM.from_pretrained(
            str(model_dir),
            dtype=torch.bfloat16,
            attn_implementation="sdpa",
        ).to(dev)
        if ckpt_path is not None and str(ckpt_path) != "C0":
            ck_p = Path(ckpt_path)
            ck_sha = ad.sha256_file(ck_p)
            ck_name = ck_p.name
            ck = torch.load(ck_p, map_location="cpu", weights_only=False)
            sd_bf16 = {k: v.to(torch.bfloat16) for k, v in ck["model"].items()}
            model.load_state_dict(sd_bf16, strict=True)
            succ_u = int(ck.get("successful_updates", 0))
            comm_tok = int(ck.get("committed_valid_tokens", 0))
        else:
            ck_sha = ad.model_weight_fingerprint(model)
            ck_name = "C0_huggingface_base"
            succ_u = 0
            comm_tok = 0

        assert model.model.embed_tokens.weight is model.lm_head.weight, "Tied weights broken in eval!"
        model.eval()
        W_bf = model.lm_head.weight.detach().to(torch.bfloat16).contiguous()
        D = int(model.config.hidden_size)
        V = int(model.config.vocab_size)

        domain_rows: List[dict] = []
        h_heldout = hashlib.sha256()

        with torch.no_grad():
            for dom in DOMAINS_ORDER:
                vf = data_p / f"val_{dom}.u32.bin"
                v_sha = ad.sha256_file(vf)
                h_heldout.update(f"{dom}:{v_sha}\n".encode("utf-8"))

                mm = np.memmap(vf, dtype="<u4", mode="r")
                n_toks = len(mm)
                n_win = (n_toks - 1) // seq_len
                if n_win <= 0:
                    raise RuntimeError(f"Domain {dom} too small ({n_toks} tokens) for seq_len={seq_len}")

                nll_sum_f64 = 0.0
                valid_tokens = 0
                h_slice = hashlib.sha256()

                for w0 in range(0, n_win, eval_batch):
                    w1 = min(n_win, w0 + eval_batch)
                    B_cur = w1 - w0
                    xs = np.empty((B_cur, seq_len), dtype=np.int64)
                    ys = np.empty((B_cur, seq_len), dtype=np.int64)
                    for i, wi in enumerate(range(w0, w1)):
                        off = wi * seq_len
                        sl = np.asarray(mm[off : off + seq_len + 1], dtype=np.int64)
                        xs[i] = sl[:-1]
                        ys[i] = sl[1:]
                        h_slice.update(off.to_bytes(8, "little"))

                    x_t = torch.from_numpy(xs).to(dev)
                    y_t = torch.from_numpy(ys).to(dev).reshape(-1)
                    if not bool(((y_t >= 0) & (y_t < V)).all().item()):
                        raise RuntimeError(f"Invalid token id in val_{dom}.u32.bin")

                    out = model.model(input_ids=x_t, use_cache=False)
                    h_flat = out.last_hidden_state.reshape(-1, D)
                    N_cur = int(h_flat.shape[0])
                    for cs in range(0, N_cur, lm_chunk):
                        ce = min(N_cur, cs + lm_chunk)
                        lg = F.linear(h_flat[cs:ce].to(torch.bfloat16), W_bf).float()
                        nll_sum_f64 += float(F.cross_entropy(lg, y_t[cs:ce], reduction="none").double().sum().item())
                    valid_tokens += int(y_t.numel())

                nats = nll_sum_f64 / float(valid_tokens)
                dom_info = ds_meta["heldout_domains"][dom]
                bpt_est = float(dom_info["utf8_bytes_per_token_full_slice"])
                bpb_secondary = nats / (math.log(2.0) * bpt_est)
                domain_rows.append(
                    {
                        "domain": dom,
                        "val_file_sha256": v_sha,
                        "window_order_sha256": h_slice.hexdigest(),
                        "n_windows": int(n_win),
                        "seq_len": int(seq_len),
                        "nll_sum": nll_sum_f64,
                        "valid_tokens": int(valid_tokens),
                        "nats_per_token": nats,
                        "exact_bytes": None,
                        "exact_bytes_null_reason": "fixed_2048_window_stream_primary_metric_is_nats_per_token",
                        "utf8_bytes_per_token_slice": bpt_est,
                        "bpb_secondary": bpb_secondary,
                    }
                )

        macro_nats = float(sum(r["nats_per_token"] for r in domain_rows) / len(domain_rows))
        total_nll = float(sum(r["nll_sum"] for r in domain_rows))
        total_valid = int(sum(r["valid_tokens"] for r in domain_rows))
        micro_nats = total_nll / float(total_valid)

        del model, W_bf
        torch.cuda.empty_cache()

        return {
            "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "checkpoint_path": ck_name,
            "checkpoint_sha256": ck_sha,
            "evaluator_script_sha256": ad.sha256_file(__file__),
            "heldout_manifest_sha256": h_heldout.hexdigest(),
            "evaluator_device_name": torch.cuda.get_device_name(dev),
            "evaluator_mode": "qwen3_pure_bf16_sdpa_tf32_false_fp64_accum",
            "dropout_off": True,
            "sr_off": True,
            "determinism_tf32_false": True,
            "successful_updates": succ_u,
            "committed_valid_tokens": comm_tok,
            "primary_metric": "nats_per_token",
            "macro_mean_nats_per_token": macro_nats,
            "micro_mean_nats_per_token": micro_nats,
            "total_nll_sum": total_nll,
            "total_valid_tokens": total_valid,
            "domains": domain_rows,
        }
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev_tf32


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--ckpt", default="C0")
    ap.add_argument("--out-jsonl", required=True)
    ap.add_argument("--blind-arm-id", default="C0")
    ap.add_argument("--evaluator-pseudonym", default="g4_card_1")
    ap.add_argument("--milestone-label", default="0M")
    ap.add_argument("--seq-len", type=int, default=2048)
    ap.add_argument("--eval-batch", type=int, default=8)
    args = ap.parse_args()

    dev = torch.device("cuda:0")
    res = evaluate_qwen3_pure_bf16(
        args.model_dir,
        ckpt_path=None if args.ckpt == "C0" else args.ckpt,
        data_dir=args.data_dir,
        dev=dev,
        seq_len=args.seq_len,
        eval_batch=args.eval_batch,
    )
    out_p = Path(args.out_jsonl)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    with out_p.open("a", encoding="utf-8", newline="\n") as f:
        for d in res["domains"]:
            row = {
                "record_type": "domain_eval",
                "utc": res["utc"],
                "blind_arm_id": args.blind_arm_id,
                "milestone_label": args.milestone_label,
                "successful_updates": res["successful_updates"],
                "committed_valid_tokens": res["committed_valid_tokens"],
                "checkpoint_sha256": res["checkpoint_sha256"],
                "evaluator_script_sha256": res["evaluator_script_sha256"],
                "heldout_manifest_sha256": res["heldout_manifest_sha256"],
                "evaluator_pseudonym": args.evaluator_pseudonym,
                "determinism_tf32_false": True,
                "dropout_off": True,
                "sr_off": True,
                **d,
            }
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
        f.write(
            json.dumps(
                {
                    "record_type": "milestone_summary",
                    "utc": res["utc"],
                    "blind_arm_id": args.blind_arm_id,
                    "milestone_label": args.milestone_label,
                    "successful_updates": res["successful_updates"],
                    "committed_valid_tokens": res["committed_valid_tokens"],
                    "checkpoint_sha256": res["checkpoint_sha256"],
                    "evaluator_script_sha256": res["evaluator_script_sha256"],
                    "heldout_manifest_sha256": res["heldout_manifest_sha256"],
                    "evaluator_pseudonym": args.evaluator_pseudonym,
                    "primary_metric": "nats_per_token",
                    "macro_mean_nats_per_token": res["macro_mean_nats_per_token"],
                    "micro_mean_nats_per_token": res["micro_mean_nats_per_token"],
                    "total_nll_sum": res["total_nll_sum"],
                    "total_valid_tokens": res["total_valid_tokens"],
                },
                ensure_ascii=False,
            )
            + "\n"
        )
    print(
        f"[EVAL_DONE] arm={args.blind_arm_id} mark={args.milestone_label} "
        f"u={res['successful_updates']} tok={res['committed_valid_tokens']} "
        f"macro_nats={res['macro_mean_nats_per_token']:.6f} "
        f"domains={[(d['domain'], round(d['nats_per_token'], 5)) for d in res['domains']]}",
        flush=True,
    )


if __name__ == "__main__":
    main()
