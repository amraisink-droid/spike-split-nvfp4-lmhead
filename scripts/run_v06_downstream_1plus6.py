#!/usr/bin/env python3
"""
Controlled `1 + 6` Official-Aligned Downstream Benchmark Suite (`v0.6`)
(`NS-Tau-P415-G4-v0.6-Downstream-1Plus6`)

Evaluates `0_bf16_stock` + `3 PTQ` (`H_1024`) + `3 QAT-KL x 3 seeds` (`20261215, 20261216, 20261217`)
+ `2` auxiliary unrotated PTQ arms (`15` total arms) on public `Qwen/Qwen3-0.6B-Base@da87bfb608c1`:
  1. `MMLU` (5-shot, 14,042 test Qs across 57 subjects)           — Strict Pure OOD
  2. `C-Eval` (5-shot, 1,346 val Qs across 52 subjects)           — Strict Pure OOD
  3. `ARC-Challenge` (25-shot acc_norm & acc, 1,172 test Qs)      — Strict Pure OOD
  4. `GSM8K` (8-shot CoT greedy generation, 1,319 test Qs)        — Strict 0-Overlap In-Domain Test

Key statistical & engineering guarantees:
  - Log-likelihood MC tasks (`MMLU`, `C-Eval`, `ARC-Challenge`) extract frozen stock BF16 hidden
    states ONCE (`TF32=False`) and score all 15 real discrete quantized-dequantized arms on bit-identical
    hidden states.
  - `GSM8K` executes genuine independent greedy autoregressive decoding (`do_sample=False`,
    `max_new_tokens=512`, `TF32=False`) per arm via an untied `QuantizedLMHead` module (keeping
    `embed_tokens` and all 28 Transformer layers 100% stock BF16 untouched).
  - Computes exact per-question pairing vs `0_bf16_stock` (`n11, n10, n01, n00`), exact two-sided
    McNemar p-value, 10,000x deterministic paired Bootstrap 95% CI, and 3-seed `mean +/- std` for QAT-KL.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import datasets
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import run_infer_1plus6_qat_distill as t1

# Exact standard 8-shot GSM8K CoT exemplars (Wei et al. / lm-eval, 0 overlap with GSM8K test or train[2000:])
GSM8K_8SHOT_EXEMPLARS = [
    (
        "There are 15 trees in the grove. Grove workers will plant trees in the grove today. After they are done, there will be 21 trees. How many trees did the grove workers plant today?",
        "There are 15 trees originally. Then there were 21 trees after some more were planted. So there must have been 21 - 15 = 6. #### 6",
    ),
    (
        "If there are 3 cars in the parking lot and 2 more cars arrive, how many cars are in the parking lot?",
        "There are originally 3 cars. 2 more cars arrive. 3 + 2 = 5. #### 5",
    ),
    (
        "Leah had 32 chocolates and her sister had 42. If they ate 35, how many pieces do they have left in total?",
        "Originally, Leah had 32 chocolates. Her sister had 42. So in total they had 32 + 42 = 74. After eating 35, they had 74 - 35 = 39. #### 39",
    ),
    (
        "Jason had 20 lollipops. He gave Denny some lollipops. Now Jason has 12 lollipops. How many lollipops did Jason give to Denny?",
        "Jason started with 20 lollipops. Then he had 12 after giving some to Denny. So he gave Denny 20 - 12 = 8. #### 8",
    ),
    (
        "Shawn has five toys. For Christmas, he got two toys each from his mom and dad. How many toys does he have now?",
        "Shawn started with 5 toys. If he got 2 toys each from his mom and dad, then that is 4 more toys. 5 + 4 = 9. #### 9",
    ),
    (
        "There were nine computers in the server room. Five more computers were installed each day, from monday to thursday. How many computers are now in the server room?",
        "There were originally 9 computers. For each of 4 days, 5 more computers were added. So 5 * 4 = 20 computers were added. 9 + 20 is 29. #### 29",
    ),
    (
        "Michael had 58 golf balls. On tuesday, he lost 23 golf balls. On wednesday, he lost 2 more. How many golf balls did he have at the end of wednesday?",
        "Michael started with 58 golf balls. After losing 23 on tuesday, he had 58 - 23 = 35. After losing 2 more, he had 35 - 2 = 33 golf balls. #### 33",
    ),
    (
        "Olivia has $23. She bought five bagels for $3 each. How much money does she have left?",
        "Olivia had 23 dollars. 5 bagels for 3 dollars each will be 5 x 3 = 15 dollars. So she has 23 - 15 dollars left. 23 - 15 is 8. #### 8",
    ),
]


def exact_mcnemar_two_sided_p(n10: int, n01: int) -> float:
    """Exact two-sided binomial McNemar p-value on discordant pairs (n10, n01) without scipy."""
    n = int(n10) + int(n01)
    if n == 0:
        return 1.0
    k = min(int(n10), int(n01))
    # Sum_{i=0..k} C(n, i) * 0.5^n in log-space for numerical stability
    log_half_n = -float(n) * math.log(2.0)
    log_terms = [
        math.lgamma(n + 1) - math.lgamma(i + 1) - math.lgamma(n - i + 1) + log_half_n
        for i in range(k + 1)
    ]
    m = max(log_terms)
    p_one = math.exp(m) * sum(math.exp(x - m) for x in log_terms)
    return float(min(1.0, 2.0 * p_one))


def paired_stats_vs_ref(arm_ok: np.ndarray, ref_ok: np.ndarray, n_boot: int = 10000, seed: int = 20261215) -> dict[str, Any]:
    """Exact accuracy, delta, contingency counts, exact McNemar p, and 10,000x paired Bootstrap 95% CI."""
    a = np.asarray(arm_ok, dtype=np.int8)
    r = np.asarray(ref_ok, dtype=np.int8)
    assert a.shape == r.shape and a.ndim == 1
    n = int(a.shape[0])
    acc = float(a.mean())
    ref_acc = float(r.mean())
    delta = acc - ref_acc
    n11 = int(((r == 1) & (a == 1)).sum())
    n10 = int(((r == 1) & (a == 0)).sum())
    n01 = int(((r == 0) & (a == 1)).sum())
    n00 = int(((r == 0) & (a == 0)).sum())
    p_mc = exact_mcnemar_two_sided_p(n10, n01)

    diff = (a - r).astype(np.float64)
    rng = np.random.Generator(np.random.PCG64(int(seed)))
    # Vectorized chunked bootstrap for bounded RAM
    boot_means = np.empty((n_boot,), dtype=np.float64)
    chunk = 1000
    for s in range(0, n_boot, chunk):
        e = min(n_boot, s + chunk)
        idx = rng.integers(0, n, size=(e - s, n))
        boot_means[s:e] = diff[idx].mean(axis=1)
    ci_lo, ci_hi = np.percentile(boot_means, [2.5, 97.5])
    return {
        "n": n,
        "correct": int(a.sum()),
        "acc": acc,
        "acc_pct": round(acc * 100.0, 4),
        "delta_vs_bf16_pp": round(delta * 100.0, 4),
        "n11_both_right": n11,
        "n10_bf16_only_drop": n10,
        "n01_arm_only_gain": n01,
        "n00_both_wrong": n00,
        "exact_agree_rate": float((a == r).mean()),
        "mcnemar_exact_p": p_mc,
        "bootstrap_95ci_delta_pp": [round(float(ci_lo) * 100.0, 4), round(float(ci_hi) * 100.0, 4)],
    }


def normalize_num_str(s: str) -> Optional[str]:
    s = s.strip().replace(",", "").replace("$", "").replace("%", "")
    s = re.sub(r"\.$", "", s)
    if not s:
        return None
    try:
        v = float(s)
        if not math.isfinite(v):
            return None
        if abs(v - round(v)) < 1e-6:
            return str(int(round(v)))
        return f"{v:.6g}"
    except Exception:
        return None


def extract_gsm8k_answer(text: str) -> Optional[str]:
    # Stop at next Question boundary if model continued generating
    cut = re.split(r"\n+Question:", text, maxsplit=1)[0]
    m = re.search(r"####\s*(-?\$?\d[\d,\.]*)", cut)
    if m:
        return normalize_num_str(m.group(1))
    # Fallback: last number in response
    nums = re.findall(r"-?\d[\d,]*\.?\d*", cut)
    if nums:
        return normalize_num_str(nums[-1])
    return None


@torch.no_grad()
def extract_last_token_hidden_states(
    model: nn.Module,
    tok: Any,
    prompts: List[str],
    dev: torch.device,
    batch_size: int = 32,
    max_length: int = 4096,
) -> torch.Tensor:
    """Runs frozen stock BF16 trunk ONCE over `prompts` and returns exact last-token hidden states [N, D] bf16."""
    N = len(prompts)
    D = int(model.config.hidden_size)
    enc_list = [tok.encode(p, add_special_tokens=False) for p in prompts]
    enc_list = [ids[-max_length:] if len(ids) > max_length else ids for ids in enc_list]
    order = sorted(range(N), key=lambda i: len(enc_list[i]))
    pad_id = int(tok.eos_token_id)

    H_out = torch.empty((N, D), device=dev, dtype=torch.bfloat16)
    model.eval()
    for s in range(0, N, batch_size):
        e = min(N, s + batch_size)
        idxs = order[s:e]
        lens = [len(enc_list[i]) for i in idxs]
        L_max = max(lens)
        x = torch.full((len(idxs), L_max), pad_id, dtype=torch.long, device=dev)
        attn = torch.zeros((len(idxs), L_max), dtype=torch.long, device=dev)
        for bi, orig_i in enumerate(idxs):
            l_i = len(enc_list[orig_i])
            x[bi, :l_i] = torch.tensor(enc_list[orig_i], dtype=torch.long, device=dev)
            attn[bi, :l_i] = 1
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            h = model.model(input_ids=x, attention_mask=attn, use_cache=False).last_hidden_state
        last_pos = torch.tensor([l_i - 1 for l_i in lens], dtype=torch.long, device=dev)
        h_last = h[torch.arange(len(idxs), device=dev), last_pos].to(torch.bfloat16)
        idx_t = torch.tensor(idxs, dtype=torch.long, device=dev)
        H_out.index_copy_(0, idx_t, h_last)
    return H_out


@torch.no_grad()
def eval_single_token_mc_task(
    task_name: str,
    model: nn.Module,
    tok: Any,
    prompts: List[str],
    gold_idx: np.ndarray,
    choice_strs: List[str],
    W_stock_bf: torch.Tensor,
    H_mat_f32: torch.Tensor,
    arm_weights: Dict[str, Tuple[torch.Tensor, int, bool]],
    dev: torch.device,
    batch_size: int = 32,
) -> Tuple[dict[str, Any], Dict[str, np.ndarray]]:
    """Evaluates all arms on a single-token 4-choice benchmark (`MMLU`, `C-Eval`) with TF32=False."""
    choice_ids = []
    for cs in choice_strs:
        ids = tok.encode(cs, add_special_tokens=False)
        assert len(ids) == 1, f"Choice {cs!r} tokenized to multiple IDs: {ids}"
        choice_ids.append(int(ids[0]))
    cid_t = torch.tensor(choice_ids, dtype=torch.long, device=dev)

    t0 = time.perf_counter()
    H_last_bf = extract_last_token_hidden_states(model, tok, prompts, dev, batch_size=batch_size)
    H_last_f32 = H_last_bf.float()
    H_last_rot_f32 = torch.matmul(H_last_f32, H_mat_f32)
    t_trunk = time.perf_counter() - t0

    prev_tf32 = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    try:
        # Stock BF16 reference (exact F.linear(h_bf, W_stock_bf[choice_ids]))
        lg_ref = F.linear(H_last_bf, W_stock_bf.index_select(0, cid_t)).float()
        pred_ref = lg_ref.argmax(dim=-1).cpu().numpy()
        ok_ref = (pred_ref == gold_idx).astype(np.int8)

        per_arm_ok: Dict[str, np.ndarray] = {"0_bf16_stock": ok_ref}
        per_arm_stats: Dict[str, Any] = {
            "0_bf16_stock": paired_stats_vs_ref(ok_ref, ok_ref)
        }

        for a_name, (w_hat_cpu, _, uses_rot) in arm_weights.items():
            h_in = H_last_rot_f32 if uses_rot else H_last_f32
            w_sub = w_hat_cpu.index_select(0, cid_t.cpu()).to(dev)
            lg_a = F.linear(h_in, w_sub)
            pred_a = lg_a.argmax(dim=-1).cpu().numpy()
            ok_a = (pred_a == gold_idx).astype(np.int8)
            per_arm_ok[a_name] = ok_a
            per_arm_stats[a_name] = paired_stats_vs_ref(ok_a, ok_ref)
            del w_sub

        print(
            f"[{task_name}] N={len(prompts)} trunk={t_trunk:.1f}s | "
            f"bf16={per_arm_stats['0_bf16_stock']['acc_pct']:.2f}% | "
            f"ptq_mx8={per_arm_stats['ptq_ue8m0_mxfp8']['acc_pct']:.2f}% | "
            f"ptq_h8k={per_arm_stats['ptq_nvfp4_hot8k']['acc_pct']:.2f}% | "
            f"ptq_p4={per_arm_stats['ptq_nvfp4_pure']['acc_pct']:.2f}%",
            flush=True,
        )
        return per_arm_stats, per_arm_ok
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev_tf32


def load_mmlu_5shot() -> Tuple[List[str], np.ndarray]:
    ds_dev = datasets.load_dataset("cais/mmlu", "all", split="dev")
    ds_test = datasets.load_dataset("cais/mmlu", "all", split="test")
    dev_by_subj: Dict[str, List[dict]] = {}
    for row in ds_dev:
        dev_by_subj.setdefault(row["subject"], []).append(row)

    letters = ["A", "B", "C", "D"]
    def fmt_q(row: dict, with_ans: bool) -> str:
        s = f"{row['question'].strip()}\n"
        for i, c in enumerate(row["choices"]):
            s += f"{letters[i]}. {c}\n"
        s += f"Answer: {letters[int(row['answer'])]}\n\n" if with_ans else "Answer:"
        return s

    prompts: List[str] = []
    gold: List[int] = []
    for row in ds_test:
        subj = row["subject"]
        hdr = f"The following are multiple choice questions (with answers) about {subj.replace('_', ' ')}.\n\n"
        shot = "".join(fmt_q(r, True) for r in dev_by_subj[subj][:5])
        prompts.append(hdr + shot + fmt_q(row, False))
        gold.append(int(row["answer"]))
    return prompts, np.asarray(gold, dtype=np.int64)


def load_ceval_5shot() -> Tuple[List[str], np.ndarray]:
    cfgs = [c for c in datasets.get_dataset_config_names("ceval/ceval-exam") if c != "all"]
    letters = ["A", "B", "C", "D"]
    l2i = {l: i for i, l in enumerate(letters)}

    def fmt_q(row: dict, with_ans: bool) -> str:
        s = (
            f"{str(row['question']).strip()}\n"
            f"A. {row['A']}\nB. {row['B']}\nC. {row['C']}\nD. {row['D']}\n"
        )
        s += f"答案：{str(row['answer']).strip()}\n\n" if with_ans else "答案："
        return s

    prompts: List[str] = []
    gold: List[int] = []
    for cfg in sorted(cfgs):
        ds_d = datasets.load_dataset("ceval/ceval-exam", cfg, split="dev")
        ds_v = datasets.load_dataset("ceval/ceval-exam", cfg, split="val")
        hdr = f"以下是中国关于{cfg.replace('_', ' ')}考试的单项选择题，请选出其中的正确答案。\n\n"
        shot = "".join(fmt_q(r, True) for r in list(ds_d)[:5])
        for row in ds_v:
            ans = str(row["answer"]).strip().upper()
            if ans not in l2i:
                continue
            prompts.append(hdr + shot + fmt_q(row, False))
            gold.append(l2i[ans])
    return prompts, np.asarray(gold, dtype=np.int64)


@torch.no_grad()
def eval_arc_challenge_25shot(
    model: nn.Module,
    tok: Any,
    W_stock_bf: torch.Tensor,
    H_mat_f32: torch.Tensor,
    arm_weights: Dict[str, Tuple[torch.Tensor, int, bool]],
    dev: torch.device,
    batch_size: int = 16,
) -> Tuple[dict[str, Any], dict[str, Any]]:
    """Evaluates ARC-Challenge (25-shot, 1,172 test Qs) exact full-vocab completion log-likelihood
    (`acc_norm` primary + `acc` secondary) across ALL arms in a single frozen-trunk pass (`TF32=False`)."""
    ds_tr = list(datasets.load_dataset("allenai/ai2_arc", "ARC-Challenge", split="train"))
    ds_te = list(datasets.load_dataset("allenai/ai2_arc", "ARC-Challenge", split="test"))
    rng = np.random.Generator(np.random.PCG64(20261215))
    shot_idx = rng.choice(len(ds_tr), size=25, replace=False)

    def get_gold_text(row: dict) -> str:
        lbls = row["choices"]["label"]
        txts = row["choices"]["text"]
        return txts[lbls.index(row["answerKey"])]

    fewshot = "".join(
        f"Question: {ds_tr[int(i)]['question'].strip()}\nAnswer: {get_gold_text(ds_tr[int(i)]).strip()}\n\n"
        for i in shot_idx
    )

    cand_full_ids: List[List[int]] = []
    cand_start_pos: List[int] = []  # index in full_ids where completion tokens begin
    cand_q_idx: List[int] = []
    cand_c_idx: List[int] = []
    cand_byte_len: List[int] = []
    gold_idx = np.zeros((len(ds_te),), dtype=np.int64)
    n_choices_per_q = np.zeros((len(ds_te),), dtype=np.int64)

    for qi, row in enumerate(ds_te):
        lbls = row["choices"]["label"]
        txts = row["choices"]["text"]
        gold_idx[qi] = lbls.index(row["answerKey"])
        n_choices_per_q[qi] = len(txts)
        pref = fewshot + f"Question: {row['question'].strip()}\nAnswer:"
        pref_ids = tok.encode(pref, add_special_tokens=False)
        for ci, c_txt in enumerate(txts):
            comp_str = " " + c_txt.strip()
            full_ids = tok.encode(pref + comp_str, add_special_tokens=False)
            # Handle any BPE merge across boundary cleanly
            k = len(pref_ids)
            while k > 1 and full_ids[:k] != pref_ids[:k]:
                k -= 1
            if k >= len(full_ids):
                k = max(1, len(full_ids) - 1)
            cand_full_ids.append(full_ids)
            cand_start_pos.append(k)
            cand_q_idx.append(qi)
            cand_c_idx.append(ci)
            cand_byte_len.append(max(1, len(c_txt.strip().encode("utf-8"))))

    # Single frozen-trunk pass collecting ONLY the hidden states that predict completion tokens!
    t0 = time.perf_counter()
    D = int(model.config.hidden_size)
    pad_id = int(tok.eos_token_id)
    n_cands = len(cand_full_ids)
    order = sorted(range(n_cands), key=lambda i: len(cand_full_ids[i]))

    h_tok_list: List[torch.Tensor] = []
    y_tok_list: List[torch.Tensor] = []
    cand_slices: List[Tuple[int, int]] = [(0, 0)] * n_cands
    tok_cursor = 0

    model.eval()
    for s in range(0, n_cands, batch_size):
        e = min(n_cands, s + batch_size)
        idxs = order[s:e]
        lens = [len(cand_full_ids[i]) for i in idxs]
        L_max = max(lens)
        x = torch.full((len(idxs), L_max), pad_id, dtype=torch.long, device=dev)
        attn = torch.zeros((len(idxs), L_max), dtype=torch.long, device=dev)
        for bi, ci in enumerate(idxs):
            l_i = len(cand_full_ids[ci])
            x[bi, :l_i] = torch.tensor(cand_full_ids[ci], dtype=torch.long, device=dev)
            attn[bi, :l_i] = 1
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            h = model.model(input_ids=x, attention_mask=attn, use_cache=False).last_hidden_state
        for bi, ci in enumerate(idxs):
            k0 = cand_start_pos[ci]
            l_i = len(cand_full_ids[ci])
            # Hidden state at pos t predicts token at pos t+1, so slice [k0-1 : l_i-1] -> targets [k0 : l_i]
            hc = h[bi, k0 - 1 : l_i - 1].to(torch.bfloat16).contiguous()
            yc = torch.tensor(cand_full_ids[ci][k0:l_i], dtype=torch.long, device=dev)
            m = int(yc.numel())
            h_tok_list.append(hc)
            y_tok_list.append(yc)
            cand_slices[ci] = (tok_cursor, tok_cursor + m)
            tok_cursor += m

    H_tok_bf = torch.cat(h_tok_list, dim=0).contiguous()
    Y_tok = torch.cat(y_tok_list, dim=0).contiguous()
    H_tok_f32 = H_tok_bf.float()
    H_tok_rot_f32 = torch.matmul(H_tok_f32, H_mat_f32)
    t_trunk = time.perf_counter() - t0

    prev_tf32 = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    try:
        def score_arm(is_bf16: bool, w_f32: Optional[torch.Tensor], uses_rot: bool) -> Tuple[np.ndarray, np.ndarray]:
            N_t = int(Y_tok.numel())
            tok_lp = np.empty((N_t,), dtype=np.float64)
            chunk = 2048
            for st in range(0, N_t, chunk):
                en = min(N_t, st + chunk)
                if is_bf16:
                    lg = F.linear(H_tok_bf[st:en], W_stock_bf).double()
                else:
                    hin = H_tok_rot_f32[st:en] if uses_rot else H_tok_f32[st:en]
                    lg = F.linear(hin, w_f32).double()
                lse = torch.logsumexp(lg, dim=-1)
                zy = lg.gather(1, Y_tok[st:en].unsqueeze(-1)).squeeze(-1)
                tok_lp[st:en] = (zy - lse).cpu().numpy()

            # Aggregate per-question argmax for acc_norm (byte-length normalized) and raw acc
            n_q = len(ds_te)
            best_norm_val = np.full((n_q,), -1e30, dtype=np.float64)
            best_norm_idx = np.zeros((n_q,), dtype=np.int64)
            best_raw_val = np.full((n_q,), -1e30, dtype=np.float64)
            best_raw_idx = np.zeros((n_q,), dtype=np.int64)
            for ci in range(n_cands):
                s0, s1 = cand_slices[ci]
                ll = float(tok_lp[s0:s1].sum())
                ll_norm = ll / float(cand_byte_len[ci])
                qi = cand_q_idx[ci]
                c_choice = cand_c_idx[ci]
                if ll_norm > best_norm_val[qi]:
                    best_norm_val[qi] = ll_norm
                    best_norm_idx[qi] = c_choice
                if ll > best_raw_val[qi]:
                    best_raw_val[qi] = ll
                    best_raw_idx[qi] = c_choice
            return (best_norm_idx == gold_idx).astype(np.int8), (best_raw_idx == gold_idx).astype(np.int8)

        ok_norm_ref, ok_raw_ref = score_arm(True, None, False)
        norm_stats: Dict[str, Any] = {"0_bf16_stock": paired_stats_vs_ref(ok_norm_ref, ok_norm_ref)}
        raw_stats: Dict[str, Any] = {"0_bf16_stock": paired_stats_vs_ref(ok_raw_ref, ok_raw_ref)}
        norm_ok_map: Dict[str, np.ndarray] = {"0_bf16_stock": ok_norm_ref}
        raw_ok_map: Dict[str, np.ndarray] = {"0_bf16_stock": ok_raw_ref}
        for a_name, (w_cpu, _, uses_rot) in arm_weights.items():
            w_gpu = w_cpu.to(dev, non_blocking=True)
            ok_n, ok_r = score_arm(False, w_gpu, uses_rot)
            del w_gpu
            norm_stats[a_name] = paired_stats_vs_ref(ok_n, ok_norm_ref)
            raw_stats[a_name] = paired_stats_vs_ref(ok_r, ok_raw_ref)
            norm_ok_map[a_name] = ok_n
            raw_ok_map[a_name] = ok_r

        print(
            f"[ARC-Challenge] N={len(ds_te)} comp_toks={Y_tok.numel()} trunk={t_trunk:.1f}s | "
            f"acc_norm: bf16={norm_stats['0_bf16_stock']['acc_pct']:.2f}% | "
            f"ptq_mx8={norm_stats['ptq_ue8m0_mxfp8']['acc_pct']:.2f}% | "
            f"ptq_h8k={norm_stats['ptq_nvfp4_hot8k']['acc_pct']:.2f}% | "
            f"ptq_p4={norm_stats['ptq_nvfp4_pure']['acc_pct']:.2f}%",
            flush=True,
        )
        return norm_stats, raw_stats, norm_ok_map, raw_ok_map
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev_tf32


class QuantizedLMHeadModule(nn.Module):
    """Drop-in untied LM-Head wrapper using real discrete quantized-dequantized weights (exact FP32, TF32=False)."""

    def __init__(self, w_hat_f32: torch.Tensor, H_mat_f32: Optional[torch.Tensor]):
        super().__init__()
        self.w_hat_f32 = w_hat_f32
        self.H_mat_f32 = H_mat_f32

    @torch.amp.autocast("cuda", enabled=False)
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        if self.H_mat_f32 is not None:
            xf = torch.matmul(xf, self.H_mat_f32)
        return F.linear(xf, self.w_hat_f32)


@torch.no_grad()
def eval_gsm8k_8shot_greedy(
    model: nn.Module,
    tok: Any,
    H_mat_f32: torch.Tensor,
    arm_weights: Dict[str, Tuple[torch.Tensor, int, bool]],
    dev: torch.device,
    batch_size: int = 128,
    max_new_tokens: int = 512,
) -> dict[str, Any]:
    """Genuine independent autoregressive greedy generation on all 1,319 GSM8K test questions (`TF32=False`)."""
    ds_test = list(datasets.load_dataset("openai/gsm8k", "main", split="test"))
    prefix = "".join(f"Question: {q}\nAnswer: {a}\n\n" for q, a in GSM8K_8SHOT_EXEMPLARS)
    prompts = [prefix + f"Question: {row['question'].strip()}\nAnswer:" for row in ds_test]
    golds = [extract_gsm8k_answer(row["answer"]) for row in ds_test]
    assert all(g is not None for g in golds), "Failed to parse gold GSM8K answer"

    N = len(prompts)
    enc_lens = [len(tok.encode(p, add_special_tokens=False)) for p in prompts]
    order = sorted(range(N), key=lambda i: enc_lens[i])

    prev_pad_side = tok.padding_side
    prev_pad_id = tok.pad_token_id
    tok.padding_side = "left"
    tok.pad_token_id = tok.eos_token_id

    orig_lm_head = model.lm_head
    embed_sha_before = hashlib.sha256(
        model.model.embed_tokens.weight.detach().cpu().view(torch.uint8).numpy().tobytes()
    ).hexdigest()

    prev_tf32 = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    try:
        def run_one_arm(arm_name: str, lm_head_mod: nn.Module) -> Tuple[np.ndarray, List[str], float]:
            t0 = time.perf_counter()
            model.lm_head = lm_head_mod
            model.eval()
            gens = [""] * N
            for s in range(0, N, batch_size):
                e = min(N, s + batch_size)
                idxs = order[s:e]
                b_prompts = [prompts[i] for i in idxs]
                enc = tok(b_prompts, return_tensors="pt", padding=True, add_special_tokens=False)
                in_ids = enc["input_ids"].to(dev)
                in_attn = enc["attention_mask"].to(dev)
                L_in = int(in_ids.shape[1])
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    out = model.generate(
                        input_ids=in_ids,
                        attention_mask=in_attn,
                        max_new_tokens=max_new_tokens,
                        do_sample=False,
                        temperature=None,
                        top_p=None,
                        top_k=None,
                        pad_token_id=int(tok.eos_token_id),
                        eos_token_id=int(tok.eos_token_id),
                        stop_strings=["\nQuestion:", "\n\nQuestion:"],
                        tokenizer=tok,
                        use_cache=True,
                    )
                gen_ids = out[:, L_in:].cpu()
                texts = tok.batch_decode(gen_ids, skip_special_tokens=True)
                for orig_i, txt in zip(idxs, texts):
                    gens[orig_i] = txt
            ok = np.array([1 if extract_gsm8k_answer(gens[i]) == golds[i] else 0 for i in range(N)], dtype=np.int8)
            dt = time.perf_counter() - t0
            print(f"  [GSM8K:{arm_name:28s}] acc={ok.mean()*100:.2f}% ({int(ok.sum())}/{N}) wall={dt:.1f}s", flush=True)
            return ok, gens, dt

        ok_ref, gens_ref, dt_ref = run_one_arm("0_bf16_stock", orig_lm_head)
        gsm_ok_map: Dict[str, np.ndarray] = {"0_bf16_stock": ok_ref}
        gsm_stats: Dict[str, Any] = {
            "0_bf16_stock": {
                **paired_stats_vs_ref(ok_ref, ok_ref),
                "exact_gen_text_match_rate": 1.0,
                "wall_s": round(dt_ref, 2),
            }
        }
        for a_name, (w_cpu, _, uses_rot) in arm_weights.items():
            w_gpu = w_cpu.to(dev, non_blocking=True)
            mod = QuantizedLMHeadModule(w_gpu, H_mat_f32 if uses_rot else None)
            ok_a, gens_a, dt_a = run_one_arm(a_name, mod)
            del mod, w_gpu
            torch.cuda.empty_cache()
            gsm_ok_map[a_name] = ok_a
            st = paired_stats_vs_ref(ok_a, ok_ref)
            # Also measure exact character-level output trajectory agreement (first-flip divergence rate!)
            exact_txt = float(np.mean([gens_a[i].strip() == gens_ref[i].strip() for i in range(N)]))
            st["exact_gen_text_match_rate"] = round(exact_txt, 5)
            st["wall_s"] = round(dt_a, 2)
            gsm_stats[a_name] = st
        return gsm_stats, gsm_ok_map
    finally:
        model.lm_head = orig_lm_head
        tok.padding_side = prev_pad_side
        tok.pad_token_id = prev_pad_id
        torch.backends.cuda.matmul.allow_tf32 = prev_tf32
        embed_sha_after = hashlib.sha256(
            model.model.embed_tokens.weight.detach().cpu().view(torch.uint8).numpy().tobytes()
        ).hexdigest()
        assert embed_sha_before == embed_sha_after, "embed_tokens mutated during GSM8K eval!"


def aggregate_3seed_qat(per_arm_stats: Dict[str, Any], seeds: List[int]) -> Dict[str, Any]:
    """Summarizes 3-seed QAT-KL `mean +/- std` alongside deterministic stock/PTQ arms."""
    summary: Dict[str, Any] = {}
    for k in (
        "0_bf16_stock",
        "diag_ptq_unrot_ue8m0_mxfp8",
        "ptq_ue8m0_mxfp8",
        "ptq_nvfp4_hot8k",
        "diag_ptq_unrot_nvfp4_pure",
        "ptq_nvfp4_pure",
    ):
        if k in per_arm_stats:
            summary[k] = per_arm_stats[k]

    for spec in ("ue8m0_mxfp8", "nvfp4_hot8k", "nvfp4_pure"):
        rows = [per_arm_stats[f"qat_kl_{spec}_s{sd}"] for sd in seeds]
        accs = np.array([r["acc_pct"] for r in rows], dtype=np.float64)
        deltas = np.array([r["delta_vs_bf16_pp"] for r in rows], dtype=np.float64)
        summary[f"qat_kl_{spec}_3seed"] = {
            "seeds": seeds,
            "mean_acc_pct": round(float(accs.mean()), 4),
            "std_acc_pct": round(float(accs.std(ddof=1)), 4) if len(accs) > 1 else 0.0,
            "min_acc_pct": round(float(accs.min()), 4),
            "max_acc_pct": round(float(accs.max()), 4),
            "mean_delta_vs_bf16_pp": round(float(deltas.mean()), 4),
            "std_delta_vs_bf16_pp": round(float(deltas.std(ddof=1)), 4) if len(deltas) > 1 else 0.0,
            "min_mcnemar_p": min(float(r["mcnemar_exact_p"]) for r in rows),
            "per_seed": {str(sd): per_arm_stats[f"qat_kl_{spec}_s{sd}"] for sd in seeds},
        }
    return summary


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--cache-dir", required=True)
    ap.add_argument("--out-json", required=True)
    ap.add_argument("--seeds", default="20261215,20261216,20261217")
    ap.add_argument("--qat-steps", type=int, default=800)
    ap.add_argument("--batch-tokens", type=int, default=4096)
    ap.add_argument("--peak-lr", type=float, default=3e-5)
    ap.add_argument("--min-lr", type=float, default=1e-6)
    ap.add_argument("--warmup-steps", type=int, default=40)
    ap.add_argument("--adam-eps", type=float, default=1e-6)
    ap.add_argument("--gsm8k-batch", type=int, default=128)
    args = ap.parse_args()

    seeds = [int(x.strip()) for x in args.seeds.split(",") if x.strip()]
    dev = torch.device("cuda:0")
    model_dir = Path(args.model_dir)
    data_dir = Path(args.data_dir)
    cache_dir = Path(args.cache_dir)
    out_json = Path(args.out_json)
    out_json.parent.mkdir(parents=True, exist_ok=True)

    t_all0 = time.perf_counter()
    tok = AutoTokenizer.from_pretrained(str(model_dir), use_fast=True)
    model = AutoModelForCausalLM.from_pretrained(
        str(model_dir), dtype=torch.bfloat16, attn_implementation="sdpa"
    ).to(dev)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    V, D = int(model.config.vocab_size), int(model.config.hidden_size)
    W_stock_bf = model.lm_head.weight.detach().to(torch.bfloat16).contiguous()
    W_stock_f32 = W_stock_bf.float().contiguous()

    H_mat = t1.build_orthonormal_hadamard(D, dev)
    W_stock_rot_f32 = torch.matmul(W_stock_f32, H_mat).contiguous()
    print(f"[V06_INIT] GPU={torch.cuda.get_device_name(0)} V={V} D={D} seeds={seeds}", flush=True)

    # 1. Build/reuse strictly disjoint 5-domain distillation data & extract frozen hidden states ONCE
    distill_arrs, distill_meta = t1.build_disjoint_5dom_distill_tokens(model_dir, data_dir, cache_dir)
    H_all_bf, hot_idx, cold_idx, hot_info = t1.extract_frozen_distill_hidden_and_hot8k(model, distill_arrs, dev)
    H_all_rot_bf = torch.matmul(H_all_bf.float(), H_mat).to(torch.bfloat16).contiguous()

    # 2. Prepare all 14 quantized arms staged on CPU (minimizes GPU VRAM peak!)
    arm_weights: Dict[str, Tuple[torch.Tensor, int, bool]] = {}
    for spec in ("ue8m0_mxfp8", "nvfp4_hot8k", "nvfp4_pure"):
        w_ptq, nb = t1.quant_dequant_by_spec(W_stock_rot_f32, spec, hot_idx, cold_idx)
        arm_weights[f"ptq_{spec}"] = (w_ptq.cpu(), nb, True)
    for spec in ("ue8m0_mxfp8", "nvfp4_pure"):
        w_u, nb_u = t1.quant_dequant_by_spec(W_stock_f32, spec, hot_idx, cold_idx)
        arm_weights[f"diag_ptq_unrot_{spec}"] = (w_u.cpu(), nb_u, False)

    qat_logs: Dict[str, Any] = {}
    for sd in seeds:
        for spec in ("ue8m0_mxfp8", "nvfp4_hot8k", "nvfp4_pure"):
            a_name = f"qat_kl_{spec}_s{sd}"
            print(f"\n=== DISTILL {a_name} ===", flush=True)
            w_qat, nb_q, qmeta = t1.run_qat_kl_distillation(
                arm_name=a_name,
                spec=spec,
                W_stock_rot_f32=W_stock_rot_f32,
                W_stock_bf=W_stock_bf,
                H_all_bf=H_all_bf,
                H_all_rot_bf=H_all_rot_bf,
                hot_idx=hot_idx,
                cold_idx=cold_idx,
                n_steps=args.qat_steps,
                batch_tokens=args.batch_tokens,
                peak_lr=args.peak_lr,
                min_lr=args.min_lr,
                warmup_steps=args.warmup_steps,
                adam_eps=args.adam_eps,
                seed=sd,
            )
            arm_weights[a_name] = (w_qat.cpu(), nb_q, True)
            qat_logs[a_name] = qmeta
            del w_qat
            torch.cuda.empty_cache()

    # Free distillation hidden states before downstream evals
    del H_all_bf, H_all_rot_bf
    torch.cuda.empty_cache()

    # 3. Benchmark 1: MMLU (5-shot, 14,042 test Qs, Pure OOD)
    print("\n=== BENCH 1: MMLU (5-shot, 14,042 test Qs, Pure OOD) ===", flush=True)
    mmlu_p, mmlu_g = load_mmlu_5shot()
    mmlu_raw, mmlu_ok = eval_single_token_mc_task(
        "MMLU_5shot", model, tok, mmlu_p, mmlu_g, [" A", " B", " C", " D"],
        W_stock_bf, H_mat, arm_weights, dev, batch_size=32,
    )

    # 4. Benchmark 2: C-Eval (5-shot, 1,346 val Qs, Pure OOD)
    print("\n=== BENCH 2: C-Eval (5-shot, 1,346 val Qs, Pure OOD) ===", flush=True)
    ceval_p, ceval_g = load_ceval_5shot()
    ceval_raw, ceval_ok = eval_single_token_mc_task(
        "CEval_5shot", model, tok, ceval_p, ceval_g, ["A", "B", "C", "D"],
        W_stock_bf, H_mat, arm_weights, dev, batch_size=32,
    )

    # 5. Benchmark 3: ARC-Challenge (25-shot acc_norm & acc, 1,172 test Qs, Pure OOD)
    print("\n=== BENCH 3: ARC-Challenge (25-shot, 1,172 test Qs, Pure OOD) ===", flush=True)
    arc_norm_raw, arc_acc_raw, arc_norm_ok, arc_acc_ok = eval_arc_challenge_25shot(
        model, tok, W_stock_bf, H_mat, arm_weights, dev, batch_size=16,
    )

    # 6. Benchmark 4: GSM8K (8-shot CoT greedy generation, 1,319 test Qs, Strict 0-Overlap In-Domain)
    print("\n=== BENCH 4: GSM8K (8-shot CoT greedy, 1,319 test Qs, 0-Overlap In-Domain) ===", flush=True)
    gsm_raw, gsm_ok = eval_gsm8k_8shot_greedy(
        model, tok, H_mat, arm_weights, dev, batch_size=args.gsm8k_batch, max_new_tokens=512,
    )

    # Save exact per-question 0/1 correctness arrays for independent Neon recomputation!
    npz_path = out_json.parent / "per_question_correct.npz"
    npz_payload: Dict[str, np.ndarray] = {}
    for b_prefix, ok_map in (
        ("mmlu_5shot", mmlu_ok),
        ("ceval_5shot", ceval_ok),
        ("arc_challenge_25shot_norm", arc_norm_ok),
        ("arc_challenge_25shot_raw", arc_acc_ok),
        ("gsm8k_8shot_greedy", gsm_ok),
    ):
        for a_name, arr in ok_map.items():
            npz_payload[f"{b_prefix}__{a_name}"] = np.asarray(arr, dtype=np.int8)
    np.savez_compressed(npz_path, **npz_payload)
    print(f"[SAVED_PER_Q_NPZ] {npz_path} ({npz_path.stat().st_size} B)", flush=True)

    report = {
        "protocol": "NS-Tau-P415-G4-v0.6-Downstream-1Plus6",
        "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "device_name": torch.cuda.get_device_name(0),
        "total_wall_s": round(time.perf_counter() - t_all0, 2),
        "model": {"repo_id": "Qwen/Qwen3-0.6B-Base", "revision": "da87bfb608c14b7cf20ba1ce41287e8de496c0cd", "V": V, "D": D},
        "controls": {
            "frozen_trunk_and_embed_tokens": True,
            "untied_lm_head_for_inference_eval": True,
            "orthogonal_transform": "exact_orthonormal_H_1024",
            "qat_seeds": seeds,
            "qat_steps": args.qat_steps,
            "batch_tokens": args.batch_tokens,
            "peak_lr": args.peak_lr,
            "min_lr": args.min_lr,
            "warmup_steps": args.warmup_steps,
            "adam_eps": args.adam_eps,
            "eval_uses_real_discrete_quantized_weights": True,
            "eval_determinism_tf32_false": True,
            "paired_bootstrap_resamples": 10000,
        },
        "hot8k_info": hot_info,
        "distill_corpus": distill_meta,
        "qat_training_logs": qat_logs,
        "benchmarks": {
            "mmlu_5shot": {
                "contamination_scope": "strict_pure_ood",
                "n_questions": int(len(mmlu_g)),
                "summary": aggregate_3seed_qat(mmlu_raw, seeds),
            },
            "ceval_5shot": {
                "contamination_scope": "strict_pure_ood",
                "n_questions": int(len(ceval_g)),
                "summary": aggregate_3seed_qat(ceval_raw, seeds),
            },
            "arc_challenge_25shot_norm": {
                "contamination_scope": "strict_pure_ood",
                "n_questions": int(arc_norm_raw["0_bf16_stock"]["n"]),
                "summary": aggregate_3seed_qat(arc_norm_raw, seeds),
            },
            "arc_challenge_25shot_raw": {
                "contamination_scope": "strict_pure_ood",
                "n_questions": int(arc_acc_raw["0_bf16_stock"]["n"]),
                "summary": aggregate_3seed_qat(arc_acc_raw, seeds),
            },
            "gsm8k_8shot_greedy": {
                "contamination_scope": "strict_zero_overlap_in_domain_test",
                "n_questions": int(gsm_raw["0_bf16_stock"]["n"]),
                "summary": aggregate_3seed_qat(gsm_raw, seeds),
            },
        },
    }
    out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"\n[V06_REPORT_SAVED] {out_json} (total={report['total_wall_s']}s)", flush=True)

    # Print compact executive table
    for b_key in ("mmlu_5shot", "ceval_5shot", "arc_challenge_25shot_norm", "gsm8k_8shot_greedy"):
        sm = report["benchmarks"][b_key]["summary"]
        print(f"\n--- {b_key} (N={report['benchmarks'][b_key]['n_questions']}) ---", flush=True)
        for k in (
            "0_bf16_stock",
            "ptq_ue8m0_mxfp8", "qat_kl_ue8m0_mxfp8_3seed",
            "ptq_nvfp4_hot8k", "qat_kl_nvfp4_hot8k_3seed",
            "ptq_nvfp4_pure", "qat_kl_nvfp4_pure_3seed",
        ):
            r = sm[k]
            if "mean_acc_pct" in r:
                print(
                    f"  {k:28s} | {r['mean_acc_pct']:6.2f}% +/- {r['std_acc_pct']:.2f}% "
                    f"(d={r['mean_delta_vs_bf16_pp']:+.2f}pp, min_p={r['min_mcnemar_p']:.4f})",
                    flush=True,
                )
            else:
                print(
                    f"  {k:28s} | {r['acc_pct']:6.2f}% "
                    f"(d={r['delta_vs_bf16_pp']:+.2f}pp, drop={r['n10_bf16_only_drop']}, gain={r['n01_arm_only_gain']}, "
                    f"p={r['mcnemar_exact_p']:.4f}, CI={r['bootstrap_95ci_delta_pp']})",
                    flush=True,
                )


if __name__ == "__main__":
    main()
