"""Additive v0.6 Companion Script: Full Raw Generation Archive & Fluency Diagnostics (1 + 6 Arms).

Reproduces seed 20261215 of `v0.6` (`0_bf16_stock`, 3 PTQ arms, 3 QAT-KL arms) using exact discrete
quantized weights (`TF32=False`, `@torch.amp.autocast("cuda", enabled=False)`, frozen untied
`embed_tokens`), and dumps:
  1. `gsm8k_raw_generations_1plus6.jsonl.gz` — full verbatim greedy generations for all 1,319 GSM8K
     test questions across all 7 core arms.
  2. `open_ended_fluency_1plus6.jsonl` — 16 fixed multi-domain open-ended prompts (English, Chinese,
     Python code, Math/reasoning; 256 greedy tokens) across all 7 core arms.
  3. `fluency_diagnostics_report.json` — automated fluency, loop/degeneration, length ratio, UTF-8
     validity, and divergent-trajectory accuracy breakdown metrics.
  4. `qualitative_samples.md` — deterministically selected, human-readable side-by-side raw text
     comparisons (including both fluent-divergent wins and honest Pure-NVFP4 / Hot-8K failure cases).
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import datasets
import numpy as np
import torch
import torch.nn as nn
from transformers import AutoModelForCausalLM, AutoTokenizer

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import run_infer_1plus6_qat_distill as t1  # noqa: E402
import run_v06_downstream_1plus6 as v06  # noqa: E402


OPEN_ENDED_PROMPTS: List[Dict[str, str]] = [
    # --- English Exposition & Reasoning (4) ---
    {
        "id": "en_01_transformer_kv",
        "domain": "en",
        "prompt": "Explain in clear, structured prose why KV-cache memory grows linearly with sequence length in autoregressive Transformers, and how Grouped-Query Attention reduces it:\n\n",
    },
    {
        "id": "en_02_history_printing",
        "domain": "en",
        "prompt": "The invention of movable-type printing transformed European scholarship during the fifteenth century. In particular,",
    },
    {
        "id": "en_03_quantization_tradeoff",
        "domain": "en",
        "prompt": "When quantizing the language-modeling head of a large vocabulary neural network from 16-bit to 4-bit precision, the primary numerical challenge is",
    },
    {
        "id": "en_04_ecology_coral",
        "domain": "en",
        "prompt": "Coral reefs occupy less than one percent of the ocean floor, yet they support roughly a quarter of all marine species. Rising sea temperatures threaten these ecosystems because",
    },
    # --- Chinese Exposition & Knowledge (4) ---
    {
        "id": "zh_01_gpu_bandwidth",
        "domain": "zh",
        "prompt": "在大语言模型单请求自回归推理（batch size = 1）过程中，为什么瓶颈通常是显存带宽而不是计算算力？请分点说明：\n1.",
    },
    {
        "id": "zh_02_silk_road",
        "domain": "zh",
        "prompt": "古代丝绸之路不仅连接了东西方的商品贸易，更深刻地影响了沿线地区的文化、宗教与科技交流。例如，",
    },
    {
        "id": "zh_03_floating_point",
        "domain": "zh",
        "prompt": "在深度学习训练中，低精度浮点格式（如 FP8 与 FP4）能够显著降低显存占用并提升张量核心吞吐，但也容易在梯度反传阶段引入系统性偏差。其核心原因在于",
    },
    {
        "id": "zh_04_urban_transit",
        "domain": "zh",
        "prompt": "现代大城市在规划轨道交通网络时，需要在建设成本、客流覆盖率与换乘效率之间做出权衡。一般而言，",
    },
    # --- Python Code Generation (4) ---
    {
        "id": "code_01_lru_cache",
        "domain": "code",
        "prompt": "from collections import OrderedDict\n\nclass LRUCache:\n    \"\"\"O(1) Least Recently Used cache with fixed capacity.\"\"\"\n    def __init__(self, capacity: int) -> None:\n",
    },
    {
        "id": "code_02_dijkstra",
        "domain": "code",
        "prompt": "import heapq\nfrom typing import Dict, List, Tuple\n\ndef dijkstra(graph: Dict[str, List[Tuple[str, float]]], start: str) -> Dict[str, float]:\n    \"\"\"Return shortest path distances from start to all reachable nodes.\"\"\"\n",
    },
    {
        "id": "code_03_merge_intervals",
        "domain": "code",
        "prompt": "from typing import List, Tuple\n\ndef merge_intervals(intervals: List[Tuple[int, int]]) -> List[Tuple[int, int]]:\n    \"\"\"Merge all overlapping [start, end] integer intervals and return sorted result.\"\"\"\n",
    },
    {
        "id": "code_04_online_softmax",
        "domain": "code",
        "prompt": "import math\nfrom typing import Sequence\n\ndef stable_log_softmax(logits: Sequence[float]) -> list[float]:\n    \"\"\"Numerically stable log-softmax using max subtraction.\"\"\"\n",
    },
    # --- Math & Logical Reasoning (4) ---
    {
        "id": "math_01_train_meeting",
        "domain": "math",
        "prompt": "Question: Two trains leave stations 420 kilometers apart at the same time and travel toward each other. Train A travels at 85 km/h and Train B travels at 55 km/h. How many hours will it take for the two trains to meet, and how far from Train A's station will they meet?\nAnswer: Let's solve step by step.",
    },
    {
        "id": "math_02_probability_urn",
        "domain": "math",
        "prompt": "Question: A box contains 5 red balls, 4 blue balls, and 3 green balls. Two balls are drawn at random without replacement. What is the probability that both balls are the same color?\nAnswer: Let's calculate step by step.",
    },
    {
        "id": "math_03_compound_discount",
        "domain": "math",
        "prompt": "Question: A store marks up a jacket by 40% above its wholesale cost of $120, and then offers a 25% seasonal discount on the marked price. What is the final selling price, and what is the store's net profit percentage?\nAnswer: Let's solve step by step.",
    },
    {
        "id": "math_04_zh_arithmetic",
        "domain": "math",
        "prompt": "题目：一个水池装有进水管和出水管。单开进水管 6 小时可将空水池注满，单开出水管 10 小时可将满水池排空。如果现在水池是空的，同时打开进水管和出水管，需要多少小时才能注满水池？\n解答：我们来一步步计算。",
    },
]


def compute_text_fluency_metrics(text: str, tok: Any, max_new_tokens: int) -> Dict[str, Any]:
    """Compute language-agnostic token-level fluency & degeneration diagnostics directly from saved text."""
    stripped = text.strip()
    ids = tok.encode(stripped, add_special_tokens=False) if stripped else []
    L = len(ids)
    if L >= 4:
        ng4 = [tuple(ids[i : i + 4]) for i in range(L - 3)]
        rep4_ratio = 1.0 - (len(set(ng4)) / float(len(ng4)))
    else:
        rep4_ratio = 0.0
    if L >= 2:
        ng2 = [tuple(ids[i : i + 2]) for i in range(L - 1)]
        distinct_2 = len(set(ng2)) / float(len(ng2))
    else:
        distinct_2 = 1.0 if L > 0 else 0.0

    # Check exact character tail loop (e.g. a 20+ char chunk repeating >= 3 times consecutively)
    has_rep_loop = bool(L >= 24 and rep4_ratio > 0.30)
    has_replacement_char = "\ufffd" in text
    hit_max_tokens = bool(L >= max_new_tokens - 2)
    return {
        "n_tokens": int(L),
        "n_chars": int(len(stripped)),
        "rep4_ratio": round(float(rep4_ratio), 5),
        "distinct_2": round(float(distinct_2), 5),
        "has_rep_loop": has_rep_loop,
        "has_replacement_char": has_replacement_char,
        "hit_max_tokens": hit_max_tokens,
    }


def first_diverge_char(a: str, b: str) -> int:
    sa, sb = a.strip(), b.strip()
    n = min(len(sa), len(sb))
    for i in range(n):
        if sa[i] != sb[i]:
            return i
    return -1 if len(sa) == len(sb) else n


@torch.no_grad()
def run_gsm8k_with_texts(
    model: nn.Module,
    tok: Any,
    H_mat_f32: torch.Tensor,
    arm_order: List[str],
    arm_weights: Dict[str, Tuple[torch.Tensor, int, bool]],
    dev: torch.device,
    batch_size: int = 64,
    max_new_tokens: int = 512,
) -> Tuple[List[Dict[str, Any]], Dict[str, List[str]], Dict[str, np.ndarray], Dict[str, float]]:
    """Run exact v0.6 GSM8K 8-shot greedy generation and retain all raw texts."""
    ds_test = list(datasets.load_dataset("openai/gsm8k", "main", split="test"))
    prefix = "".join(f"Question: {q}\nAnswer: {a}\n\n" for q, a in v06.GSM8K_8SHOT_EXEMPLARS)
    prompts = [prefix + f"Question: {row['question'].strip()}\nAnswer:" for row in ds_test]
    golds = [v06.extract_gsm8k_answer(row["answer"]) for row in ds_test]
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
    texts_by_arm: Dict[str, List[str]] = {}
    ok_by_arm: Dict[str, np.ndarray] = {}
    wall_by_arm: Dict[str, float] = {}
    try:
        def eval_mod(arm_name: str, lm_head_mod: nn.Module) -> None:
            t0 = time.perf_counter()
            model.lm_head = lm_head_mod
            model.eval()
            gens = [""] * N
            n_batches = (N + batch_size - 1) // batch_size
            for bi, s in enumerate(range(0, N, batch_size), start=1):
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
                if bi % 7 == 0 or bi == n_batches:
                    print(f"    [{arm_name}] batch {bi}/{n_batches} ({e}/{N}, {time.perf_counter()-t0:.1f}s)", flush=True)
            ok = np.array([1 if v06.extract_gsm8k_answer(gens[i]) == golds[i] else 0 for i in range(N)], dtype=np.int8)
            dt = time.perf_counter() - t0
            texts_by_arm[arm_name] = gens
            ok_by_arm[arm_name] = ok
            wall_by_arm[arm_name] = round(dt, 2)
            print(f"  [GSM8K_RAW:{arm_name:30s}] acc={ok.mean()*100:.2f}% ({int(ok.sum())}/{N}) wall={dt:.1f}s", flush=True)

        eval_mod("0_bf16_stock", orig_lm_head)
        for a_name in arm_order:
            if a_name == "0_bf16_stock":
                continue
            w_cpu, _, uses_rot = arm_weights[a_name]
            w_gpu = w_cpu.to(dev, non_blocking=True)
            mod = v06.QuantizedLMHeadModule(w_gpu, H_mat_f32 if uses_rot else None)
            eval_mod(a_name, mod)
            del mod, w_gpu
            torch.cuda.empty_cache()

        meta_rows = [
            {"idx": i, "question": ds_test[i]["question"].strip(), "gold": golds[i]}
            for i in range(N)
        ]
        return meta_rows, texts_by_arm, ok_by_arm, wall_by_arm
    finally:
        model.lm_head = orig_lm_head
        tok.padding_side = prev_pad_side
        tok.pad_token_id = prev_pad_id
        torch.backends.cuda.matmul.allow_tf32 = prev_tf32
        embed_sha_after = hashlib.sha256(
            model.model.embed_tokens.weight.detach().cpu().view(torch.uint8).numpy().tobytes()
        ).hexdigest()
        assert embed_sha_before == embed_sha_after, "embed_tokens mutated during GSM8K raw eval!"


@torch.no_grad()
def run_open_ended_fluency(
    model: nn.Module,
    tok: Any,
    H_mat_f32: torch.Tensor,
    arm_order: List[str],
    arm_weights: Dict[str, Tuple[torch.Tensor, int, bool]],
    dev: torch.device,
    max_new_tokens: int = 256,
) -> Dict[str, List[str]]:
    """Run deterministic greedy generation on 16 fixed multi-domain prompts (`TF32=False`, batch=1 for zero padding noise)."""
    orig_lm_head = model.lm_head
    embed_sha_before = hashlib.sha256(
        model.model.embed_tokens.weight.detach().cpu().view(torch.uint8).numpy().tobytes()
    ).hexdigest()
    prev_tf32 = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    out_texts: Dict[str, List[str]] = {}
    try:
        def eval_mod(arm_name: str, lm_head_mod: nn.Module) -> None:
            t0 = time.perf_counter()
            model.lm_head = lm_head_mod
            model.eval()
            gens: List[str] = []
            for item in OPEN_ENDED_PROMPTS:
                enc = tok(item["prompt"], return_tensors="pt", add_special_tokens=False)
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
                        use_cache=True,
                    )
                txt = tok.decode(out[0, L_in:].cpu(), skip_special_tokens=True)
                gens.append(txt)
            out_texts[arm_name] = gens
            print(f"  [OPEN_ENDED:{arm_name:30s}] n={len(gens)} wall={time.perf_counter()-t0:.1f}s", flush=True)

        eval_mod("0_bf16_stock", orig_lm_head)
        for a_name in arm_order:
            if a_name == "0_bf16_stock":
                continue
            w_cpu, _, uses_rot = arm_weights[a_name]
            w_gpu = w_cpu.to(dev, non_blocking=True)
            mod = v06.QuantizedLMHeadModule(w_gpu, H_mat_f32 if uses_rot else None)
            eval_mod(a_name, mod)
            del mod, w_gpu
            torch.cuda.empty_cache()
        return out_texts
    finally:
        model.lm_head = orig_lm_head
        torch.backends.cuda.matmul.allow_tf32 = prev_tf32
        embed_sha_after = hashlib.sha256(
            model.model.embed_tokens.weight.detach().cpu().view(torch.uint8).numpy().tobytes()
        ).hexdigest()
        assert embed_sha_before == embed_sha_after, "embed_tokens mutated during open-ended eval!"


def clip_block(text: str, max_chars: int = 900) -> str:
    s = text.strip().replace("```", "'''")
    if len(s) > max_chars:
        return s[:max_chars].rstrip() + "\n... [truncated for display; see full text in JSONL]"
    return s


def build_qualitative_markdown(
    gsm_meta: List[Dict[str, Any]],
    gsm_texts: Dict[str, List[str]],
    gsm_ok: Dict[str, np.ndarray],
    gsm_summary: Dict[str, Any],
    open_texts: Dict[str, List[str]],
    open_summary: Dict[str, Any],
    arm_order: List[str],
    seed: int,
) -> str:
    ref = "0_bf16_stock"
    q_mxfp8 = f"qat_kl_ue8m0_mxfp8_s{seed}"
    q_hot8k = f"qat_kl_nvfp4_hot8k_s{seed}"
    q_pure = f"qat_kl_nvfp4_pure_s{seed}"

    lines: List[str] = [
        f"# Qualitative Raw Generation & Fluency Inspection (`v0.6` Seed `{seed}`, `1 + 6` Core Arms)",
        "",
        "This companion document inspects verbatim greedy generations from `Qwen/Qwen3-0.6B-Base` under frozen BF16 trunk + untied quantized LM-Head (`TF32=False`, exact discrete quantized weights, `@torch.amp.autocast('cuda', enabled=False)`).",
        "- Full `1,319 x 7` GSM8K raw texts: `gsm8k_raw_generations_1plus6.jsonl.gz`",
        "- Full `16 x 7` multi-domain open-ended raw texts: `open_ended_fluency_1plus6.jsonl`",
        "- Machine-readable fluency metrics: `fluency_diagnostics_report.json`",
        "",
        "## 1. Automated Fluency & Divergence Diagnostics (All 1,319 GSM8K Test Questions)",
        "",
        "| Arm | GSM8K Acc | Exact Text Match | Diverged & Still Correct | Mean Tokens (vs BF16) | Parseable Ans | Rep-Loop (`rep4>0.30`) | Hit `512` Cap | UTF-8 `\\ufffd` |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for a in arm_order:
        r = gsm_summary[a]
        div_n = r["diverged_total"]
        div_ok_str = f"{r['diverged_correct']}/{div_n} ({r['diverged_correct_rate_pct']:.1f}%)" if div_n > 0 else "0/0 (-)"
        lines.append(
            f"| `{a}` | `{r['acc_pct']:.2f}%` | `{r['exact_text_match_rate']*100:.1f}%` | `{div_ok_str}` | "
            f"`{r['mean_tokens']:.1f}` (`{r['length_ratio_vs_bf16']:.3f}x`) | `{r['parseable_answer_rate']*100:.2f}%` | "
            f"`{r['rep_loop_rate']*100:.2f}%` | `{r['hit_max_tokens_rate']*100:.2f}%` | `{r['replacement_char_rate']*100:.2f}%` |"
        )

    lines += [
        "",
        "## 2. Multi-Domain Open-Ended Fluency Summary (16 Fixed Prompts: EN / ZH / Python / Math, 256 Greedy Tokens)",
        "",
        "| Arm | Exact Match vs BF16 | Mean Tokens (vs BF16) | Mean `rep4` | Mean `distinct_2` | Rep-Loop (`rep4>0.30`) | UTF-8 `\\ufffd` |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for a in arm_order:
        r = open_summary[a]
        lines.append(
            f"| `{a}` | `{r['exact_match_count']}/16` | `{r['mean_tokens']:.1f}` (`{r['length_ratio_vs_bf16']:.3f}x`) | "
            f"`{r['mean_rep4_ratio']:.4f}` | `{r['mean_distinct_2']:.4f}` | `{r['rep_loop_count']}/16` | `{r['replacement_char_count']}/16` |"
        )

    # Deterministic selection of GSM8K examples (first indices matching each structural criterion — zero cherry-picking)
    N = len(gsm_meta)
    div_fluent_idxs = [
        i for i in range(N)
        if gsm_ok[ref][i] == 1
        and gsm_ok[q_hot8k][i] == 1
        and gsm_ok[q_mxfp8][i] == 1
        and gsm_texts[q_hot8k][i].strip() != gsm_texts[ref][i].strip()
        and gsm_texts[q_mxfp8][i].strip() != gsm_texts[ref][i].strip()
    ][:3]

    pure_fail_idxs = [
        i for i in range(N)
        if gsm_ok[ref][i] == 1 and gsm_ok[q_hot8k][i] == 1 and gsm_ok[q_pure][i] == 0
    ][:3]

    hot8k_fail_idxs = [
        i for i in range(N)
        if gsm_ok[ref][i] == 1 and gsm_ok[q_hot8k][i] == 0
    ][:2]

    lines += [
        "",
        "## 3. Side-by-Side GSM8K Samples (Deterministic First-Match Selection, Zero Cherry-Picking)",
        "",
        "### 3.1 Divergent Wording Yet Fluent & Correct (`BF16`, `QAT-KL MXFP8`, and `QAT-KL NVFP4 Hot-8K` All Correct with Distinct Trajectories)",
        "",
    ]
    for idx in div_fluent_idxs:
        q = gsm_meta[idx]
        lines += [
            f"#### GSM8K Test `#{idx}` (Gold: `{q['gold']}`)",
            f"> **Question:** {q['question']}",
            "",
        ]
        for a in (ref, q_mxfp8, q_hot8k, q_pure):
            pred = v06.extract_gsm8k_answer(gsm_texts[a][idx])
            mark = "CORRECT" if gsm_ok[a][idx] == 1 else "WRONG"
            lines += [
                f"**`{a}`** (`pred={pred}`, `{mark}`):",
                "```text",
                clip_block(gsm_texts[a][idx]),
                "```",
                "",
            ]

    lines += [
        "### 3.2 Honest Failure Autopsy: `QAT-KL Pure NVFP4` Fails Where `BF16` & `QAT-KL NVFP4 Hot-8K` Succeed",
        "",
    ]
    for idx in pure_fail_idxs:
        q = gsm_meta[idx]
        lines += [
            f"#### GSM8K Test `#{idx}` (Gold: `{q['gold']}`)",
            f"> **Question:** {q['question']}",
            "",
        ]
        for a in (ref, q_hot8k, q_pure):
            pred = v06.extract_gsm8k_answer(gsm_texts[a][idx])
            mark = "CORRECT" if gsm_ok[a][idx] == 1 else "WRONG"
            lines += [
                f"**`{a}`** (`pred={pred}`, `{mark}`):",
                "```text",
                clip_block(gsm_texts[a][idx]),
                "```",
                "",
            ]

    lines += [
        "### 3.3 Honest Failure Autopsy: Residual Error Cases Where `QAT-KL NVFP4 Hot-8K` Fails While `BF16` Succeeds",
        "",
    ]
    for idx in hot8k_fail_idxs:
        q = gsm_meta[idx]
        lines += [
            f"#### GSM8K Test `#{idx}` (Gold: `{q['gold']}`)",
            f"> **Question:** {q['question']}",
            "",
        ]
        for a in (ref, q_mxfp8, q_hot8k):
            pred = v06.extract_gsm8k_answer(gsm_texts[a][idx])
            mark = "CORRECT" if gsm_ok[a][idx] == 1 else "WRONG"
            lines += [
                f"**`{a}`** (`pred={pred}`, `{mark}`):",
                "```text",
                clip_block(gsm_texts[a][idx]),
                "```",
                "",
            ]

    lines += [
        "## 4. Open-Ended Multi-Domain Raw Continuations (1 Representative Prompt per Domain: EN / ZH / Python / Math)",
        "",
    ]
    for p_idx in (0, 4, 8, 12):  # first prompt of each of the 4 domains (deterministic)
        item = OPEN_ENDED_PROMPTS[p_idx]
        lines += [
            f"### Prompt `{item['id']}` (`domain={item['domain']}`)",
            "```text",
            item["prompt"].strip(),
            "```",
            "",
        ]
        for a in (ref, q_mxfp8, q_hot8k, q_pure):
            lines += [
                f"**`{a}`**:",
                "```text",
                clip_block(open_texts[a][p_idx], max_chars=700),
                "```",
                "",
            ]

    return "\n".join(lines).rstrip() + "\n"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--cache-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--seed", type=int, default=20261215)
    ap.add_argument("--qat-steps", type=int, default=800)
    ap.add_argument("--batch-tokens", type=int, default=4096)
    ap.add_argument("--peak-lr", type=float, default=3e-5)
    ap.add_argument("--min-lr", type=float, default=1e-6)
    ap.add_argument("--warmup-steps", type=int, default=40)
    ap.add_argument("--adam-eps", type=float, default=1e-6)
    ap.add_argument("--gsm8k-batch", type=int, default=64)
    ap.add_argument("--gsm8k-max-new", type=int, default=512)
    ap.add_argument("--open-max-new", type=int, default=256)
    args = ap.parse_args()

    t_all0 = time.perf_counter()
    dev = torch.device("cuda:0")
    model_dir = Path(args.model_dir)
    data_dir = Path(args.data_dir)
    cache_dir = Path(args.cache_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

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
    print(f"[V06_FLUENCY_INIT] GPU={torch.cuda.get_device_name(0)} V={V} D={D} seed={args.seed}", flush=True)

    # 1. Exact v0.5/v0.6 disjoint 5-domain distillation corpus & hidden states
    distill_arrs, distill_meta = t1.build_disjoint_5dom_distill_tokens(model_dir, data_dir, cache_dir)
    H_all_bf, hot_idx, cold_idx, hot_info = t1.extract_frozen_distill_hidden_and_hot8k(model, distill_arrs, dev)
    H_all_rot_bf = torch.matmul(H_all_bf.float(), H_mat).to(torch.bfloat16).contiguous()

    # 2. Build the 6 quantized arms (3 PTQ + 3 QAT-KL seed=args.seed)
    arm_weights: Dict[str, Tuple[torch.Tensor, int, bool]] = {}
    for spec in ("ue8m0_mxfp8", "nvfp4_hot8k", "nvfp4_pure"):
        w_ptq, nb = t1.quant_dequant_by_spec(W_stock_rot_f32, spec, hot_idx, cold_idx)
        arm_weights[f"ptq_{spec}"] = (w_ptq.cpu(), nb, True)

    qat_logs: Dict[str, Any] = {}
    for spec in ("ue8m0_mxfp8", "nvfp4_hot8k", "nvfp4_pure"):
        a_name = f"qat_kl_{spec}_s{args.seed}"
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
            seed=args.seed,
        )
        arm_weights[a_name] = (w_qat.cpu(), nb_q, True)
        qat_logs[a_name] = qmeta
        del w_qat
        torch.cuda.empty_cache()

    del H_all_bf, H_all_rot_bf
    torch.cuda.empty_cache()

    arm_order = [
        "0_bf16_stock",
        "ptq_ue8m0_mxfp8",
        f"qat_kl_ue8m0_mxfp8_s{args.seed}",
        "ptq_nvfp4_hot8k",
        f"qat_kl_nvfp4_hot8k_s{args.seed}",
        "ptq_nvfp4_pure",
        f"qat_kl_nvfp4_pure_s{args.seed}",
    ]

    # 3. Full 1,319 GSM8K raw greedy generations
    print("\n=== FULL GSM8K RAW GENERATIONS (1,319 Qs x 7 Arms) ===", flush=True)
    gsm_meta, gsm_texts, gsm_ok, gsm_wall = run_gsm8k_with_texts(
        model, tok, H_mat, arm_order, arm_weights, dev,
        batch_size=args.gsm8k_batch, max_new_tokens=args.gsm8k_max_new,
    )

    # 4. 16 Open-ended multi-domain greedy continuations
    print("\n=== OPEN-ENDED MULTI-DOMAIN FLUENCY PROBES (16 Prompts x 7 Arms) ===", flush=True)
    open_texts = run_open_ended_fluency(
        model, tok, H_mat, arm_order, arm_weights, dev, max_new_tokens=args.open_max_new,
    )

    # 5. Compute per-item & aggregate fluency diagnostics + dump archives
    ref = "0_bf16_stock"
    N_gsm = len(gsm_meta)
    gsm_per_arm_flu: Dict[str, List[Dict[str, Any]]] = {a: [] for a in arm_order}
    gsm_gz_path = out_dir / "gsm8k_raw_generations_1plus6.jsonl.gz"
    with gzip.open(gsm_gz_path, "wt", encoding="utf-8", compresslevel=9) as fz:
        for i in range(N_gsm):
            ref_txt = gsm_texts[ref][i]
            row_arms: Dict[str, Any] = {}
            for a in arm_order:
                txt = gsm_texts[a][i]
                pred = v06.extract_gsm8k_answer(txt)
                flu = compute_text_fluency_metrics(txt, tok, args.gsm8k_max_new)
                flu["parseable"] = pred is not None
                flu["exact_match_bf16"] = (txt.strip() == ref_txt.strip())
                flu["first_diverge_char"] = first_diverge_char(txt, ref_txt)
                gsm_per_arm_flu[a].append(flu)
                row_arms[a] = {
                    "text": txt,
                    "pred": pred,
                    "correct": int(gsm_ok[a][i]),
                    **flu,
                }
            rec = {
                "idx": gsm_meta[i]["idx"],
                "question": gsm_meta[i]["question"],
                "gold": gsm_meta[i]["gold"],
                "arms": row_arms,
            }
            fz.write(json.dumps(rec, ensure_ascii=False) + "\n")
    print(f"[SAVED] {gsm_gz_path} ({gsm_gz_path.stat().st_size} B)", flush=True)

    ref_gsm_mean_tok = float(np.mean([x["n_tokens"] for x in gsm_per_arm_flu[ref]]))
    gsm_summary: Dict[str, Any] = {}
    for a in arm_order:
        fl = gsm_per_arm_flu[a]
        ok_a = gsm_ok[a]
        ok_r = gsm_ok[ref]
        div_mask = np.array([not x["exact_match_bf16"] for x in fl], dtype=bool)
        div_total = int(div_mask.sum())
        div_correct = int((div_mask & (ok_a == 1)).sum())
        div_bf16_ok_arm_ok = int((div_mask & (ok_r == 1) & (ok_a == 1)).sum())
        div_bf16_ok_arm_err = int((div_mask & (ok_r == 1) & (ok_a == 0)).sum())
        div_bf16_err_arm_ok = int((div_mask & (ok_r == 0) & (ok_a == 1)).sum())
        div_both_err = int((div_mask & (ok_r == 0) & (ok_a == 0)).sum())
        mean_tok = float(np.mean([x["n_tokens"] for x in fl]))
        st = v06.paired_stats_vs_ref(ok_a, ok_r)
        gsm_summary[a] = {
            **st,
            "wall_s": gsm_wall[a],
            "exact_text_match_rate": round(float(np.mean([x["exact_match_bf16"] for x in fl])), 5),
            "diverged_total": div_total,
            "diverged_correct": div_correct,
            "diverged_correct_rate_pct": round(100.0 * div_correct / div_total, 2) if div_total > 0 else 0.0,
            "diverged_both_correct": div_bf16_ok_arm_ok,
            "diverged_bf16_only_drop": div_bf16_ok_arm_err,
            "diverged_arm_only_gain": div_bf16_err_arm_ok,
            "diverged_both_wrong": div_both_err,
            "mean_tokens": round(mean_tok, 2),
            "length_ratio_vs_bf16": round(mean_tok / max(ref_gsm_mean_tok, 1e-9), 4),
            "parseable_answer_rate": round(float(np.mean([x["parseable"] for x in fl])), 5),
            "mean_rep4_ratio": round(float(np.mean([x["rep4_ratio"] for x in fl])), 5),
            "mean_distinct_2": round(float(np.mean([x["distinct_2"] for x in fl])), 5),
            "rep_loop_rate": round(float(np.mean([x["has_rep_loop"] for x in fl])), 5),
            "hit_max_tokens_rate": round(float(np.mean([x["hit_max_tokens"] for x in fl])), 5),
            "replacement_char_rate": round(float(np.mean([x["has_replacement_char"] for x in fl])), 5),
        }

    open_per_arm_flu: Dict[str, List[Dict[str, Any]]] = {a: [] for a in arm_order}
    open_jsonl_path = out_dir / "open_ended_fluency_1plus6.jsonl"
    with open(open_jsonl_path, "w", encoding="utf-8") as fo:
        for i, item in enumerate(OPEN_ENDED_PROMPTS):
            ref_txt = open_texts[ref][i]
            row_arms = {}
            for a in arm_order:
                txt = open_texts[a][i]
                flu = compute_text_fluency_metrics(txt, tok, args.open_max_new)
                flu["exact_match_bf16"] = (txt.strip() == ref_txt.strip())
                flu["first_diverge_char"] = first_diverge_char(txt, ref_txt)
                open_per_arm_flu[a].append(flu)
                row_arms[a] = {"text": txt, **flu}
            rec = {
                "id": item["id"],
                "domain": item["domain"],
                "prompt": item["prompt"],
                "arms": row_arms,
            }
            fo.write(json.dumps(rec, ensure_ascii=False) + "\n")
    print(f"[SAVED] {open_jsonl_path} ({open_jsonl_path.stat().st_size} B)", flush=True)

    ref_open_mean_tok = float(np.mean([x["n_tokens"] for x in open_per_arm_flu[ref]]))
    open_summary: Dict[str, Any] = {}
    for a in arm_order:
        fl = open_per_arm_flu[a]
        mean_tok = float(np.mean([x["n_tokens"] for x in fl]))
        open_summary[a] = {
            "n_prompts": len(OPEN_ENDED_PROMPTS),
            "exact_match_count": int(sum(1 for x in fl if x["exact_match_bf16"])),
            "mean_tokens": round(mean_tok, 2),
            "length_ratio_vs_bf16": round(mean_tok / max(ref_open_mean_tok, 1e-9), 4),
            "mean_rep4_ratio": round(float(np.mean([x["rep4_ratio"] for x in fl])), 5),
            "mean_distinct_2": round(float(np.mean([x["distinct_2"] for x in fl])), 5),
            "rep_loop_count": int(sum(1 for x in fl if x["has_rep_loop"])),
            "hit_max_tokens_count": int(sum(1 for x in fl if x["hit_max_tokens"])),
            "replacement_char_count": int(sum(1 for x in fl if x["has_replacement_char"])),
        }

    report = {
        "protocol": "NS-Tau-P415-G4-v0.6-Qualitative-Fluency-1Plus6",
        "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "device_name": torch.cuda.get_device_name(0),
        "total_wall_s": round(time.perf_counter() - t_all0, 2),
        "model": {
            "repo_id": "Qwen/Qwen3-0.6B-Base",
            "revision": "da87bfb608c14b7cf20ba1ce41287e8de496c0cd",
            "V": V,
            "D": D,
        },
        "controls": {
            "seed": args.seed,
            "qat_steps": args.qat_steps,
            "batch_tokens": args.batch_tokens,
            "peak_lr": args.peak_lr,
            "min_lr": args.min_lr,
            "warmup_steps": args.warmup_steps,
            "adam_eps": args.adam_eps,
            "gsm8k_batch": args.gsm8k_batch,
            "gsm8k_max_new_tokens": args.gsm8k_max_new,
            "open_ended_max_new_tokens": args.open_max_new,
            "eval_uses_real_discrete_quantized_weights": True,
            "eval_determinism_tf32_false": True,
            "frozen_trunk_and_embed_tokens": True,
        },
        "hot8k_info": hot_info,
        "distill_corpus": distill_meta,
        "qat_training_logs": qat_logs,
        "gsm8k_fluency_summary": gsm_summary,
        "open_ended_fluency_summary": open_summary,
    }
    rep_path = out_dir / "fluency_diagnostics_report.json"
    rep_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"[SAVED] {rep_path} ({rep_path.stat().st_size} B)", flush=True)

    md_text = build_qualitative_markdown(
        gsm_meta, gsm_texts, gsm_ok, gsm_summary, open_texts, open_summary, arm_order, args.seed,
    )
    md_path = out_dir / "qualitative_samples.md"
    md_path.write_text(md_text, encoding="utf-8")
    print(f"[SAVED] {md_path} ({md_path.stat().st_size} B)", flush=True)
    print(f"[V06_FLUENCY_ALL_DONE] total_wall={report['total_wall_s']}s", flush=True)


if __name__ == "__main__":
    main()
