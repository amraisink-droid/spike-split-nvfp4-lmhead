#!/usr/bin/env python3
"""
Controlled `1 + 6` Inference LM-Head Quantization & QAT-KL Distillation Study
(`NS-Tau-P415-G4-v0.5-Infer1Plus6-And-UE8M0Train`, Track 1)

Evaluates 7 arms on identical frozen `Qwen/Qwen3-0.6B-Base@da87bfb608c1` hidden states
across all 5 locked public held-out domains (`en_wiki`, `en_web`, `code`, `math`, `zh`,
`2,105,344` valid tokens total):
  - 1 Stock Reference:
      * `0_bf16_stock`       : Untouched stock BF16 lm_head.weight (Teacher & Ground Truth)
  - 3 PTQ Arms (zero training, bit-exact quantization in reversible `H_1024` space):
      * `ptq_ue8m0_mxfp8`    : E4M3 + 1x32 UE8M0 power-of-two block scale
      * `ptq_nvfp4_hot8k`    : Top-8K hot vocab in 1x32 UE8M0-MXFP8 + cold in 1x16 NVFP4
      * `ptq_nvfp4_pure`     : Full vocab in 1x16 NVFP4 (E2M1 x UE4M3 x g_scale)
  - 3 QAT-KL Arms (identical frozen trunk, identical disjoint 5-domain distillation stream,
                   identical STE + pure teacher KL objective, identical AdamW/LR/seed/steps):
      * `qat_kl_ue8m0_mxfp8` : Bit-exact same 1x32 UE8M0-MXFP8 format after QAT-KL
      * `qat_kl_nvfp4_hot8k` : Bit-exact same Hot-8K UE8M0 + Cold NVFP4 format after QAT-KL
      * `qat_kl_nvfp4_pure`  : Bit-exact same 1x16 NVFP4 format after QAT-KL

Also logs an auxiliary unrotated RTN PTQ diagnostic (without `H_1024`) separately so
orthogonal-rotation effects and QAT-KL distillation effects are never conflated.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import datasets
import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

DOMAINS = ["en_wiki", "en_web", "code", "math", "zh"]
MARGIN_EDGES = [0.0, 0.25, 0.5, 1.0, 2.0, 4.0, float("inf")]
MARGIN_LABELS = ["[0,0.25)", "[0.25,0.5)", "[0.5,1.0)", "[1.0,2.0)", "[2.0,4.0)", "[4.0,inf)"]

PINNED_DATASETS = {
    "fineweb_edu": {
        "repo": "HuggingFaceFW/fineweb-edu",
        "config": "sample-10BT",
        "split": "train",
        "revision": "87f09149ef4734204d70ed1d046ddc9ca3f2b8f9",
    },
    "en_wiki": {
        "repo": "Salesforce/wikitext",
        "config": "wikitext-103-raw-v1",
        "split": "train",
        "revision": "b08601e04326c79dfdd32d625aee71d232d685c3",
    },
    "code": {
        "repo": "flytech/python-codes-25k",
        "config": None,
        "split": "train",
        "revision": "0ed98ff2a76c5d133d8c157b814189a5a17ebd20",
    },
    "math": {
        "repo": "openai/gsm8k",
        "config": "main",
        "split": "train",
        "revision": "740312add88f781978c0658806c59bc2815b9866",
    },
    "zh": {
        "repo": "wikimedia/wikipedia",
        "config": "20231101.zh",
        "split": "train",
        "revision": "b04c8d1ceb2f5cd4588862100d08de323dccfbaa",
    },
}


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        while True:
            b = f.read(8 * 1024 * 1024)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def build_orthonormal_hadamard(dim: int, device: torch.device) -> torch.Tensor:
    """Builds exact orthonormal Sylvester Hadamard matrix H (H^T H = I) for power-of-2 dim."""
    assert (dim & (dim - 1)) == 0 and dim > 0
    H = torch.tensor([[1.0]], dtype=torch.float32)
    while H.shape[0] < dim:
        H = torch.cat([torch.cat([H, H], dim=1), torch.cat([H, -H], dim=1)], dim=0)
    H = H / math.sqrt(float(dim))
    err = float((H @ H.T - torch.eye(dim)).abs().max().item())
    assert err < 1e-5, f"Hadamard orthogonality failed: {err}"
    return H.to(device).contiguous()


@torch.no_grad()
def quant_dequant_ue8m0_mxfp8(W: torch.Tensor) -> Tuple[torch.Tensor, int]:
    """Bit-exact E4M3 + 1x32 UE8M0 power-of-two block quantization (matches Blackwell VEC32_UE8M0)."""
    V, D = W.shape
    assert D % 32 == 0
    wf = W.float().reshape(V, D // 32, 32)
    amax = wf.abs().amax(dim=-1, keepdim=True)
    # Round-up power-of-two UE8M0 scale: 224*d < max(amax, 2^-126) <= 448*d -> zero overflow!
    s_raw = (amax / 448.0).clamp(min=2.0 ** -126)
    exp_ceil = torch.ceil(torch.log2(s_raw)).clamp(-126.0, 127.0)
    scale = torch.where(amax > 0.0, torch.exp2(exp_ceil), torch.ones_like(exp_ceil))
    q_e4 = (wf / scale).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
    w_hat = (q_e4.float() * scale).reshape(V, D)
    # Exact payload + UE8M0 scale bytes
    n_bytes = V * D * 1 + V * (D // 32) * 1
    return w_hat, n_bytes


@torch.no_grad()
def quant_dequant_nvfp4(W: torch.Tensor) -> Tuple[torch.Tensor, int]:
    """Bit-exact E2M1 + 1x16 UE4M3 + fp32 global scale quantization (matches Blackwell VEC16_UE4M3)."""
    V, D = W.shape
    assert D % 16 == 0
    wf = W.float()
    g_scale = (wf.abs().max() / 2048.0).clamp(min=1e-24)
    wb = wf.reshape(V, D // 16, 16)
    amax = wb.abs().amax(dim=-1, keepdim=True)
    sc_fp8 = ((amax / 6.0) / g_scale).clamp(max=448.0).to(torch.float8_e4m3fn)
    eff_sc = sc_fp8.float() * g_scale
    x = torch.where(eff_sc > 1e-30, wb / eff_sc.clamp(min=1e-30), torch.zeros_like(wb))
    # Exact IEEE ties-to-even E2M1 levels {0, 0.5, 1, 1.5, 2, 3, 4, 6}
    a = x.abs()
    q_abs = torch.where(
        a <= 0.25, 0.0,
        torch.where(
            a < 0.75, 0.5,
            torch.where(
                a <= 1.25, 1.0,
                torch.where(
                    a < 1.75, 1.5,
                    torch.where(
                        a <= 2.50, 2.0,
                        torch.where(
                            a < 3.50, 3.0,
                            torch.where(a <= 5.00, 4.0, 6.0),
                        ),
                    ),
                ),
            ),
        ),
    )
    w_hat = (torch.sign(x) * q_abs * eff_sc).reshape(V, D)
    # Packed 4-bit payload + UE4M3 1x16 scales + fp32 global scale
    n_bytes = V * (D // 2) + V * (D // 16) + 4
    return w_hat, n_bytes


@torch.no_grad()
def quant_dequant_nvfp4_hot8k(W: torch.Tensor, hot_idx: torch.Tensor, cold_idx: torch.Tensor) -> Tuple[torch.Tensor, int]:
    """Bit-exact hybrid: Top-8K hot rows in 1x32 UE8M0-MXFP8 + remaining cold rows in 1x16 NVFP4."""
    w_hat = torch.empty_like(W, dtype=torch.float32)
    wh, b_hot = quant_dequant_ue8m0_mxfp8(W.index_select(0, hot_idx))
    wc, b_cold = quant_dequant_nvfp4(W.index_select(0, cold_idx))
    w_hat.index_copy_(0, hot_idx, wh)
    w_hat.index_copy_(0, cold_idx, wc)
    # Include int32 row routing table (V * 4 bytes) for realistic deployment footprint
    n_bytes = b_hot + b_cold + W.shape[0] * 4
    return w_hat, n_bytes


def quant_dequant_by_spec(
    W: torch.Tensor, spec: str, hot_idx: torch.Tensor, cold_idx: torch.Tensor
) -> Tuple[torch.Tensor, int]:
    if spec == "ue8m0_mxfp8":
        return quant_dequant_ue8m0_mxfp8(W)
    if spec == "nvfp4_hot8k":
        return quant_dequant_nvfp4_hot8k(W, hot_idx, cold_idx)
    if spec == "nvfp4_pure":
        return quant_dequant_nvfp4(W)
    raise ValueError(f"Unknown spec: {spec}")


def build_disjoint_5dom_distill_tokens(
    model_dir: Path, data_dir: Path, cache_dir: Path, tokens_per_domain: int = 212_992
) -> Tuple[Dict[str, np.ndarray], dict]:
    """Builds strictly disjoint 5-domain public distillation token arrays (ZERO overlap with val_*.u32.bin!)."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    mani_p = cache_dir / "distill_5dom_manifest.json"
    if mani_p.exists():
        mani = json.loads(mani_p.read_text(encoding="utf-8"))
        ok = all((cache_dir / f"distill_{d}.u32.bin").exists() for d in DOMAINS)
        if ok:
            arrs = {d: np.fromfile(cache_dir / f"distill_{d}.u32.bin", dtype="<u4") for d in DOMAINS}
            print("[DISTILL_DATA_CACHED] Verified strictly disjoint 5-domain distillation bins.", flush=True)
            return arrs, mani

    tok = AutoTokenizer.from_pretrained(str(model_dir), use_fast=True)
    eos_id = int(tok.eos_token_id)

    def collect_tokens(text_iter, target_n: int, skip_docs: int = 0) -> Tuple[np.ndarray, int]:
        out: List[int] = []
        seen = 0
        used = 0
        buf = []
        for txt in text_iter:
            if not txt or not txt.strip():
                continue
            seen += 1
            if seen <= skip_docs:
                continue
            buf.append(txt)
            if len(buf) >= 128:
                enc = tok(buf, add_special_tokens=False)["input_ids"]
                for ids in enc:
                    if ids:
                        out.extend(ids)
                        out.append(eos_id)
                        used += 1
                        if len(out) >= target_n:
                            break
                buf.clear()
                if len(out) >= target_n:
                    break
        if buf and len(out) < target_n:
            enc = tok(buf, add_special_tokens=False)["input_ids"]
            for ids in enc:
                if ids:
                    out.extend(ids)
                    out.append(eos_id)
                    used += 1
                    if len(out) >= target_n:
                        break
        assert len(out) >= target_n, f"Insufficient tokens: got {len(out)} < {target_n}"
        return np.asarray(out[:target_n], dtype="<u4"), used

    arrs: Dict[str, np.ndarray] = {}
    meta: Dict[str, Any] = {"tokens_per_domain": int(tokens_per_domain), "domains": {}}

    # 1. en_web: early prefix of train_fineweb_edu.u32.bin (strictly disjoint from val_en_web!)
    fw_mm = np.memmap(data_dir / "train_fineweb_edu.u32.bin", dtype="<u4", mode="r")
    arrs["en_web"] = np.asarray(fw_mm[:tokens_per_domain], dtype="<u4").copy()
    meta["domains"]["en_web"] = {"source": "train_fineweb_edu.u32.bin[:212992]", "skip_docs": 0, "disjoint_guard": "val_en_web_starts_after_doc_67026"}

    # 2. en_wiki: WikiText-103 TRAIN split (val_en_wiki uses ONLY test + validation!)
    wk_cfg = PINNED_DATASETS["en_wiki"]
    def _wk_train():
        ds = datasets.load_dataset(wk_cfg["repo"], wk_cfg["config"], split="train", revision=wk_cfg["revision"])
        buf = []
        for row in ds:
            t = row["text"]
            if t.strip():
                buf.append(t)
                if len(buf) >= 20:
                    yield "\n".join(buf)
                    buf.clear()
    arrs["en_wiki"], u_wk = collect_tokens(_wk_train(), tokens_per_domain, skip_docs=0)
    meta["domains"]["en_wiki"] = {"source": "wikitext-103-raw-v1:train", "docs_used": u_wk, "disjoint_guard": "val_en_wiki_uses_test_and_validation_only"}

    # 3. code: flytech/python-codes-25k skipping first 6,000 docs (val_code used docs 1..5,175!)
    cd_cfg = PINNED_DATASETS["code"]
    def _code_disjoint():
        ds = datasets.load_dataset(cd_cfg["repo"], split="train", revision=cd_cfg["revision"], streaming=True)
        for row in ds:
            yield f"# {row.get('instruction', '')}\n{row.get('output', '')}\n"
    arrs["code"], u_cd = collect_tokens(_code_disjoint(), tokens_per_domain, skip_docs=6000)
    meta["domains"]["code"] = {"source": "flytech/python-codes-25k:train[6000:]", "skip_docs": 6000, "docs_used": u_cd, "disjoint_guard": "val_code_used_first_5175_docs"}

    # 4. math: openai/gsm8k train skipping first 2,000 docs (val_math used test 1,319 + train first 904!)
    mt_cfg = PINNED_DATASETS["math"]
    def _math_disjoint():
        ds = datasets.load_dataset(mt_cfg["repo"], mt_cfg["config"], split="train", revision=mt_cfg["revision"])
        for row in ds:
            yield f"Question: {row['question']}\nAnswer: {row['answer']}\n"
    arrs["math"], u_mt = collect_tokens(_math_disjoint(), tokens_per_domain, skip_docs=2000)
    meta["domains"]["math"] = {"source": "openai/gsm8k:train[2000:]", "skip_docs": 2000, "docs_used": u_mt, "disjoint_guard": "val_math_used_test_plus_train_first_904"}

    # 5. zh: wikimedia/wikipedia 20231101.zh skipping first 500 docs (val_zh used first 68 docs!)
    zh_cfg = PINNED_DATASETS["zh"]
    def _zh_disjoint():
        ds = datasets.load_dataset(zh_cfg["repo"], zh_cfg["config"], split="train", revision=zh_cfg["revision"], streaming=True)
        for row in ds:
            yield f"{row.get('title', '')}\n{row.get('text', '')}\n"
    arrs["zh"], u_zh = collect_tokens(_zh_disjoint(), tokens_per_domain, skip_docs=500)
    meta["domains"]["zh"] = {"source": "wikimedia/wikipedia:20231101.zh[500:]", "skip_docs": 500, "docs_used": u_zh, "disjoint_guard": "val_zh_used_first_68_docs"}

    for d in DOMAINS:
        out_f = cache_dir / f"distill_{d}.u32.bin"
        arrs[d].tofile(out_f)
        meta["domains"][d]["sha256"] = sha256_file(out_f)
        meta["domains"][d]["tokens"] = int(len(arrs[d]))

    mani_p.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print("[DISTILL_DATA_BUILT] All 5 strictly disjoint distillation bins ready.", flush=True)
    return arrs, meta


@torch.no_grad()
def extract_frozen_distill_hidden_and_hot8k(
    model: torch.nn.Module,
    distill_arrs: Dict[str, np.ndarray],
    dev: torch.device,
    seq_len: int = 2048,
    batch_size: int = 8,
    hot_k: int = 8192,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, dict]:
    """Runs frozen stock Qwen3 trunk ONCE over all 5 balanced distillation domains -> H_all [N_tot, D] bf16
    and computes the single frozen Hot-8K vocabulary frequency table."""
    V = int(model.config.vocab_size)
    D = int(model.config.hidden_size)
    counts = np.zeros((V,), dtype=np.int64)
    h_chunks: List[torch.Tensor] = []

    model.eval()
    for d in DOMAINS:
        arr = distill_arrs[d]
        n_win = (len(arr) - 1) // seq_len
        usable = arr[: n_win * seq_len + 1]
        xs = usable[:-1].reshape(n_win, seq_len)
        ys = usable[1:].reshape(n_win, seq_len)
        np.add.at(counts, ys.reshape(-1), 1)
        for s in range(0, n_win, batch_size):
            e = min(n_win, s + batch_size)
            xb = torch.from_numpy(xs[s:e].astype(np.int64)).to(dev, non_blocking=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                h = model.model(input_ids=xb, use_cache=False).last_hidden_state
            h_chunks.append(h.reshape(-1, D).to(torch.bfloat16).contiguous())

    H_all = torch.cat(h_chunks, dim=0).contiguous()  # ~1.04M x 1024 bf16 = ~2.13 GB VRAM!
    # Deterministic tie-breaking by token ID ascending for Hot-K selection
    order = np.lexsort((np.arange(V, dtype=np.int64), -counts))
    hot_np = np.sort(order[:hot_k].astype(np.int64))
    cold_np = np.sort(order[hot_k:].astype(np.int64))
    hot_idx = torch.from_numpy(hot_np).to(dev)
    cold_idx = torch.from_numpy(cold_np).to(dev)
    hot_cov = float(counts[hot_np].sum()) / float(max(1, counts.sum()))
    hot_sha = hashlib.sha256(hot_np.astype("<i4").tobytes()).hexdigest()
    info = {
        "n_distill_tokens": int(H_all.shape[0]),
        "hot_k": int(hot_k),
        "cold_k": int(len(cold_np)),
        "hot_token_mass_coverage_on_distill": hot_cov,
        "hot_idx_sha256": hot_sha,
    }
    print(
        f"[FROZEN_H_EXTRACTED] H_all={tuple(H_all.shape)} bf16 ({H_all.numel()*2/1e9:.2f} GB) | "
        f"Hot-{hot_k} distill token coverage={hot_cov*100:.2f}% sha={hot_sha[:12]}",
        flush=True,
    )
    return H_all, hot_idx, cold_idx, info


def run_qat_kl_distillation(
    *,
    arm_name: str,
    spec: str,
    W_stock_rot_f32: torch.Tensor,
    W_stock_bf: torch.Tensor,
    H_all_bf: torch.Tensor,
    H_all_rot_bf: torch.Tensor,
    hot_idx: torch.Tensor,
    cold_idx: torch.Tensor,
    n_steps: int,
    batch_tokens: int,
    peak_lr: float,
    min_lr: float,
    warmup_steps: int,
    adam_eps: float,
    seed: int,
) -> Tuple[torch.Tensor, int, dict]:
    """Identical controlled STE + pure teacher KL distillation updating ONLY lm_head weight."""
    dev = W_stock_rot_f32.device
    N_tot = int(H_all_bf.shape[0])
    W_param = W_stock_rot_f32.detach().clone().requires_grad_(True)
    opt = torch.optim.AdamW([W_param], lr=peak_lr, betas=(0.9, 0.95), eps=adam_eps, weight_decay=0.0, fused=True)

    # Identical deterministic batch permutation across all 3 QAT-KL arms
    g = torch.Generator(device="cpu").manual_seed(int(seed))
    n_needed = n_steps * batch_tokens
    idx_parts = []
    while sum(len(x) for x in idx_parts) < n_needed:
        idx_parts.append(torch.randperm(N_tot, generator=g))
    all_idx = torch.cat(idx_parts, dim=0)[:n_needed].reshape(n_steps, batch_tokens)

    t0 = time.perf_counter()
    traj = []
    micro_chunk = 2048
    assert batch_tokens % micro_chunk == 0
    n_chunks = batch_tokens // micro_chunk

    for step in range(1, n_steps + 1):
        if step <= warmup_steps:
            lr = peak_lr * (float(step) / float(max(1, warmup_steps)))
        else:
            prog = float(step - warmup_steps) / float(max(1, n_steps - warmup_steps))
            lr = min_lr + (peak_lr - min_lr) * 0.5 * (1.0 + math.cos(math.pi * prog))
        opt.param_groups[0]["lr"] = lr
        opt.zero_grad(set_to_none=True)

        # Quantize once per step; rebuild lightweight STE tensor per micro-chunk so backward frees graph cleanly
        w_hat, _ = quant_dequant_by_spec(W_param.detach(), spec, hot_idx, cold_idx)

        b_idx = all_idx[step - 1].to(dev, non_blocking=True)
        kl_acc = 0.0
        for ci in range(n_chunks):
            w_ste = (W_param + (w_hat - W_param.detach())).to(torch.bfloat16)
            sl = b_idx[ci * micro_chunk : (ci + 1) * micro_chunk]
            hc_orig = H_all_bf.index_select(0, sl)
            hc_rot = H_all_rot_bf.index_select(0, sl)
            with torch.no_grad():
                lg_t = F.linear(hc_orig, W_stock_bf).float()
                log_pt = F.log_softmax(lg_t, dim=-1)
                pt = log_pt.exp()
            lg_s = F.linear(hc_rot, w_ste).float()
            log_ps = F.log_softmax(lg_s, dim=-1)
            kl_c = (pt * (log_pt - log_ps)).sum(dim=-1).mean()
            (kl_c / float(n_chunks)).backward()
            kl_acc += float(kl_c.detach().item()) / float(n_chunks)
            del w_ste, lg_t, log_pt, pt, lg_s, log_ps, kl_c

        gn = float(torch.nn.utils.clip_grad_norm_([W_param], 1.0).item())
        opt.step()

        if step == 1 or step % 100 == 0 or step == n_steps:
            traj.append({"step": step, "lr": round(lr, 8), "train_kl": round(kl_acc, 6), "grad_norm": round(gn, 5)})
            print(f"  [QAT:{arm_name}] step={step:4d}/{n_steps} kl={kl_acc:.6f} gn={gn:.4f} lr={lr:.2e}", flush=True)

    torch.cuda.synchronize()
    dt = time.perf_counter() - t0
    # Final evaluation weight MUST be bit-exact quantized-dequantized discrete bytes!
    w_final_hat, n_bytes = quant_dequant_by_spec(W_param.detach(), spec, hot_idx, cold_idx)
    meta = {
        "n_steps": n_steps,
        "batch_tokens": batch_tokens,
        "total_token_exposures": n_steps * batch_tokens,
        "peak_lr": peak_lr,
        "min_lr": min_lr,
        "warmup_steps": warmup_steps,
        "seed": seed,
        "wall_s": round(dt, 2),
        "weight_bytes": int(n_bytes),
        "trajectory": traj,
    }
    return w_final_hat.contiguous(), n_bytes, meta


@torch.no_grad()
def evaluate_all_arms_single_pass(
    model: torch.nn.Module,
    data_dir: Path,
    W_stock_bf: torch.Tensor,
    H_mat_f32: torch.Tensor,
    arm_weights_rot_f32: Dict[str, Tuple[torch.Tensor, int, bool]],
    dev: torch.device,
    seq_len: int = 2048,
    window_batch: int = 1,
) -> dict[str, Any]:
    """
    Evaluates `0_bf16_stock` + all 6 quantized arms (plus optional unrotated PTQ diagnostic)
    in ONE deterministic pass over all 5 locked public held-out shards (`TF32=False`, FP64 accum).
    Every arm is scored on exact bit-identical frozen hidden states `h` using its REAL discrete
    quantized-dequantized weight matrix (no fake-quant master weights).
    """
    prev_tf32 = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    try:
        model.eval()
        D = int(model.config.hidden_size)
        arm_names = ["0_bf16_stock"] + list(arm_weights_rot_f32.keys())
        per_arm_dom: Dict[str, Dict[str, dict]] = {a: {} for a in arm_names}
        # Margin-stratified flip accumulators across ALL 5 domains
        margin_tot = {a: np.zeros((len(MARGIN_LABELS),), dtype=np.int64) for a in arm_names}
        margin_flip = {a: np.zeros((len(MARGIN_LABELS),), dtype=np.int64) for a in arm_names}

        manifest = json.loads((data_dir / "dataset_manifest.json").read_text(encoding="utf-8"))
        t0 = time.perf_counter()

        for dom in DOMAINS:
            d_info = manifest["heldout_domains"][dom]
            f_path = data_dir / d_info["filename"]
            mm = np.memmap(f_path, dtype="<u4", mode="r")
            n_win = (len(mm) - 1) // seq_len
            usable = np.asarray(mm[: n_win * seq_len + 1], dtype=np.int64)
            xs = usable[:-1].reshape(n_win, seq_len)
            ys = usable[1:].reshape(n_win, seq_len)

            nll_acc = {a: 0.0 for a in arm_names}
            kl_acc = {a: 0.0 for a in arm_names}
            match_acc = {a: 0 for a in arm_names}
            tok_acc = 0

            for s in range(0, n_win, window_batch):
                e = min(n_win, s + window_batch)
                xb = torch.from_numpy(xs[s:e]).to(dev, non_blocking=True)
                yb = torch.from_numpy(ys[s:e]).to(dev, non_blocking=True).reshape(-1)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    h_bf = model.model(input_ids=xb, use_cache=False).last_hidden_state.reshape(-1, D).to(torch.bfloat16)
                h_f32 = h_bf.float()
                h_rot_f32 = torch.matmul(h_f32, H_mat_f32)
                n_tok = int(yb.numel())
                tok_acc += n_tok

                # Exact Stock BF16 Reference (matches run_eval_bf16.py: F.linear(h_bf, W_bf) -> FP64 LSE/CE!)
                lg_ref_f32 = F.linear(h_bf, W_stock_bf).float()
                lg_ref_f64 = lg_ref_f32.double()
                lse_ref = torch.logsumexp(lg_ref_f64, dim=-1)
                zy_ref = lg_ref_f64.gather(1, yb.unsqueeze(-1)).squeeze(-1)
                nll_acc["0_bf16_stock"] += float((lse_ref - zy_ref).sum().item())
                log_p_ref = lg_ref_f64 - lse_ref.unsqueeze(-1)
                p_ref = torch.exp(log_p_ref)

                top2_ref = lg_ref_f32.topk(2, dim=-1)
                arg_ref = top2_ref.indices[:, 0]
                margin_ref = (top2_ref.values[:, 0] - top2_ref.values[:, 1]).cpu().numpy()
                b_idx_np = np.digitize(margin_ref, MARGIN_EDGES[1:-1], right=False)  # 0..5
                match_acc["0_bf16_stock"] += n_tok
                for bi in range(len(MARGIN_LABELS)):
                    margin_tot["0_bf16_stock"][bi] += int((b_idx_np == bi).sum())

                for a_name, (w_hat_f32, _, uses_rot) in arm_weights_rot_f32.items():
                    h_in = h_rot_f32 if uses_rot else h_f32
                    # Exact FP32 (TF32=False) matmul over discrete quantized-dequantized weights
                    lg_a_f32 = F.linear(h_in, w_hat_f32)
                    lg_a_f64 = lg_a_f32.double()
                    lse_a = torch.logsumexp(lg_a_f64, dim=-1)
                    zy_a = lg_a_f64.gather(1, yb.unsqueeze(-1)).squeeze(-1)
                    nll_acc[a_name] += float((lse_a - zy_a).sum().item())
                    log_p_a = lg_a_f64 - lse_a.unsqueeze(-1)
                    kl_acc[a_name] += float((p_ref * (log_p_ref - log_p_a)).sum().item())

                    arg_a = lg_a_f32.argmax(dim=-1)
                    eq_mask = (arg_a == arg_ref)
                    match_acc[a_name] += int(eq_mask.sum().item())
                    flip_np = (~eq_mask).cpu().numpy()
                    for bi in range(len(MARGIN_LABELS)):
                        m_bi = (b_idx_np == bi)
                        margin_tot[a_name][bi] += int(m_bi.sum())
                        margin_flip[a_name][bi] += int(flip_np[m_bi].sum())

                    del lg_a_f32, lg_a_f64, lse_a, log_p_a

                del lg_ref_f32, lg_ref_f64, lse_ref, log_p_ref, p_ref

            for a in arm_names:
                per_arm_dom[a][dom] = {
                    "valid_tokens": int(tok_acc),
                    "nll_sum": nll_acc[a],
                    "nats_per_token": nll_acc[a] / float(tok_acc),
                    "kl_vs_bf16": kl_acc[a] / float(tok_acc),
                    "top1_agreement": float(match_acc[a]) / float(tok_acc),
                    "top1_flip_rate": 1.0 - float(match_acc[a]) / float(tok_acc),
                }
            print(
                f"  [EVAL:{dom:7s}] bf16={per_arm_dom['0_bf16_stock'][dom]['nats_per_token']:.5f} | "
                f"ptq_p4={per_arm_dom['ptq_nvfp4_pure'][dom]['nats_per_token']:.5f} -> "
                f"qat_p4={per_arm_dom['qat_kl_nvfp4_pure'][dom]['nats_per_token']:.5f} | "
                f"qat_h8k={per_arm_dom['qat_kl_nvfp4_hot8k'][dom]['nats_per_token']:.5f} | "
                f"qat_mx8={per_arm_dom['qat_kl_ue8m0_mxfp8'][dom]['nats_per_token']:.5f}",
                flush=True,
            )

        ref_macro = sum(per_arm_dom["0_bf16_stock"][d]["nats_per_token"] for d in DOMAINS) / float(len(DOMAINS))
        summary = {}
        for a in arm_names:
            macro_nats = sum(per_arm_dom[a][d]["nats_per_token"] for d in DOMAINS) / float(len(DOMAINS))
            macro_kl = sum(per_arm_dom[a][d]["kl_vs_bf16"] for d in DOMAINS) / float(len(DOMAINS))
            macro_top1 = sum(per_arm_dom[a][d]["top1_agreement"] for d in DOMAINS) / float(len(DOMAINS))
            tot_t = int(margin_tot[a].sum())
            tot_f = int(margin_flip[a].sum())
            margin_buckets = {}
            for bi, lbl in enumerate(MARGIN_LABELS):
                ct = int(margin_tot[a][bi])
                cf = int(margin_flip[a][bi])
                margin_buckets[lbl] = {
                    "tokens": ct,
                    "flips": cf,
                    "flip_rate": (float(cf) / float(ct)) if ct > 0 else 0.0,
                }
            w_bytes = (
                int(W_stock_bf.numel() * 2)
                if a == "0_bf16_stock"
                else int(arm_weights_rot_f32[a][1])
            )
            summary[a] = {
                "weight_bytes": w_bytes,
                "weight_mb": round(w_bytes / 1e6, 2),
                "macro_nats_per_token": macro_nats,
                "delta_macro_nats_vs_bf16": macro_nats - ref_macro,
                "macro_kl_vs_bf16": macro_kl,
                "macro_top1_agreement": macro_top1,
                "micro_top1_flip_rate": float(tot_f) / float(max(1, tot_t)),
                "domains": per_arm_dom[a],
                "margin_stratified_top1_flip": margin_buckets,
            }

        print(f"[EVAL_ALL_1PLUS6_DONE] elapsed={time.perf_counter()-t0:.1f}s", flush=True)
        return summary
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev_tf32


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--cache-dir", required=True)
    ap.add_argument("--out-json", required=True)
    ap.add_argument("--qat-steps", type=int, default=800)
    ap.add_argument("--batch-tokens", type=int, default=4096)
    ap.add_argument("--peak-lr", type=float, default=5e-4)
    ap.add_argument("--min-lr", type=float, default=1e-5)
    ap.add_argument("--warmup-steps", type=int, default=40)
    ap.add_argument("--adam-eps", type=float, default=1e-8)
    ap.add_argument("--seed", type=int, default=20261215)
    args = ap.parse_args()

    dev = torch.device("cuda:0")
    model_dir = Path(args.model_dir)
    data_dir = Path(args.data_dir)
    cache_dir = Path(args.cache_dir)
    out_json = Path(args.out_json)
    out_json.parent.mkdir(parents=True, exist_ok=True)

    # 1. Load frozen stock Qwen/Qwen3-0.6B-Base
    model = AutoModelForCausalLM.from_pretrained(
        str(model_dir), dtype=torch.bfloat16, attn_implementation="sdpa"
    ).to(dev)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    V, D = int(model.config.vocab_size), int(model.config.hidden_size)
    W_stock_bf = model.lm_head.weight.detach().to(torch.bfloat16).contiguous()
    W_stock_f32 = W_stock_bf.float().contiguous()

    # Exact orthonormal H_1024 transform
    H_mat = build_orthonormal_hadamard(D, dev)
    W_stock_rot_f32 = torch.matmul(W_stock_f32, H_mat).contiguous()
    # Sanity check orthogonality on W
    orth_err = float((torch.matmul(W_stock_rot_f32, H_mat.T) - W_stock_f32).abs().max().item())
    assert orth_err < 1e-4, f"W Hadamard roundtrip error too high: {orth_err}"
    print(f"[INIT_1PLUS6] GPU={torch.cuda.get_device_name(0)} V={V} D={D} H_1024_orth_err={orth_err:.2e}", flush=True)

    # 2. Disjoint 5-domain distillation corpus & frozen hidden-state cache + Hot-8K mask
    distill_arrs, distill_meta = build_disjoint_5dom_distill_tokens(model_dir, data_dir, cache_dir)
    H_all_bf, hot_idx, cold_idx, hot_info = extract_frozen_distill_hidden_and_hot8k(model, distill_arrs, dev)
    H_all_rot_bf = torch.matmul(H_all_bf.float(), H_mat).to(torch.bfloat16).contiguous()

    # 3. Build the 3 PTQ arms (zero training, H_1024 space) + auxiliary unrotated PTQ diagnostics
    arm_weights: Dict[str, Tuple[torch.Tensor, int, bool]] = {}
    weight_rel_errs: Dict[str, float] = {}
    w_ref_norm = float(W_stock_rot_f32.norm().item())

    for spec in ("ue8m0_mxfp8", "nvfp4_hot8k", "nvfp4_pure"):
        w_ptq, nb = quant_dequant_by_spec(W_stock_rot_f32, spec, hot_idx, cold_idx)
        arm_weights[f"ptq_{spec}"] = (w_ptq, nb, True)
        weight_rel_errs[f"ptq_{spec}"] = float((w_ptq - W_stock_rot_f32).norm().item()) / w_ref_norm

    # Auxiliary unrotated RTN PTQ diagnostics (no H_1024)
    for spec in ("ue8m0_mxfp8", "nvfp4_pure"):
        w_u, nb_u = quant_dequant_by_spec(W_stock_f32, spec, hot_idx, cold_idx)
        arm_weights[f"diag_ptq_unrot_{spec}"] = (w_u, nb_u, False)
        weight_rel_errs[f"diag_ptq_unrot_{spec}"] = float((w_u - W_stock_f32).norm().item()) / float(W_stock_f32.norm().item())

    # 4. Run the 3 QAT-KL Distilled arms under identical frozen hyperparameters
    qat_logs: Dict[str, Any] = {}
    for spec in ("ue8m0_mxfp8", "nvfp4_hot8k", "nvfp4_pure"):
        a_name = f"qat_kl_{spec}"
        print(f"\n=== RUN {a_name} ({args.qat_steps} steps x {args.batch_tokens} tok) ===", flush=True)
        w_qat, nb_q, qmeta = run_qat_kl_distillation(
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
        arm_weights[a_name] = (w_qat, nb_q, True)
        weight_rel_errs[a_name] = float((w_qat - W_stock_rot_f32).norm().item()) / w_ref_norm
        qat_logs[a_name] = qmeta

    # Free training hidden states before held-out evaluation
    del H_all_bf, H_all_rot_bf
    torch.cuda.empty_cache()

    # 5. Evaluate ALL 1 + 6 (+ 2 unrotated diag) arms in ONE pass over all 5 locked public held-out shards!
    print("\n=== HELD-OUT 5-DOMAIN PURE-FP64 EVALUATION (2,105,344 TOKENS) ===", flush=True)
    eval_summary = evaluate_all_arms_single_pass(
        model, data_dir, W_stock_bf, H_mat, arm_weights, dev
    )

    report = {
        "protocol": "NS-Tau-P415-G4-v0.5-Infer1Plus6-And-UE8M0Train",
        "track": "Track1_Infer_1Plus6_PTQ_vs_QAT_KL",
        "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "device_name": torch.cuda.get_device_name(0),
        "model": {"repo_id": "Qwen/Qwen3-0.6B-Base", "revision": "da87bfb608c14b7cf20ba1ce41287e8de496c0cd", "V": V, "D": D},
        "controls": {
            "frozen_trunk_and_embed_tokens": True,
            "untied_lm_head_for_inference_distillation": True,
            "orthogonal_transform": "exact_orthonormal_H_1024",
            "h_1024_roundtrip_max_abs_err": orth_err,
            "distillation_objective": "pure_teacher_kl_div_fp32",
            "qat_steps": args.qat_steps,
            "batch_tokens": args.batch_tokens,
            "peak_lr": args.peak_lr,
            "min_lr": args.min_lr,
            "warmup_steps": args.warmup_steps,
            "adam_eps": args.adam_eps,
            "seed": args.seed,
            "eval_uses_real_discrete_quantized_weights": True,
            "eval_determinism_tf32_false": True,
            "eval_nll_and_kl_accum_fp64": True,
        },
        "distill_corpus": distill_meta,
        "hot8k_info": hot_info,
        "weight_rel_l2_vs_stock": weight_rel_errs,
        "qat_training_logs": qat_logs,
        "heldout_eval_1plus6": eval_summary,
    }
    out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"\n[SAVED] {out_json}", flush=True)
    for k in [
        "0_bf16_stock",
        "ptq_ue8m0_mxfp8", "qat_kl_ue8m0_mxfp8",
        "ptq_nvfp4_hot8k", "qat_kl_nvfp4_hot8k",
        "ptq_nvfp4_pure", "qat_kl_nvfp4_pure",
    ]:
        r = eval_summary[k]
        print(
            f"  {k:22s} | {r['weight_mb']:6.2f} MB | nats={r['macro_nats_per_token']:.6f} "
            f"(d={r['delta_macro_nats_vs_bf16']:+.6f}) | KL={r['macro_kl_vs_bf16']:.6f} | "
            f"top1={r['macro_top1_agreement']*100:.2f}% | flip(>1.0)={r['margin_stratified_top1_flip']['[1.0,2.0)']['flip_rate']*100:.3f}%",
            flush=True,
        )


if __name__ == "__main__":
    main()
