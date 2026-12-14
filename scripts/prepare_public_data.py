#!/usr/bin/env python3
"""
Deterministic 100% Public Dataset Builder for Qwen/Qwen3-0.6B-Base Paired Study.

Downloads pinned HuggingFace dataset revisions (zero private data), tokenizes with
`Qwen/Qwen3-0.6B-Base` (pinned revision `da87bfb608c14b7cf20ba1ce41287e8de496c0cd`),
and writes read-only little-endian `uint32` token streams:
  - `train_fineweb_edu.u32.bin`: 70,000,000 tokens from `HuggingFaceFW/fineweb-edu` (`sample-10BT`)
  - 5 strictly disjoint public held-out validation domains (`val_*.u32.bin`):
      * `en_wiki`: `Salesforce/wikitext` (`wikitext-103-raw-v1`, test + validation)
      * `en_web` : `HuggingFaceFW/fineweb-edu` (`sample-10BT`, strictly AFTER training docs!)
      * `code`   : `flytech/python-codes-25k` (deterministic prefix)
      * `math`   : `openai/gsm8k` (`main`, test split + tail of train if needed)
      * `zh`     : `wikimedia/wikipedia` (`20231101.zh`, deterministic prefix)

Records exact SHA-256, token counts, document counts, and UTF-8 byte counts into
`dataset_manifest.json` and marks all `.bin` files read-only (`0444`).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
from pathlib import Path

import datasets
import numpy as np
from transformers import AutoTokenizer

PINNED_MODEL_REPO = "Qwen/Qwen3-0.6B-Base"
PINNED_MODEL_REV = "da87bfb608c14b7cf20ba1ce41287e8de496c0cd"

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
        "split": "test",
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
        "split": "test",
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


def tokenize_stream_to_u32(
    text_iter,
    tok,
    eos_id: int,
    target_tokens: int,
    out_path: Path,
    batch_docs: int = 256,
) -> dict:
    """Streams texts -> tokenizes deterministically with EOS separator -> writes exact uint32 bin."""
    t0 = time.perf_counter()
    if out_path.exists():
        os.chmod(out_path, 0o644)
        out_path.unlink()
    tmp = out_path.with_suffix(".bin.part")
    total_toks = 0
    total_docs = 0
    total_utf8_bytes = 0
    buf_texts = []

    with tmp.open("wb") as f:
        for txt in text_iter:
            if not txt or not txt.strip():
                continue
            buf_texts.append(txt)
            if len(buf_texts) >= batch_docs:
                enc = tok(buf_texts, add_special_tokens=False)["input_ids"]
                chunks = []
                for s_txt, ids in zip(buf_texts, enc):
                    if not ids:
                        continue
                    ids_eos = ids + [eos_id]
                    chunks.extend(ids_eos)
                    total_docs += 1
                    total_utf8_bytes += len(s_txt.encode("utf-8"))
                    if total_toks + len(chunks) >= target_tokens:
                        break
                arr = np.asarray(chunks, dtype="<u4")
                f.write(arr.tobytes())
                total_toks += len(arr)
                buf_texts.clear()
                if total_toks >= target_tokens:
                    break

        if buf_texts and total_toks < target_tokens:
            enc = tok(buf_texts, add_special_tokens=False)["input_ids"]
            chunks = []
            for s_txt, ids in zip(buf_texts, enc):
                if not ids:
                    continue
                chunks.extend(ids + [eos_id])
                total_docs += 1
                total_utf8_bytes += len(s_txt.encode("utf-8"))
                if total_toks + len(chunks) >= target_tokens:
                    break
            arr = np.asarray(chunks, dtype="<u4")
            f.write(arr.tobytes())
            total_toks += len(arr)

    os.replace(tmp, out_path)
    os.chmod(out_path, 0o444)
    mm = np.memmap(out_path, dtype="<u4", mode="r")
    assert len(mm) == total_toks and int(mm.max()) < 151936
    dt = time.perf_counter() - t0
    sha = sha256_file(out_path)
    print(
        f"[DATA_BUILT] {out_path.name}: toks={total_toks:,} docs={total_docs:,} "
        f"bpt={total_utf8_bytes/max(1,total_toks):.4f} sha={sha[:12]} ({dt:.1f}s)",
        flush=True,
    )
    return {
        "filename": out_path.name,
        "tokens": int(total_toks),
        "docs": int(total_docs),
        "utf8_bytes_full_slice": int(total_utf8_bytes),
        "utf8_bytes_per_token_full_slice": float(total_utf8_bytes) / float(max(1, total_toks)),
        "bytes": int(out_path.stat().st_size),
        "sha256": sha,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--train-tokens", type=int, default=70_000_000)
    ap.add_argument("--val-tokens-per-domain", type=int, default=420_000)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    mani_p = out_dir / "dataset_manifest.json"
    if mani_p.exists():
        existing = json.loads(mani_p.read_text(encoding="utf-8"))
        # Verify all files exist and match manifest SHA-256
        all_ok = (out_dir / existing["train"]["filename"]).exists() and sha256_file(out_dir / existing["train"]["filename"]) == existing["train"]["sha256"]
        for d, info in existing["heldout_domains"].items():
            fp = out_dir / info["filename"]
            if not fp.exists() or sha256_file(fp) != info["sha256"]:
                all_ok = False
        if all_ok:
            print("[DATA_CACHE_VERIFIED] All public uint32 bins present and SHA-verified!", flush=True)
            return

    tok = AutoTokenizer.from_pretrained(str(args.model_dir), use_fast=True)
    eos_id = int(tok.eos_token_id)
    assert eos_id >= 0 and eos_id < 151936

    # 1. FineWeb-Edu: stream ONCE -> first `train_tokens` go to train_fineweb_edu.u32.bin,
    #    then skip a 100-doc safety buffer and take `val_tokens_per_domain` for strictly disjoint `val_en_web`!
    fw_cfg = PINNED_DATASETS["fineweb_edu"]
    fw_ds = datasets.load_dataset(
        fw_cfg["repo"], fw_cfg["config"], split=fw_cfg["split"], revision=fw_cfg["revision"], streaming=True
    )
    fw_iter = iter(fw_ds)

    def _fw_texts():
        for row in fw_iter:
            yield row["text"]

    train_info = tokenize_stream_to_u32(
        _fw_texts(), tok, eos_id, args.train_tokens, out_dir / "train_fineweb_edu.u32.bin", batch_docs=512
    )
    train_info["source"] = fw_cfg

    # Skip 100 documents as disjointness guard before held-out en_web!
    for _ in range(100):
        try:
            next(fw_iter)
        except StopIteration:
            break
    val_en_web = tokenize_stream_to_u32(
        _fw_texts(), tok, eos_id, args.val_tokens_per_domain, out_dir / "val_en_web.u32.bin", batch_docs=128
    )
    val_en_web["source"] = {**fw_cfg, "disjoint_after_train_docs": train_info["docs"] + 100}

    # 2. val_en_wiki: WikiText-103 test + validation
    wk_cfg = PINNED_DATASETS["en_wiki"]
    def _wk_texts():
        for sp in ("test", "validation"):
            ds = datasets.load_dataset(wk_cfg["repo"], wk_cfg["config"], split=sp, revision=wk_cfg["revision"])
            # Join contiguous article paragraphs into non-empty chunks
            buf = []
            for row in ds:
                t = row["text"]
                if t.strip():
                    buf.append(t)
                    if len(buf) >= 20:
                        yield "\n".join(buf)
                        buf.clear()
            if buf:
                yield "\n".join(buf)

    val_en_wiki = tokenize_stream_to_u32(
        _wk_texts(), tok, eos_id, args.val_tokens_per_domain, out_dir / "val_en_wiki.u32.bin", batch_docs=64
    )
    val_en_wiki["source"] = {**wk_cfg, "splits": ["test", "validation"]}

    # 3. val_code: flytech/python-codes-25k
    cd_cfg = PINNED_DATASETS["code"]
    def _code_texts():
        ds = datasets.load_dataset(cd_cfg["repo"], split=cd_cfg["split"], revision=cd_cfg["revision"], streaming=True)
        for row in ds:
            yield f"# {row.get('instruction', '')}\n{row.get('output', '')}\n"

    val_code = tokenize_stream_to_u32(
        _code_texts(), tok, eos_id, args.val_tokens_per_domain, out_dir / "val_code.u32.bin", batch_docs=128
    )
    val_code["source"] = cd_cfg

    # 4. val_math: openai/gsm8k test (+ deterministic prefix of train to reach >= 300K tokens cleanly)
    mt_cfg = PINNED_DATASETS["math"]
    def _math_texts():
        for sp in ("test", "train"):
            ds = datasets.load_dataset(mt_cfg["repo"], mt_cfg["config"], split=sp, revision=mt_cfg["revision"])
            for row in ds:
                yield f"Question: {row['question']}\nAnswer: {row['answer']}\n"

    val_math = tokenize_stream_to_u32(
        _math_texts(), tok, eos_id, args.val_tokens_per_domain, out_dir / "val_math.u32.bin", batch_docs=128
    )
    val_math["source"] = {**mt_cfg, "splits": ["test", "train_prefix_for_eval_only"]}

    # 5. val_zh: wikimedia/wikipedia 20231101.zh
    zh_cfg = PINNED_DATASETS["zh"]
    def _zh_texts():
        ds = datasets.load_dataset(zh_cfg["repo"], zh_cfg["config"], split=zh_cfg["split"], revision=zh_cfg["revision"], streaming=True)
        for row in ds:
            yield f"{row.get('title', '')}\n{row.get('text', '')}\n"

    val_zh = tokenize_stream_to_u32(
        _zh_texts(), tok, eos_id, args.val_tokens_per_domain, out_dir / "val_zh.u32.bin", batch_docs=128
    )
    val_zh["source"] = zh_cfg

    manifest = {
        "fmt": "spike_split_public_dataset_manifest_v1",
        "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "tokenizer_repo": PINNED_MODEL_REPO,
        "tokenizer_revision": PINNED_MODEL_REV,
        "eos_token_id": eos_id,
        "dtype": "uint32_le",
        "train": train_info,
        "heldout_domains": {
            "en_wiki": val_en_wiki,
            "en_web": val_en_web,
            "code": val_code,
            "math": val_math,
            "zh": val_zh,
        },
    }
    mani_p.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"[DATASET_MANIFEST_SAVED] {mani_p}", flush=True)
    os._exit(0)


if __name__ == "__main__":
    main()
