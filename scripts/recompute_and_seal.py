#!/usr/bin/env python3
"""
Seals `audit/SHA256SUMS.txt` over all immutable prereg + raw X/Y/ablation/hardware evidence
AND builds the physically isolated `audit/r1_blind_bundle/` directory for R1 Blind Review!
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        while True:
            b = f.read(8 * 1024 * 1024)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--private-dir", default=str(REPO_ROOT.parent / "p415_private_owner_only"))
    args = ap.parse_args()

    audit = REPO_ROOT / "audit"
    audit.mkdir(parents=True, exist_ok=True)

    rel_list = []
    for sub in ["prereg", "hardware", "ablation", "X", "Y"]:
        d = REPO_ROOT / sub
        if not d.exists():
            continue
        for fp in sorted(d.rglob("*")):
            if fp.is_file() and not fp.name.endswith((".pt", ".npz")):
                rel_list.append(fp.relative_to(REPO_ROOT).as_posix())

    lines = [f"{sha256_file(REPO_ROOT / rel)}  {rel}" for rel in rel_list]
    sums_p = audit / "SHA256SUMS.txt"
    sums_p.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[SEALED] {sums_p} ({len(lines)} files, sha={sha256_file(sums_p)[:12]})", flush=True)

    # Physically isolated R1 Blind Bundle OUTSIDE repo (never committed to git)
    bundle = Path(args.private_dir) / "r1_blind_bundle"
    if bundle.exists():
        shutil.rmtree(bundle)
    bundle.mkdir(parents=True, exist_ok=True)

    shutil.copytree(REPO_ROOT / "prereg", bundle / "prereg")
    c0_ev = REPO_ROOT / "hardware" / "c0_baseline_eval.jsonl"
    if c0_ev.exists():
        (bundle / "hardware").mkdir(parents=True, exist_ok=True)
        shutil.copyfile(c0_ev, bundle / "hardware" / "c0_baseline_eval.jsonl")

    blind_lines = []
    for arm in ("X", "Y"):
        src_d = REPO_ROOT / arm
        dst_d = bundle / arm
        dst_d.mkdir(parents=True, exist_ok=True)
        for fn in ["eval.jsonl", "snapshot_index.jsonl", "attempt_ledger.jsonl"]:
            if (src_d / fn).exists():
                shutil.copyfile(src_d / fn, dst_d / fn)
                blind_lines.append(f"{sha256_file(dst_d / fn)}  {arm}/{fn}")
        if (src_d / "run.json").exists():
            rm = json.loads((src_d / "run.json").read_text(encoding="utf-8"))
            rm_b = {k: v for k, v in rm.items() if k not in ("elapsed_total_s", "start_utc", "end_utc", "device_pseudonym")}
            (dst_d / "run_blind.json").write_text(json.dumps(rm_b, indent=2) + "\n", encoding="utf-8")
            blind_lines.append(f"{sha256_file(dst_d / 'run_blind.json')}  {arm}/run_blind.json")
        if (src_d / "updates.jsonl").exists():
            out_u = []
            for ln in (src_d / "updates.jsonl").read_text(encoding="utf-8").splitlines():
                if not ln.strip():
                    continue
                row = json.loads(ln)
                for k in ("elapsed_wall_s", "elapsed_gpu_ms", "utc"):
                    row.pop(k, None)
                out_u.append(json.dumps(row, ensure_ascii=False))
            (dst_d / "updates_blind.jsonl").write_text("\n".join(out_u) + "\n", encoding="utf-8")
            blind_lines.append(f"{sha256_file(dst_d / 'updates_blind.jsonl')}  {arm}/updates_blind.jsonl")

    (bundle / "BLIND_SHA256SUMS.txt").write_text("\n".join(blind_lines) + "\n", encoding="utf-8")
    shutil.copyfile(sums_p, bundle / "CANONICAL_SHA256SUMS.txt")
    print(f"[R1_BLIND_BUNDLE_READY] {bundle}", flush=True)


if __name__ == "__main__":
    main()
