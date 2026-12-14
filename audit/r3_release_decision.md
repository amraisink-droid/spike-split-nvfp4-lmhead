# Independent R3 Pre-GitHub Release Audit Decision Report

- **Repository:** `spike-split-nvfp4-lmhead`
- **Study / Protocol ID:** `NS-Tau-P415-G4-v0.4-Public-Qwen3-Res2`
- **Pair ID:** `qwen3_06b_pair_002_res2_single_g4_seed20261214`
- **Auditor Role:** Independent R3 Pre-GitHub Release Auditor (`gemini-4-neon`, strictly read-only over all repository files; authored only `audit/r3_release_decision.md`)
- **Audit Date (UTC):** `2026-12-15`
- **Files Audited:** `69` pre-existing repository files across `csrc/`, `spike_split_lmhead/`, `scripts/`, `prereg/`, `hardware/`, `ablation/`, `X/`, `Y/`, `audit/`, `studies/v031_1stage_pilot_negative/`, `README.md`, `.gitignore`, and `LICENSE`

---

## 1. Zero-Leakage Security, Privacy, IP & Artifact Hygiene Scan — PASS

Executed an exhaustive Python regex and filesystem scan across all `69 / 69` repository files (all UTF-8 text; `0` non-UTF-8 files):

| Scan Category | Scope | Raw Hits | Verified Leakage / Blocking Hits | Result |
|---|---|---:|---:|---|
| Private / proprietary backbone identifiers | All `69` files (case-insensitive) | `0` | **`0`** | **PASS** |
| Credentials, API tokens & secrets (GitHub PATs, HuggingFace tokens, Bearer/JWT, OAuth/client secrets, cloud/API keys, private key blocks) | All `69` files | `7` benign non-secret substring matches\* | **`0`** | **PASS** |
| Infrastructure & host leakage (Colab hosts, raw GPU UUIDs, hostnames, Windows/macOS/Linux absolute user paths) | All `69` files | `0` | **`0`** | **PASS** |
| Forbidden binary / build artifacts (`*.pt`, `*.bin`, `*.npz`, `*.so`, `*.pyc`, `*.pyo`, `*.o`) | All `69` files | `0` | **`0`** | **PASS** |
| Oversized files (`> 25 MB`) | All `69` files (largest: `Y/micros.jsonl`, `4,179,821` bytes / `3.99 MB`) | `0` | **`0`** | **PASS** |

\* *Benign substring audit:* All `7` raw substring matches in the credential regex were manually inspected and confirmed non-secrets: `6` occurrences of public metadata JSON keys `"public_hf_repo"` / `"public_hf_revision"` in `prereg/manifest.json`, `scripts/build_prereg.py`, and `studies/v031_1stage_pilot_negative/prereg/manifest.json`, plus `1` documentation reference to the R0 regex check list in `audit/r0_signoff.md` line 90. Zero actual tokens or secrets exist anywhere in the repository.

### Repository Configuration & Licensing Hygiene
- **`.gitignore`:** Verified present and explicitly excludes `__pycache__/`, `*.py[cod]`, `*.so`, `*.o`, `*.pt`, `*.pt.tmp`, `*.bin`, `*.npz`, `.DS_Store`, `*.log`, `build/`, `dist/`, and `*.egg-info/`.
- **`LICENSE`:** Verified valid **Apache License, Version 2.0, January 2004** (all 9 Terms and Conditions sections intact, `119` lines).

---

## 2. Cryptographic Integrity & End-to-End Audit Chain Completeness — PASS

Independently recomputed SHA-256 digests directly from raw bytes on disk for every sealed artifact and source file:

- **`audit/SHA256SUMS.txt`:** **`25 / 25`** entries match disk byte-for-byte (`0` mismatches, `0` missing files).
- **`prereg/manifest.json["sources"]["source_files_sha256"]`:** **`13 / 13`** immutable CUDA C++ and Python source files match disk byte-for-byte (`0` mismatches, `0` missing files).
- **`prereg/prereg_SHA256SUMS.txt`:** **`6 / 6`** pre-registration files match disk byte-for-byte (`0` mismatches).
- **Prior Signed Audit Chain Continuity:**
  - `audit/r0_signoff.md`: Present and consistent — signed `R0_VERDICT: PASS`.
  - `audit/r1_blind_decision.md`: Present and consistent — signed `R1_BLIND_INTEGRITY_VERDICT: PASS`, `R1_PAIRED_CLOSENESS_64M_BOTH_ASSIGNMENTS: PASS`, `R1_BASELINE_VS_C0_SANITY_GUARD: TRIGGERED_EXPLORATORY_QUALIFICATION`.
  - `audit/r2_engineering_unblind_decision.md`: Present and consistent — signed `R2_ENGINEERING_RECEIPTS_VERDICT: PASS`, `R2_SPEED_GATE_VERDICT: PASS`, `R2_UNBLINDING_COMMIT_VERDICT: PASS`.

---

## 3. `README.md` Claim Grading (E0/E1/E2), Numerical Verification & Reproducibility Audit — PASS

### 3.1 Independent Numerical Cross-Check Against Raw Artifacts
Every numerical table and metric in `README.md` was independently recomputed from raw JSON/JSONL artifacts and verified exact to reported precision (`0` discrepancies):

- **§1.1 Same-Card 5-Block `ABBA/BAAB` Timing (`ablation/timing.jsonl`):**
  - `head_only_frozen`: Arm A median `116,020 tok/s` (`141.22 ms`), Arm B median `455,123 tok/s` (`36.00 ms`), `p50(B/A) = 3.920581x` (`[3.916555x, 3.972035x]`, `5/5 > 1.0`), peak alloc VRAM `-6.73 GB` (`16.911 -> 10.180 GB`), `0` fallbacks. Exact match.
  - `e2e_fixed_segment`: Arm A median `24,224 tok/s`, Arm B median `28,696 tok/s`, `p50(B/A) = 1.184731x` (`+18.5%`, `[1.180594x, 1.184983x]`, `5/5 > 1.0`), peak alloc VRAM `-6.73 GB` (`62.842 -> 56.111 GB`), `0` fallbacks. Exact match.
  - Uncontrolled `61 -> 488` wall times (`X/run.json`, `Y/run.json`): `2,390.885 s` (`39.85 min`) vs `2,025.905 s` (`33.77 min`), ratio `1.1802x`. Exact match.
- **§1.2 Paired `0M -> 64M` Held-Out Pure-BF16 Evaluation (`X/eval.jsonl`, `Y/eval.jsonl`):**
  - All 5 milestones (`0M`, `8M`, `16M`, `32M`, `64M`), update counts (`0`, `61`, `122`, `244`, `488`), valid token counts (`0` -> `63,963,136`), macro means, `B - A` deltas (`8M: +0.000735`, `16M: +0.000585`, `32M: -0.002124`, `64M: -0.003340`), max domain deltas (`64M: +0.001282` on `zh`), and all 25 per-domain `B - A` cells match raw JSONL records to the last reported decimal digit.
  - `Arm A vs C0` (`+0.0429`, `+0.0667`, `+0.0799`, `+0.0874`) and `Arm B vs C0` (`+0.0436` to `+0.0840`) drift figures and `en_web` `64M` parity (`2.5700` / `2.5693` vs `C0 2.5693`) match exact recomputation.
- **§2.1–§2.2 Operator Gates & Archived Negative `v0.3.1` Contrast (`ablation/operator_gate.jsonl`, `studies/v031_1stage_pilot_negative/`):**
  - `21 / 21` `operator_gate.jsonl` records have `gate_pass == true`.
  - Weight reconstruction `rel_l2` (`0.09541 -> 0.00869`, `10.98x` reduction), decoded FP64 zero-sum residuals (`5.29e-8` `R`, `5.14e-8` `C`, shared-scale diagnostic `0.257`), coherent `dH` bias (`0.0379–0.0529` vs BF16 `0.0600–0.0861`), `P1_COHERENT_CROSS_TOKEN_BIAS` (`global_596m_grad_cos = 0.9936`), Update-1 trunk `grad_norm` ratio (`v0.3.1: 1.2091` vs `v0.4: 1.0015`), `8M` macro gap (`v0.3.1: +0.073110`, `zh: +0.102382` vs `v0.4: +0.000735`, `99.5x` smaller), and `e2e_fixed_segment` `p50` (`v0.3.1: 1.1923x` vs `v0.4: 1.1847x`) all match raw logs.
  - §6.4 finite-precision disclosure (`~1.4%` per-token `dH` rel L2, `~2.9–3.5%` `dW` rel L2) matches `real_main_b0/b1/b2` (`dH: 0.01380–0.01466`, `dW: 0.02873–0.03505`).
- **§5 Hardware/Software Requirements (`hardware/g4_1_p0_probe.json`):** `NVIDIA RTX PRO 6000 Blackwell Server Edition`, `sm_120a`, `96 GB`, CUDA `13.0`, cuBLASLt `130101`, PyTorch `2.14.1+cu130` match probe metadata.

### 3.2 Strict E0/E1/E2 Claim Compliance
- **Zero hype or unsupported claims:** No lossless, SOTA, multi-seed, multi-card, long-horizon (`>64M`), or cross-architecture/non-Blackwell transfer claims exist anywhere in `README.md`.
- **Prominent Exploratory Quality Qualification:** Both the top-of-page callout (line 5), §1.2 (line 35), and §6.1 (line 139) prominently and accurately disclose the `Arm A vs C0` out-of-distribution drift sanity guard trigger and the binding `prereg/protocol.md` §5 downgrade to **exploratory** quality qualification.
- **Honest Negative Pilot Disclosure:** §2.2 explicitly documents the failed `v0.3.1` 1-stage `8M` pilot (`+0.073110 nats/tok`, `+20.9%` Update-1 `grad_norm` inflation) and links directly to the verbatim archive in `studies/v031_1stage_pilot_negative/`.

### 3.3 Markdown Link & CLI Reproducibility Verification
- **Relative Markdown Links:** All `14 / 14` relative links in `README.md` resolve to existing repository paths (`ablation/timing.jsonl`, `X/eval.jsonl`, `Y/eval.jsonl`, `studies/v031_1stage_pilot_negative/`, `audit/r0_signoff.md`, `prereg/manifest.json`, `ablation/operator_gate.jsonl`, `audit/r1_blind_decision.md`, `audit/r2_engineering_unblind_decision.md`, `audit/SHA256SUMS.txt`, `audit/r3_release_decision.md`, `hardware/dataset_manifest.json`, `LICENSE`).
- **CLI Commands & `argparse` Parity (`README.md` §5):**
  - `scripts/verify_synthetic.py`: Zero required CLI flags — exact match.
  - `scripts/prepare_public_data.py`: `--model-dir`, `--out-dir` match required `argparse` definitions — exact match.
  - `scripts/run_p1_gates.py`: `--model-dir`, `--train-bin`, `--out-dir` match required `argparse` definitions — exact match.
  - `scripts/run_timing_abba.py`: `--model-dir`, `--train-bin`, `--out-jsonl`, `--card-pseudonym`, `--n-blocks` match `argparse` definitions — exact match.
  - `sha256sum -c audit/SHA256SUMS.txt`: Verified `25 / 25` POSIX relative paths match disk byte-for-byte.

---

## 4. Signed Pre-GitHub Release Verdict

All security, privacy, IP hygiene, artifact cleanliness, cryptographic integrity, audit-chain continuity, numerical accuracy, E0/E1/E2 claim-grading, link-resolution, and CLI reproducibility gates are satisfied with zero blocking issues.

R3_VERDICT: PASS
