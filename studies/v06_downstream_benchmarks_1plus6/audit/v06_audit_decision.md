# Independent Audit Decision — `v0.6` Controlled `1 + 6` Downstream Benchmark Suite (`NS-Tau-P415-G4-v0.6-Downstream-1Plus6`)

**Auditor:** `gemini-4-neon` (Independent, Strictly Read-Only Scientific & Software Auditor)  
**Target Release Candidate:** `v0.6` (`studies/v06_downstream_benchmarks_1plus6/`, `scripts/run_v06_downstream_1plus6.py`, `README.md`)  
**Scope:** Additive companion downstream benchmark evaluation (`MMLU`, `C-Eval`, `ARC-Challenge`, `GSM8K`) with 3-seed QAT-KL and paired statistical testing on `Qwen/Qwen3-0.6B-Base@da87bfb608c14b7cf20ba1ce41287e8de496c0cd`, alongside integrity verification of sealed `v0.4` and `v0.5` artifacts.

---

## 1. Hash Integrity (`HASH_INTEGRITY`) — `PASS`

Independently computed SHA-256 digests in Python for every entry across all three cryptographic manifests:

| Release | Manifest Path | Verified / Expected | Result |
|---|---|---:|---|
| `v0.4` | `audit/SHA256SUMS.txt` | `25 / 25` | `PASS` (0 mismatches, 0 missing) |
| `v0.5` | `studies/v05_infer_1plus6_and_mxfp8_ue8m0/audit/SHA256SUMS.txt` | `16 / 16` | `PASS` (0 mismatches, 0 missing) |
| `v0.6` | `studies/v06_downstream_benchmarks_1plus6/audit/SHA256SUMS.txt` | `4 / 4` | `PASS` (0 mismatches, 0 missing) |

All 45 sealed files across `v0.4`, `v0.5`, and `v0.6` match their recorded SHA-256 digests byte-for-byte. Prior sealed artifacts remain 100% untouched.

---

## 2. Evaluation Script Scientific & Engineering Audit (`SCRIPT_AUDIT`) — `PASS`

Inspected `scripts/run_v06_downstream_1plus6.py`, its imported distillation/quantization library `scripts/run_infer_1plus6_qat_distill.py`, and `studies/v06_downstream_benchmarks_1plus6/prereg/spec_v06.md`:

1. **Zero Train/Test Leakage & Exact Dataset Splits / Seed Control:**
   - QAT-KL calibration corpus (`build_disjoint_5dom_distill_tokens` in `scripts/run_infer_1plus6_qat_distill.py:183–294`) draws strictly from `train_fineweb_edu.u32.bin[:212992]`, `Salesforce/wikitext` (`wikitext-103-raw-v1:train`), `flytech/python-codes-25k:train[6000:]`, `openai/gsm8k:train[2000:]`, and `wikimedia/wikipedia:20231101.zh[500:]` (`1,054,720` usable `seq_len=2048` tokens, pinned HF revisions).
   - Held-out evaluation splits in `scripts/run_v06_downstream_1plus6.py`:
     - `MMLU` (`:275–298`): `cais/mmlu` (`all`), `dev` for 5-shot exemplars, `test` (`14,042` Qs) for scoring — strict pure OOD (`0` overlap).
     - `C-Eval` (`:301–327`): `ceval/ceval-exam` (52 subjects), `dev` for 5-shot exemplars, `val` (`1,346` Qs; HF `test` labels hidden) for scoring — strict pure OOD (`0` overlap).
     - `ARC-Challenge` (`:331–493`): `allenai/ai2_arc` (`ARC-Challenge`), 25-shot exemplars sampled from `train` via `PCG64(20261215)`, `test` (`1,172` Qs) for scoring — strict pure OOD (`0` overlap).
     - `GSM8K` (`:513–614`): `openai/gsm8k` (`main`), standard 8-shot CoT exemplars (`GSM8K_8SHOT_EXEMPLARS`, disjoint from `test` and `train[2000:]`), `test` (`1,319` Qs) for greedy autoregressive generation — explicitly classified as `strict_zero_overlap_in_domain_test` (not OOD).
   - 3-seed control (`--seeds` default `20261215,20261216,20261217`): each seed initializes a fresh `W_param = W_stock_rot_f32.detach().clone()` and an independent CPU `torch.Generator().manual_seed(int(seed))` for QAT-KL batch permutation (`scripts/run_infer_1plus6_qat_distill.py:373–382`).
2. **Real Discrete Quantized Weights, Autocast Guard, `TF32=False`, & Untied `lm_head`:**
   - Every PTQ arm (`scripts/run_v06_downstream_1plus6.py:696–701`) and every QAT-KL arm (`scripts/run_infer_1plus6_qat_distill.py:430`) returns bit-exact discrete quantized-dequantized weights (`quant_dequant_by_spec`), never continuous FP32 master weights or STE pass-through tensors.
   - `QuantizedLMHeadModule.forward()` (`scripts/run_v06_downstream_1plus6.py:504–509`) is decorated with `@torch.amp.autocast("cuda", enabled=False)`, ensuring exact FP32 rotation and `F.linear(xf, self.w_hat_f32)` inside `model.generate()`'s BF16 autocast block.
   - `torch.backends.cuda.matmul.allow_tf32 = False` is enforced (with `try...finally` restoration) across all three evaluators (`:239–240`, `:431–432`, `:543–544`).
   - `model.lm_head` is replaced as an untied module per arm during `GSM8K` and restored in `finally`, while `model.model.embed_tokens.weight` is verified byte-identical before and after generation via SHA-256 (`:539–541`, `:611–614`).
3. **Statistical Methods:**
   - `exact_mcnemar_two_sided_p(n10, n01)` (`:85–99`) implements the exact two-sided binomial test on discordant pairs `k = min(n10, n01)` out of `n = n10 + n01` using log-gamma and log-sum-exp stabilization (`p = 1.0` when `n == 0`), matching an independent exact integer `math.comb` implementation to `< 1e-15`.
   - `paired_stats_vs_ref` (`:102–140`) computes exact paired differences `diff = (a - r).astype(np.float64)` and 10,000× deterministic paired bootstrap 95% CIs (`PCG64(20261215)`).
   - `aggregate_3seed_qat` (`:617–646`) computes sample mean and sample standard deviation (`ddof=1`) across the 3 seeds.
4. **Reproducibility & Path Hygiene:**
   - All filesystem locations (`--model-dir`, `--data-dir`, `--cache-dir`, `--out-json`) are required CLI arguments (`:651–654`); zero hardcoded local, personal, or notebook paths exist.
   - *Non-blocking cosmetic note:* `eval_arc_challenge_25shot` (`:339`) has a 2-tuple return type hint while returning a 4-tuple, with zero runtime or numerical impact.

---

## 3. Independent Raw-Array Recomputation (`RAW_RECOMPUTE`) — `PASS`

Loaded `studies/v06_downstream_benchmarks_1plus6/per_question_correct.npz` (`75` binary `int8` arrays: `5` metrics × `15` arms) and `studies/v06_downstream_benchmarks_1plus6/downstream_1plus6_report.json` in Python and independently recomputed every statistic:

- **Exact Question Counts Verified:** `mmlu_5shot = 14,042`, `ceval_5shot = 1,346`, `arc_challenge_25shot_norm = 1,172`, `arc_challenge_25shot_raw = 1,172`, `gsm8k_8shot_greedy = 1,319` (`17,879` total questions across the 4 benchmarks).
- **Zero Discrepancies (`0` mismatches `> 1e-6`):** Across all `75` per-arm records and all `15` 3-seed QAT-KL aggregates (`ddof=1` sample std), every `n`, `correct`, `acc`, `acc_pct`, `delta_vs_bf16_pp`, contingency count (`n11, n10, n01, n00`), `exact_agree_rate`, exact two-sided McNemar `p` (verified against exact integer `math.comb`), 10,000× paired bootstrap 95% CI, and 3-seed `mean / std / min / max / min_mcnemar_p` agrees with `downstream_1plus6_report.json` within `< 1e-6`.
- **Top-8K Single-Token MC Identity Verified:** `np.array_equal` confirms `ptq_nvfp4_hot8k == ptq_ue8m0_mxfp8` bit-for-bit on both `mmlu_5shot` (`True`) and `ceval_5shot` (`True`).

### Independently Recomputed `v0.6` Summary Table (`per_question_correct.npz`)

| Arm | `MMLU` (`N=14,042`) | `C-Eval` (`N=1,346`) | `ARC-C norm` (`N=1,172`) | `ARC-C raw` (`N=1,172`) | `GSM8K` (`N=1,319`) |
|---|---:|---:|---:|---:|---:|
| `0_bf16_stock` | `52.40%` (`+0.00pp`) | `56.17%` (`+0.00pp`) | `44.71%` (`+0.00pp`) | `40.78%` (`+0.00pp`) | `58.38%` (`+0.00pp`) |
| `diag_ptq_unrot_ue8m0_mxfp8` | `52.12%` (`-0.28pp`, `p=0.2120`) | `56.24%` (`+0.07pp`, `p=1.0000`) | `44.97%` (`+0.26pp`, `p=0.6636`) | `40.96%` (`+0.17pp`, `p=0.8450`) | `57.85%` (`-0.53pp`, `p=0.5546`) |
| `ptq_ue8m0_mxfp8` | `52.56%` (`+0.16pp`, `p=0.4184`) | `55.50%` (`-0.67pp`, `p=0.2624`) | `45.56%` (`+0.85pp`, `p=0.0309`) | `40.78%` (`+0.00pp`, `p=1.0000`) | `57.24%` (`-1.14pp`, `p=0.1329`) |
| `qat_kl_ue8m0_mxfp8` (3-seed) | `52.45% ± 0.04%` (`+0.05pp`, `min_p=0.4453`) | `56.29% ± 0.48%` (`+0.12pp`, `min_p=0.2110`) | `45.02% ± 0.05%` (`+0.31pp`, `min_p=0.2891`) | `40.73% ± 0.05%` (`-0.06pp`, `min_p=1.0000`) | `57.59% ± 0.75%` (`-0.78pp`, `min_p=0.0396`) |
| `ptq_nvfp4_hot8k` | `52.56%` (`+0.16pp`, `p=0.4184`) | `55.50%` (`-0.67pp`, `p=0.2624`) | `44.80%` (`+0.09pp`, `p=1.0000`) | `39.93%` (`-0.85pp`, `p=0.1839`) | `56.94%` (`-1.44pp`, `p=0.0785`) |
| `qat_kl_nvfp4_hot8k` (3-seed) | `52.50% ± 0.08%` (`+0.10pp`, `min_p=0.2203`) | `56.22% ± 0.19%` (`+0.05pp`, `min_p=0.7111`) | `44.57% ± 0.13%` (`-0.14pp`, `min_p=0.6476`) | `40.39% ± 0.18%` (`-0.40pp`, `min_p=0.2295`) | `57.75% ± 0.48%` (`-0.63pp`, `min_p=0.2185`) |
| `diag_ptq_unrot_nvfp4_pure` | `51.82%` (`-0.58pp`, `p=0.0553`) | `55.65%` (`-0.52pp`, `p=0.6575`) | `44.97%` (`+0.26pp`, `p=0.8099`) | `40.44%` (`-0.34pp`, `p=0.7239`) | `56.94%` (`-1.44pp`, `p=0.2018`) |
| `ptq_nvfp4_pure` | `51.82%` (`-0.58pp`, `p=0.0606`) | `56.46%` (`+0.30pp`, `p=0.7926`) | `44.88%` (`+0.17pp`, `p=0.8957`) | `40.61%` (`-0.17pp`, `p=0.9050`) | `57.16%` (`-1.21pp`, `p=0.2765`) |
| `qat_kl_nvfp4_pure` (3-seed) | `52.26% ± 0.33%` (`-0.14pp`, `min_p=0.0332`) | `55.65% ± 0.58%` (`-0.52pp`, `min_p=0.2807`) | `44.54% ± 0.51%` (`-0.17pp`, `min_p=0.2153`) | `40.56% ± 0.42%` (`-0.23pp`, `min_p=0.4408`) | `56.56% ± 0.15%` (`-1.82pp`, `min_p=0.0210`) |

---

## 4. README Number & Claim Calibration Audit (`README_AUDIT`) — `PASS`

Reviewed `README.md` in full and inspected `git diff README.md` against the sealed `v0.5` baseline:

1. **Exact Numeric Consistency:**
   - **Table 2.2 (`README.md:91–99`):** Every accuracy, 3-seed `mean ± std`, `delta_vs_bf16_pp`, `p` / `min_p`, and `GSM8K` exact-text match rate (`100.0%`, `33.8%`, `43.7%`, `52.5%` [`52.489%`], `39.6%`, `46.1%` [`46.146%`], `8.0%`, `9.6%`, `24.2%` [`24.160%`]) matches `downstream_1plus6_report.json` and the `.npz` recomputation to all displayed decimal places with exact signs.
   - **Prose Metrics (`README.md:8`, `:104–108`):** Verified `17,879` total questions, `311.16 -> 160.44 / 92.06 / 87.52 MB`, `3.38x` compression (`3.3802x`), `1.74x` (`1.7429x`), `+4.54 MB` (`4.5399 MB`), `-82` net `MMLU` questions (`891 - 973`), `+0.81 pp` recovery (`0.8087 pp`), `qat_kl_ue8m0_mxfp8` `GSM8K` seeds `[58.45%, 57.24%, 57.09%]` and `47.5%` trajectory divergence (`100% - 52.489% = 47.511%`), and `qat_kl_nvfp4_pure` `-1.82 ± 0.15 pp` (`min_p = 0.021`).
   - **Amdahl Decomposition (`README.md:23`, `:131`, `:133`):** Verified `533.4 ms` (`79.06% -> 79.1%`) of `674.7 ms`, `0 ms` ceiling `1.2649x -> 1.265x`, `141.3 / 3.931 = 35.95 ms -> 35.9 ms`, `128.0 / 22.6 = 5.664x -> 5.66x` backward speedup, and `74.59% -> 74.6%` Amdahl ceiling capture.
   - **Prior `v0.4` / `v0.5` Numbers:** `git diff README.md` confirms zero accidental corruption of any sealed `v0.4` or `v0.5` timing, memory, 64M NLL, or 1+6 NLL/KL/flip figures.
2. **Scientific Framing & Honesty:**
   - Training backward stability (`v0.4`/`v0.5` Track 2) is cleanly separated from post-hoc inference PTQ/QAT-KL head replacement (`v0.5` Track 1 / `v0.6`) in `README.md:5–8` and Sections 1 vs 2.
   - Low-precision quantization is explicitly framed as inherently lossy (no "lossless" claims; explicitly attributes tiny negative NLL or small positive benchmark jitter to finite-sample/stochastic variance around BF16).
   - Both the negative finding (`qat_kl_nvfp4_pure` `GSM8K` `-1.82 ± 0.15 pp`, `min_p = 0.021`, `24.2%` exact text match in `README.md:99` and `README.md:108`) and the single-token MC `Hot-8K` artifact (`ptq_nvfp4_hot8k == ptq_ue8m0_mxfp8` on `MMLU`/`C-Eval` in `README.md:101`) are transparently disclosed.

---

## 5. Public Release Hygiene & Zero-Leakage Scan (`HYGIENE_SCAN`) — `PASS`

Scanned all `92` tracked and untracked text, code, markdown, JSON/JSONL, and configuration files across the repository (excluding `.git/`):

- **Windows Drive Paths, UNC Paths, Local User Home Paths, & Unix Absolute Workspace Paths:** `0` hits across all `92` files.
- **Secrets, API Tokens, Private Keys, Emails, Private IPs, UUIDs, & SSH/SCP Targets:** `0` hits across all `92` files.
- **External URLs:** Only the standard Apache License 2.0 header URL in `LICENSE:3`; `0` remote notebook or private host URLs in any code, study, or documentation file.
- **`v0.6` Release Delta (`scripts/run_v06_downstream_1plus6.py`, `studies/v06_downstream_benchmarks_1plus6/**`, `README.md`):** `0` hygiene hits across all patterns. *(Note: the sealed prior audit `studies/v05_infer_1plus6_and_mxfp8_ue8m0/audit/v05_audit_decision.md:122–123` names its own historical scan-pattern labels in prose, with `0` actual leaked paths, identifiers, or hosts anywhere in the repository.)*

---

**Signed:** `gemini-4-neon` (Independent Read-Only Scientific & Software Auditor)

HASH_INTEGRITY: PASS
SCRIPT_AUDIT: PASS
RAW_RECOMPUTE: PASS
README_AUDIT: PASS
HYGIENE_SCAN: PASS
V06_AUDIT_VERDICT: PASS
