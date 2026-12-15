# Pre-Registered Protocol v0.6: Controlled `1 + 6` Downstream Benchmark Suite (`MMLU`, `C-Eval`, `ARC-Challenge`, `GSM8K`) with 3-Seed QAT-KL & Paired Statistical Tests

**Protocol ID:** `NS-Tau-P415-G4-v0.6-Downstream-1Plus6`  
**Additive Companion To:** Sealed `v0.4` (`25/25` hashes in `audit/SHA256SUMS.txt`) and sealed `v0.5` (`16/16` hashes in `studies/v05_infer_1plus6_and_mxfp8_ue8m0/audit/SHA256SUMS.txt`). All prior sealed files remain 100% byte-for-byte untouched.  
**Base Model:** Public `Qwen/Qwen3-0.6B-Base` pinned to HuggingFace commit `da87bfb608c14b7cf20ba1ce41287e8de496c0cd` (`D=1024, V=151936, L=28`).  
**Date:** 2026-12-15

---

## 1. Arms & Multi-Seed Statistical Design (`1 + 3 PTQ + 3×3 QAT-KL = 13` Primary Arms)

To avoid wasting compute re-running deterministic greedy evaluations (`variance = 0`), multi-seed replication is applied where true stochasticity exists (**QAT-KL mini-batch distillation optimization**), paired with exact per-question statistical testing across every benchmark:

| Group | Arm IDs | Runs / Seeds | Format & Adaptation |
|---|---|---|---|
| **Stock Reference (1)** | `0_bf16_stock` | 1 (deterministic) | Untouched stock BF16 `lm_head.weight` (`311.16 MB`) |
| **Zero-Training PTQ (3)** | `ptq_ue8m0_mxfp8`, `ptq_nvfp4_hot8k`, `ptq_nvfp4_pure` | 1 each (deterministic) | Bit-exact discrete quantization in orthonormal `H_1024` space |
| **QAT-KL Distilled (3 × 3 seeds)** | `qat_kl_ue8m0_mxfp8`, `qat_kl_nvfp4_hot8k`, `qat_kl_nvfp4_pure` | **3 independent seeds** (`20261215`, `20261216`, `20261217`) | Identical calibrated STE + pure teacher KL (`800` steps, `batch=4096`, `AdamW lr=3e-5 -> 1e-6, warmup=40, eps=1e-6`), evaluated with **real discrete quantized-dequantized weights** |
| **Auxiliary Unrotated PTQ (2)** | `diag_ptq_unrot_ue8m0_mxfp8`, `diag_ptq_unrot_nvfp4_pure` | 1 each (deterministic) | Direct drop-in quantization without `H_1024` (scored on all MC tasks + `GSM8K`) |

---

## 2. Benchmark Suite & Strict Contamination Classification

| Benchmark | Public HF Source | Split / Count | Shot / Decoding | Contamination Scope vs Distill Corpus |
|---|---|---|---|---|
| **`MMLU`** | `cais/mmlu` (`all`) | `test` (`14,042` Qs, 57 subjects; `dev` for 5-shot) | `5-shot` exact last-token choice log-likelihood (`A/B/C/D`) | **Strict Pure OOD** (`0` overlap) |
| **`C-Eval`** | `ceval/ceval-exam` (52 subjects) | `val` (`1,346` Qs; `dev` for 5-shot; HF `test` labels are hidden) | `5-shot` exact last-token choice log-likelihood (`A/B/C/D`) | **Strict Pure OOD** (`0` overlap) |
| **`ARC-Challenge`** | `allenai/ai2_arc` (`ARC-Challenge`) | `test` (`1,172` Qs; `train` for 25-shot) | `25-shot` exact multi-token length-normalized completion log-likelihood (`acc_norm`) | **Strict Pure OOD** (`0` overlap) |
| **`GSM8K`** | `openai/gsm8k` (`main`) | `test` (`1,319` Qs) | Standard `8-shot` CoT **greedy autoregressive generation** (`temperature=0`, `max_new_tokens=512`, stop on `\nQuestion:` / EOS) | **Strict 0-Overlap In-Domain Test** (disjoint from `train[2000:]` distill slice; explicitly labeled In-Domain, NOT OOD) |

---

## 3. Exact Paired Statistical Methodology

For every arm and every benchmark (and each of the 3 QAT-KL seeds individually plus their 3-seed `mean ± std`):
1. **Exact Accuracy & Delta:** `acc`, `delta_vs_bf16 = acc - acc_bf16` (in percentage points, `pp`).
2. **Per-Question Contingency Table vs `0_bf16_stock`:** `(n_11: both right, n_10: bf16-only drop, n_01: arm-only gain, n_00: both wrong)`.
3. **Two-Sided Exact McNemar p-Value:** Exact binomial test on discordant pairs `n_10` vs `n_01` (`p_mcnemar`).
4. **10,000× Paired Bootstrap 95% CI:** Deterministic (`seed=20261215`) paired resampling over the `N` questions yielding exact `[ci95_lo, ci95_hi]` for `delta_vs_bf16`.
5. **Determinism & Scope Disclosure:**
   - All log-likelihood evaluations (`MMLU`, `C-Eval`, `ARC-Challenge`) run with `TF32=False` and FP64/FP32 exact scoring on bit-identical frozen stock BF16 hidden states; `GSM8K` runs genuine independent autoregressive greedy decoding per arm (capturing multi-step token-flip error compounding).
   - Scope remains **isolated untied LM-Head inference quantization** on `Qwen/Qwen3-0.6B-Base` (no claim of whole-network quantization or lossless equivalence).
