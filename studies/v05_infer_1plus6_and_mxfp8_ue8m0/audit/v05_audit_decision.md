# Independent Scientific & Engineering Audit Report — spike-split-nvfp4-lmhead (v0.5)

- **Repository / Release:** `spike-split-nvfp4-lmhead` (`v0.5`, additive companion to sealed `v0.4`)
- **Audit Scope:** Cryptographic hash integrity (`v0.4` + re-sealed `v0.5`), adversarial CUDA/PTX/Python code and data-disjointness audit, independent raw-log numerical recomputation against [`README.md`](<README.md>), scientific honesty & PTX bottleneck disclosure verification, and full repository release-hygiene & zero-leakage scan
- **Audit Mode:** Strictly read-only (`0` repository files modified by auditor)
- **Audit Date (UTC):** `2026-12-15`
- **Auditor:** Independent Adversarial Scientific & Engineering Auditor (`gemini-4-neon`)

---

## 1. Cryptographic Hash Integrity (`v0.4` + Re-Sealed `v0.5`) — `PASS`

All cryptographic digests were independently recomputed directly from raw file bytes on disk:

- **`v0.4` Sealed Artifact Manifest ([`audit/SHA256SUMS.txt`](<audit/SHA256SUMS.txt>)):** **`25 / 25` OK (`0` mismatches, `0` missing)** — all `v0.4` `prereg/`, `hardware/`, `ablation/`, `X/`, and `Y/` artifacts remain 100% byte-for-byte untouched.
- **`v0.4` Locked Source Manifest ([`prereg/manifest.json`](<prereg/manifest.json>)):** **`13 / 13` OK (`0` mismatches)** across all locked `v0.4` CUDA C++ and Python source files (`csrc/spike_split_nvfp4.cuh`, `csrc/launch.h`, `csrc/launch.cu`, `csrc/bindings.cpp`, `spike_split_lmhead/__init__.py`, `spike_split_lmhead/ops.py`, `spike_split_lmhead/adapter.py`, `scripts/prepare_public_data.py`, `scripts/run_p1_gates.py`, `scripts/run_timing_abba.py`, `scripts/run_paired_train.py`, `scripts/run_eval_bf16.py`, `scripts/verify_synthetic.py`).
- **`v0.5` Re-Sealed Additive Manifest ([`studies/v05_infer_1plus6_and_mxfp8_ue8m0/audit/SHA256SUMS.txt`](<studies/v05_infer_1plus6_and_mxfp8_ue8m0/audit/SHA256SUMS.txt>)):** **`16 / 16` OK (`0` mismatches, `0` missing)** covering all 5 additive `UE8M0-MXFP8` kernel/wrapper files, both `v0.5` study scripts, `spec_v05.md`, `distill_5dom_manifest.json`, both Track 1 JSON reports, and all 5 Track 2 JSON/JSONL logs.

---

## 2. Adversarial Code & Data-Disjointness Audit — `PASS`

### 2.1 `UE8M0-MXFP8` CUDA/PTX Kernels & cuBLASLt Bindings

Inspected [`csrc/spike_split_mxfp8_ue8m0.cuh`](<csrc/spike_split_mxfp8_ue8m0.cuh>), [`csrc/mxfp8_launch.h`](<csrc/mxfp8_launch.h>), [`csrc/mxfp8_launch.cu`](<csrc/mxfp8_launch.cu>), [`csrc/mxfp8_bindings.cpp`](<csrc/mxfp8_bindings.cpp>), and [`spike_split_lmhead/mxfp8_ops.py`](<spike_split_lmhead/mxfp8_ops.py>):

- **UE8M0 Power-of-Two Round-Up (`ue8m0_scale_from_amax`, [`csrc/spike_split_mxfp8_ue8m0.cuh:56–73`](<csrc/spike_split_mxfp8_ue8m0.cuh#L56-L73>)):** Guards `!(amax > 1e-35f)` (safely trapping both near-zero and `NaN` via negated comparison -> `e_u8=127, scale=1.0f, inv_scale=0.0f`). Computes `need = fmaxf(amax * (1.0f / 448.0f), 0x1p-126f)` and `e = (bits + 0x7FFFFFu) >> 23`, clamped to `[1, 253]`. Both `scale = 2^(e-127)` and `inv_scale = 2^(127-e)` are guaranteed exact normal FP32 powers of two (`scale * inv_scale == 1.0f`), enforcing $224 d < \text{amax} \le 448 d$ with zero E4M3 overflow or `NaN`.
- **Inline-PTX E4M3 Conversion (`ptx_cvt_e4m3x2` / `ptx_e4m3x2_to_f32x2`, [`csrc/spike_split_mxfp8_ue8m0.cuh:75–98`](<csrc/spike_split_mxfp8_ue8m0.cuh#L75-L98>)):** `cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2` passes `hi` in `%1` (high byte `[15:8]`) and `lo` in `%2` (low byte `[7:0]`), matching little-endian layout and `cvt.rn.f16x2.e4m3x2` decode; `satfinite` prevents E4M3 NaN emission. Verified empirically on Blackwell hardware in Gate 0 (`gemm_vs_fp64_decoded_rel_l2 = 1.453e-8`).
- **`128x4` Scale Swizzle (`cu_swizzle_128x4`, [`csrc/spike_split_mxfp8_ue8m0.cuh:38–46`](<csrc/spike_split_mxfp8_ue8m0.cuh#L38-L46>)):** `((((r_tile * n_kt + k_tile) * 32 + r_32) * 4 + r_q4) * 4 + k_4)` matches Blackwell cuBLASLt `VEC32_UE8M0` scale layout across `Q`, `QT`, and `XT`.
- **Exact Top-3 Spike Selection & FP64 Dual Zero-Sum ([`csrc/spike_split_mxfp8_ue8m0.cuh:103–454`](<csrc/spike_split_mxfp8_ue8m0.cuh#L103-L454>), [`530–644`](<csrc/spike_split_mxfp8_ue8m0.cuh#L530-L644>)):** Pass 1 maintains `Top3` so `tail_lmax = (y == fin.i1) ? fin.v2 : fin.v1` is exact regardless of whether `y` coincides with `top1` or `top2`. Pass 2 stages exact FP32 tails in `sm_q[64][65]` (zero FP16 underflow, zero bank conflicts) and accumulates independent FP64 mass sums `q_sum_r_f64` (for `dH`) and `q_sum_c_f64` (for `dW`) from decoded E4M3 values, achieving `7.752e-8` / `7.183e-8` max decoded zero-sum residuals across all 4,096 rows.
- **cuBLASLt `VEC32_UE8M0` Alignment & Safety ([`csrc/mxfp8_launch.cu`](<csrc/mxfp8_launch.cu>), [`csrc/mxfp8_bindings.cpp`](<csrc/mxfp8_bindings.cpp>)):** Enforces `M % 128 == 0`, `N % 128 == 0`, `K % 128 == 0`, contiguous `uint8`, 16-byte pointer alignment (`check_aligned16`), exact scale buffer sizes (`M * (K / 32)` and `N * (K / 32)`), col-major operand/scale swap, `beta ∈ {0, 1}`, defensive zero-memset on `beta == 0`, and `thread_local` plan caching. Invalid targets (`y < 0 || y >= V`) cleanly zero outputs and skip spike updates.

### 2.2 Track 1 Strict 0-Overlap Disjointness & Real-Discrete-Weight Evaluation

Cross-checked [`scripts/run_infer_1plus6_qat_distill.py`](<scripts/run_infer_1plus6_qat_distill.py>) and [`studies/v05_infer_1plus6_and_mxfp8_ue8m0/distill_5dom_manifest.json`](<studies/v05_infer_1plus6_and_mxfp8_ue8m0/distill_5dom_manifest.json>) against [`scripts/prepare_public_data.py`](<scripts/prepare_public_data.py>) and [`hardware/dataset_manifest.json`](<hardware/dataset_manifest.json>):

| Domain | Held-Out Val Source ([`hardware/dataset_manifest.json`](<hardware/dataset_manifest.json>)) | Distill Source ([`distill_5dom_manifest.json`](<studies/v05_infer_1plus6_and_mxfp8_ue8m0/distill_5dom_manifest.json>)) | Overlap Verification |
|---|---|---|---|
| `en_web` | `fineweb-edu` (`sample-10BT`) strictly after doc `67,026` (`66,926` train docs + `100`-doc guard) | `train_fineweb_edu.u32.bin[:212992]` (early prefix of `70M`-tok train bin) | **Strict 0 overlap** |
| `en_wiki` | `wikitext-103-raw-v1` `test` + `validation` splits (`204` docs) | `wikitext-103-raw-v1` `train` split (`101` docs) | **Strict 0 overlap** |
| `code` | `flytech/python-codes-25k` `train` docs `1..5,175` | `flytech/python-codes-25k` `train[6000:]` (`skip_docs=6000`, `1,925` docs) | **Strict 0 overlap** (`825`-doc safety gap) |
| `math` | `openai/gsm8k` `test` (`1,319`) + `train` docs `1..904` (`2,223` total) | `openai/gsm8k` `train[2000:]` (`skip_docs=2000`, `1,176` docs) | **Strict 0 overlap** (`1,096`-doc safety gap) |
| `zh` | `wikimedia/wikipedia` `20231101.zh` docs `1..68` | `wikimedia/wikipedia` `20231101.zh[500:]` (`skip_docs=500`, `46` docs) | **Strict 0 overlap** (`432`-doc safety gap) |

- **Real Discrete Quantized-Dequantized Weights:** Both PTQ ([`scripts/run_infer_1plus6_qat_distill.py:653`](<scripts/run_infer_1plus6_qat_distill.py#L653>)) and QAT-KL ([`scripts/run_infer_1plus6_qat_distill.py:430`](<scripts/run_infer_1plus6_qat_distill.py#L430>)) evaluate weights reconstructed from discrete `float8_e4m3fn` + power-of-two `UE8M0` scales and/or discrete IEEE ties-to-even `E2M1` + `UE4M3` + `g_scale` bytes (never fake-quant master weights).
- **Determinism & Precision:** `evaluate_all_arms_single_pass` ([`scripts/run_infer_1plus6_qat_distill.py:447–598`](<scripts/run_infer_1plus6_qat_distill.py#L447-L598>)) sets `torch.backends.cuda.matmul.allow_tf32 = False`, accumulates NLL and KL in FP64 (`double()`), and evaluates all `1 + 6` (+ `2` unrotated diagnostic) arms in a single pass over bit-identical frozen stock BF16 hidden states.

### 2.3 Track 2 Timing & 64M Training Parity

Inspected [`scripts/run_mxfp8_ue8m0_study.py`](<scripts/run_mxfp8_ue8m0_study.py>):
- **3-Way Timing:** 5 Latin-balanced 6-slot palindrome blocks (`30` measured trials per suite, `2` trials/arm/block) with identical `W_frozen`, `h_frozen`, `e2e_batches`, `AdamW` decay/nodecay grouping, `base_state`, and locked LR schedule across `A_bf16`, `B_nvfp4_res2`, and `C_mxfp8_ue8m0`.
- **64M Training Parity:** Reuses `v0.4`'s exact `ad.build_qwen3_and_adamw(..., seed_pair=20261214)`, `DeterministicBatchPlan(micro_batch=8, seq_len=2048, ga=8, total_updates=488, seed_pair=20261214)`, `build_locked_lr_schedule(488)`, `MXFP8InstrumentedProxy`, and pure-BF16 [`scripts/run_eval_bf16.py`](<scripts/run_eval_bf16.py>).

---

## 3. Independent Raw-Log Recomputation vs [`README.md`](<README.md>) — `PASS`

### 3.1 Track 1 Recomputation ([`infer_1plus6_report.json`](<studies/v05_infer_1plus6_and_mxfp8_ue8m0/infer_1plus6_report.json>) & [`infer_1plus6_report_lr5e4_overlr_diag.json`](<studies/v05_infer_1plus6_and_mxfp8_ue8m0/infer_1plus6_report_lr5e4_overlr_diag.json>))

Recomputed all 9 arms from raw per-domain `nll_sum / valid_tokens` (`2,105,344` valid tokens; bucket counts `[0,0.25): 199,084`, `[0.25,0.5): 219,677`, `[0.5,1.0): 331,787`, `[1.0,2.0): 397,041`, `[2.0,4.0): 381,969`, `[4.0,∞): 575,786`):

| Arm | Weight MB | 5-Dom `nats/tok` | `Δ vs BF16` | `KL vs BF16` | `Top-1` Match | `[0,0.25)` | `[0.25,0.5)` | `[0.5,1.0)` | `[1.0,2.0)` | `[2.0,4.0)` | `[4.0,∞)` | Matches `README.md` §2? |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `0_bf16_stock` | `311.16` | `1.960762` | `+0.000000` | `0.000000` | `100.00%` | `0.0000%` | `0.0000%` | `0.0000%` | `0.0000%` | `0.0000%` | `0.0000%` | YES |
| `diag_ptq_unrot_ue8m0_mxfp8` | `160.44` | `1.964523` | `+0.003761` | `0.004914` | `95.64%` | `37.4179%` | `7.5511%` | `0.2366%` | `0.0000%` | `0.0000%` | `0.0000%` | YES |
| `ptq_ue8m0_mxfp8` | `160.44` | `1.963749` | `+0.002987` | `0.003230` | `96.43%` | `33.1488%` | `4.1352%` | `0.0533%` | `0.0000%` | `0.0000%` | `0.0000%` | YES |
| `qat_kl_ue8m0_mxfp8` | `160.44` | `1.961475` | `+0.000713` | `0.001232` | `97.49%` | `26.1061%` | `0.4475%` | `0.0003%` | `0.0000%` | `0.0000%` | `0.0000%` | YES |
| `ptq_nvfp4_hot8k` | `92.06` | `1.972384` | `+0.011622` | `0.011810` | `94.90%` | `37.7132%` | `10.7349%` | `2.4829%` | `0.1763%` | `0.0005%` | `0.0000%` | YES |
| `qat_kl_nvfp4_hot8k` | `92.06` | `1.962659` | `+0.001897` | `0.002948` | `96.97%` | `28.6879%` | `2.7868%` | `0.1591%` | `0.0023%` | `0.0000%` | `0.0000%` | YES |
| `diag_ptq_unrot_nvfp4_pure` | `87.52` | `2.005925` | `+0.045163` | `0.046814` | `87.60%` | `52.5145%` | `37.7149%` | `18.8760%` | `2.8511%` | `0.0147%` | `0.0000%` | YES |
| `ptq_nvfp4_pure` | `87.52` | `1.997524` | `+0.036762` | `0.035413` | `89.27%` | `50.9483%` | `34.0281%` | `13.5816%` | `1.2364%` | `0.0029%` | `0.0000%` | YES |
| `qat_kl_nvfp4_pure` | `87.52` | `1.968306` | `+0.007544` | `0.008852` | `94.31%` | `42.3560%` | `13.7060%` | `1.5923%` | `0.0199%` | `0.0000%` | `0.0000%` | YES |

- **Exact Calibrated QAT-KL Flip-Share Verification ([`README.md:89`](<README.md#L89>)):**
  - `qat_kl_ue8m0_mxfp8`: `[0, 0.25) = 51,973 / 52,957 = 98.14%` (`98.1%`); `[0, 0.5) = 52,956 / 52,957 = 100.00%`; `>= 0.5 = 1 / 1,686,583`; `>= 1.0 = 0 / 1,354,796`; `>= 2.0 = 0 / 957,755`.
  - `qat_kl_nvfp4_hot8k`: `[0, 0.25) = 57,113 / 63,772 = 89.56%` (`89.6%`); `[0, 0.5) = 63,235 / 63,772 = 99.16%`; `>= 1.0 = 9 / 1,354,796`; `>= 2.0 = 0 / 957,755`.
  - `qat_kl_nvfp4_pure`: `[0, 0.25) = 84,324 / 119,795 = 70.39%` (`70.4%`); `[0, 0.5) = 114,433 / 119,795 = 95.52%` (`>95.5%`); `>= 2.0 = 0 / 957,755`.
  - Exact match with [`README.md:86–89`](<README.md#L86-L89>).
- **Archived Over-LR Diagnostic (`lr=5e-4, eps=1e-8`):** Verified `ptq_ue8m0_mxfp8` `KL = 0.003230` -> `qat_kl_ue8m0_mxfp8` `KL = 0.010704` (`weight_rel_l2: 0.026523 -> 0.100134`, `train_kl` step `1 -> 100`: `0.003489 -> 0.098509`) and `ptq_nvfp4_hot8k` `KL = 0.011810` -> `qat_kl_nvfp4_hot8k` `KL = 0.013140`. Exact match with [`README.md:90`](<README.md#L90>) and [`spec_v05.md:92`](<studies/v05_infer_1plus6_and_mxfp8_ue8m0/prereg/spec_v05.md#L92>).

### 3.2 Track 2 Recomputation (`p1_mxfp8_gates.jsonl`, `timing_3way_abba.jsonl`, `mxfp8_train/*`, `X/eval.jsonl`, `Y/eval.jsonl`, `prereg/manifest.json`)

- **Run & Schedule Hash Parity vs `v0.4`:**
  - `batch_plan_sha256`: `ca66e791ecec5fdac81789b5f44600b579225e89616ef4965b830b7cd870433f` — exact byte-for-byte match across [`prereg/manifest.json`](<prereg/manifest.json>), [`X/run.json`](<X/run.json>), [`Y/run.json`](<Y/run.json>), and [`studies/v05_infer_1plus6_and_mxfp8_ue8m0/mxfp8_train/run.json`](<studies/v05_infer_1plus6_and_mxfp8_ue8m0/mxfp8_train/run.json>).
  - `lr_schedule_sha256`: `0a40af24f6f4ae3f31e65305b46d427ab9144d5b36644cd2fdb525996751f36c` — exact byte-for-byte match across [`prereg/manifest.json`](<prereg/manifest.json>), [`prereg/lr_schedule_488.json`](<prereg/lr_schedule_488.json>), and [`studies/v05_infer_1plus6_and_mxfp8_ue8m0/mxfp8_train/run.json`](<studies/v05_infer_1plus6_and_mxfp8_ue8m0/mxfp8_train/run.json>).
- **`updates.jsonl` Execution Integrity ([`studies/v05_infer_1plus6_and_mxfp8_ue8m0/mxfp8_train/updates.jsonl`](<studies/v05_infer_1plus6_and_mxfp8_ue8m0/mxfp8_train/updates.jsonl>)):**
  - Exactly **`488`** consecutive updates (`1..488`), `63,963,136` committed valid tokens, **`0`** non-finite losses/grad norms (`nan_or_skip_count = 0`), `dh_native_fp32 = True` and `dw_native_fp32 = True` on all `488 / 488` updates.
  - Cumulative receipts: `15,616` CE calls, **`31,232`** native-FP32 `VEC32_UE8M0` GEMMs (`15,616` `dH` + `15,616` `dW`), `mean_tps = 27,637.6 tok/s`.
- **P1 Gates ([`studies/v05_infer_1plus6_and_mxfp8_ue8m0/p1_mxfp8_gates.jsonl`](<studies/v05_infer_1plus6_and_mxfp8_ue8m0/p1_mxfp8_gates.jsonl>)):**
  - Synthetic GEMM parity vs FP64: `1.453e-8`; static `W` quant `rel_l2 = 0.026609` (`2.66%`); `dH rel_l2 = 0.006299..0.006755` (`cos = 0.999977..0.999980`); `dW rel_l2 = 0.005195..0.006389`; coherent `dH` bias `= 0.087390..0.104943` (`mxfp8_coh_bias_le_008 = false` on all 3 batches, vs BF16 `0.060009..0.086077`); Update-1 `grad_norm` ratio `= 1.012356` (`+1.24%`); FP64 decoded zero-sum max residual `= 7.752e-8` (`dH`) / `7.183e-8` (`dW`). Exact match with [`README.md:52–56`](<README.md#L52-L56>).
- **Raw `timing_trial` Recomputation ([`studies/v05_infer_1plus6_and_mxfp8_ue8m0/timing_3way_abba.jsonl`](<studies/v05_infer_1plus6_and_mxfp8_ue8m0/timing_3way_abba.jsonl>)):**
  - `head_only_frozen_3way` (`30` trials, `5` blocks): `A_bf16 = 115,951.69 tok/s`, `C_mxfp8 = 295,404.76 tok/s` (`p50 C/A = 2.546684x`, block ratios `[2.5818, 2.5529, 2.5463, 2.5467, 2.5467]`, `5/5 > 1.0`), `B_nvfp4_res2 = 456,071.60 tok/s` (`p50 B/A = 3.931132x`, block ratios `[3.9919, 3.9427, 3.9311, 3.9255, 3.9273]`, `5/5 > 1.0`). Peak alloc VRAM: `16.625 / 10.510 / 9.895 GB` (`-6.115 / -6.730 GB`). Matches [`README.md:19`](<README.md#L19>).
  - `e2e_fixed_segment_3way` (`30` trials, `5` blocks): `A_bf16 = 24,281.90 tok/s`, `C_mxfp8 = 27,822.40 tok/s` (`p50 C/A = 1.145770x`, block ratios `[1.1482, 1.1457, 1.1459, 1.1409, 1.1458]`, `5/5 > 1.0`), `B_nvfp4_res2 = 28,778.62 tok/s` (`p50 B/A = 1.185132x`, block ratios `[1.1875, 1.1851, 1.1851, 1.1850, 1.1851]`, `5/5 > 1.0`). Peak alloc VRAM: `63.252 / 57.134 / 56.519 GB` (`-6.118 / -6.733 GB`). Matches [`README.md:20`](<README.md#L20>).
  - Forward decode microbenchmark (`M = 1, 4, 8, 16, 128, 4096`): All 6 rows (`bf16_flin_ms`, `cublaslt_mxfp8_padded_ms`, `speedup_lt_over_bf16`, and `1.792 TB/s` BW floors `0.1736 / 0.0895 / 0.0488 ms`) match [`README.md:104–109`](<README.md#L104-L109>) exactly.
- **`0M/8M/16M/32M/64M` Macro & `64M` Per-Domain NLL Recomputation** (unblinded per [`audit/r2_engineering_unblind_decision.md`](<audit/r2_engineering_unblind_decision.md>): `X = Arm A (BF16)`, `Y = Arm B (2-Stage NVFP4)`, `mxfp8_train = Arm C (1-Stage UE8M0-MXFP8)`; identical evaluator SHA `035f1711...`, held-out manifest SHA `a5134225...`, `TF32=False`, `dropout_off=True`, `sr_off=True`):
  - `0M`: `A = 1.960762`, `B = 1.960762 (+0.000000)`, `C = 1.960762 (+0.000000)` — matches [`README.md:30`](<README.md#L30>).
  - `8M` (`61` updates, `7,995,392` tok): `A = 2.003642`, `B = 2.004377 (+0.000735)`, `C = 2.013439 (+0.009797)` — matches [`README.md:31`](<README.md#L31>).
  - `16M` (`122` updates, `15,990,784` tok): `A = 2.027494`, `B = 2.028080 (+0.000585)`, `C = 2.038956 (+0.011462)` — matches [`README.md:32`](<README.md#L32>).
  - `32M` (`244` updates, `31,981,568` tok): `A = 2.040638`, `B = 2.038513 (-0.002124)`, `C = 2.062902 (+0.022265)` — matches [`README.md:33`](<README.md#L33>).
  - `64M` (`488` updates, `63,963,136` tok): `A = 2.048138`, `B = 2.044798 (-0.003340)`, `C = 2.077709 (+0.029572)` — matches [`README.md:34`](<README.md#L34>).
  - `64M` per-domain (`en_wiki`, `en_web`, `code`, `math`, `zh`): all 15 domain NLLs and 10 deltas (`B-A`, `C-A`) match [`README.md:40–44`](<README.md#L40-L44>) to 6 decimal places.

---

## 4. Scientific Honesty, Claim Calibration & PTX Bottleneck Disclosure — `PASS`

Verified all five required scientific disclosures in [`README.md`](<README.md>) and [`studies/v05_infer_1plus6_and_mxfp8_ue8m0/prereg/spec_v05.md`](<studies/v05_infer_1plus6_and_mxfp8_ue8m0/prereg/spec_v05.md>):

- **(a) Exploratory Quality Qualification:** Explicitly disclosed in [`README.md:5–6`](<README.md#L5-L6>) and [`README.md:58`](<README.md#L58>) (`Arm A vs C0` OOD drift guard triggered under English-only FineWeb-Edu continued pretraining).
- **(b) `1-Stage UE8M0-MXFP8` `+0.029572` 64M Drift:** Explicitly disclosed in [`README.md:34`](<README.md#L34>), [`README.md:52`](<README.md#L52>), [`README.md:56`](<README.md#L56>), and [`spec_v05.md:95`](<studies/v05_infer_1plus6_and_mxfp8_ue8m0/prereg/spec_v05.md#L95>) (`mxfp8_coh_bias_le_008 = false`, failing the `<= +0.014` bar).
- **(c) Archived Over-LR Run (`lr=5e-4, eps=1e-8`):** Preserved verbatim in [`studies/v05_infer_1plus6_and_mxfp8_ue8m0/infer_1plus6_report_lr5e4_overlr_diag.json`](<studies/v05_infer_1plus6_and_mxfp8_ue8m0/infer_1plus6_report_lr5e4_overlr_diag.json>) and transparently documented in [`README.md:90`](<README.md#L90>) and [`spec_v05.md:91–93`](<studies/v05_infer_1plus6_and_mxfp8_ue8m0/prereg/spec_v05.md#L91-L93>).
- **(d) Untied LM-Head Inference Scope:** Explicitly scoped in [`README.md:7`](<README.md#L7>) and [`spec_v05.md:45–46`](<studies/v05_infer_1plus6_and_mxfp8_ue8m0/prereg/spec_v05.md#L45-L46>) (isolated LM-Head evaluation; no whole-network quantization or lossless claim).
- **(e) Explicit PTX / Kernel Bottlenecks:** Explicitly documented in [`README.md:94–115`](<README.md#L94-L115>) and [`spec_v05.md:74–85`](<studies/v05_infer_1plus6_and_mxfp8_ue8m0/prereg/spec_v05.md#L74-L85>) (GDDR7 bandwidth vs `M_pad = 128` tile padding at `M = 1..16`, unpack-ALU vs native `tcgen05` MMA, BF16 forward logits double-read, and ~74% 28-layer trunk Amdahl bound).

---

## 5. Repository Release Hygiene & Zero-Leakage Scan — `PASS`

Re-scanned the entire repository (excluding `.git/` and `.gitignore`-excluded `__pycache__/`):

- **Secrets / Tokens / Private Keys / Private IPs / GPU UUIDs:** **`0` hits**.
- **Host / Local User / Colab Paths (`[A-Za-z]:\`, `/Users/`, `/home/`, `/content/`, `colab.research.google.com`, `ngrok`):** **`0` hits** ([`scripts/run_mxfp8_ue8m0_study.py:930`](<scripts/run_mxfp8_ue8m0_study.py#L930>) verified updated to `default="./v05_mxfp8_snaps"`).
- **Internal / Unrelated Project Terms (`P417`):** **`0` hits** ([`studies/v05_infer_1plus6_and_mxfp8_ue8m0/prereg/spec_v05.md:30`](<studies/v05_infer_1plus6_and_mxfp8_ue8m0/prereg/spec_v05.md#L30>) and [`spec_v05.md:80`](<studies/v05_infer_1plus6_and_mxfp8_ue8m0/prereg/spec_v05.md#L80>) verified sanitized).
- **Audit Link Continuity:** Saving this signed report verbatim to `studies/v05_infer_1plus6_and_mxfp8_ue8m0/audit/v05_audit_decision.md` prior to commit satisfies [`README.md:128`](<README.md#L128>).

---

**Signed:** `gemini-4-neon` (Independent Read-Only Scientific & Engineering Auditor)

V05_HASH_INTEGRITY_VERDICT: PASS
V05_CODE_AND_DATA_DISJOINTNESS_VERDICT: PASS
V05_NUMERICAL_RECOMPUTATION_VERDICT: PASS
V05_CLAIM_AND_HYGIENE_VERDICT: PASS
V05_AUDIT_VERDICT: PASS
