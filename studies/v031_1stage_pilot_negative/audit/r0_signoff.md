# Independent R0 Pre-Launch Audit Sign-Off

**R0_VERDICT: PASS**

- **Protocol ID:** `NS-Tau-P415-G4-v0.3-Public-Qwen3`
- **Pair ID:** `qwen3_06b_pair_001_seed20261214`
- **Independent Auditor:** `gemini-4-neon` (read-only; zero edits to source, prereg, hardware, or ablation artifacts)
- **Audit UTC Timestamp:** `2026-12-14T15:55:40Z`
- **`prereg/manifest.json` SHA-256:** `a8f1dbb2be2eac6dcb7fee9d3dd26b4ed5db00be8db9b2ad45acc5f850615912`

---

## 1. Preregistration & SHA-256 Integrity

### 1.1 `prereg/prereg_SHA256SUMS.txt` Verification (6/6 Exact Match)

| File | Recorded & Independently Recomputed SHA-256 | Status |
|---|---|---|
| `prereg/manifest.json` | `a8f1dbb2be2eac6dcb7fee9d3dd26b4ed5db00be8db9b2ad45acc5f850615912` | PASS |
| `prereg/protocol.md` | `f16730e87076cc483e8a7ed3c25b882b052b8b7c4900fc15d0dabfa0cbcc7e35` | PASS |
| `prereg/thresholds.json` | `a91bd02e89148df95b3ac93dd8cb4bc44d78631e137b87ba1af72fdc04f28308` | PASS |
| `prereg/lr_schedule_488.json` | `5942bf30890a3e4b65fb1679785c01e1327bb1b1e7dbda72851605dd6d27f565` | PASS |
| `prereg/shards_manifest.json` | `b9ab1ae4d17fa0e042209024bdce61cfb19d9f03f4309d0c38a7642f8566ac2e` | PASS |
| `prereg/hardware_manifest.json` | `3d1c7ea5065f5ccfc36fa1b26be9c5317c9cac07c4ac396effa5c976d03f7309` | PASS |

### 1.2 `prereg/manifest.json` Source Hashes, Cross-Hashes, & Field Completeness

- **`sources.source_files_sha256`:** All **13/13** source files (`csrc/spike_split_nvfp4.cuh`, `csrc/launch.h`, `csrc/launch.cu`, `csrc/bindings.cpp`, `spike_split_lmhead/__init__.py`, `spike_split_lmhead/ops.py`, `spike_split_lmhead/adapter.py`, `scripts/prepare_public_data.py`, `scripts/run_p1_gates.py`, `scripts/run_timing_abba.py`, `scripts/run_paired_train.py`, `scripts/run_eval_bf16.py`, `scripts/verify_synthetic.py`) independently recomputed and matched 100%.
- **Internal cross-hashes:** `registered_protocol_sha256`, `adapter_sha256`, `evaluator_sha256`, `shards_manifest_sha256`, `hardware_manifest_sha256`, `schedule_sha256`, `schedule_content_sha256`, and `thresholds_sha256` all match their target files/payloads 100%.
- **Null/empty check:** Recursive scan of `prereg/manifest.json` found **0** null or empty fields.
- **Locked LR schedule (`prereg/lr_schedule_488.json`):** 488 entries verified mathematically (`u=1` `3.125e-6`, linear warmup `1..16` to `5.0e-5`, cosine decay `16..488` to `1.0e-5`, max formula deviation `< 1e-12`, `no_hidden_resume_ramp: true`).
- **Hardware manifest (`prereg/hardware_manifest.json` & `hardware/g4_1_p0_probe.json`):** `g4_card_1` verified (`NVIDIA RTX PRO 6000 Blackwell Server Edition`, capability `[12, 0]`, `101974081536` bytes, 188 SMs, MIG Disabled, UUID redacted as `REDACTED_UUID_g4_card_1`, `torch 2.14.1+cu130`, `cuda 13.0`, `cublasLt 130101`, `transformers 5.24.1`, `datasets 5.0.1`, `standalone_ext_so_sha256 = 9b365630e77f1c58d3ba2dfbc468808d8dceb3050ecd40971783a4d4e72e377e`, `dw_epilogue_main_4096 == "native_fp32"`, `policy.dw_epilogue == "native_fp32"`). Note: `g4_card_2` will be probed and appended to `hardware_manifest.json` after R0 sign-off and before paired training launches.

---

## 2. Source Code, Control Parity, Dispatch Receipts, & Cleanliness Audit

| Audit Item | Verified File(s) & Lines | Verdict | Key Findings |
|---|---|---|---|
| Shared `Qwen/Qwen3-0.6B-Base` trunk (FP32 master + BF16 autocast) | `spike_split_lmhead/adapter.py:702-723`, `:436-455` | PASS | Identical `AutoModelForCausalLM.from_pretrained(..., dtype=torch.float32, attn_implementation="sdpa")` and `torch.amp.autocast("cuda", dtype=torch.bfloat16)` trunk on both arms. |
| Tied input/output embeddings enforcement | `spike_split_lmhead/adapter.py:393`, `:721-722`, `:812`, `:839-840`; `scripts/run_eval_bf16.py:78` | PASS | `model.model.embed_tokens.weight is model.lm_head.weight` asserted at init, restore, every post-step check, and eval. |
| Identical AdamW parameter groups & locked LR | `spike_split_lmhead/adapter.py:725-744`; `scripts/run_paired_train.py:156`, `:249-253` | PASS | Deduplicated by `id(p)` for tied weights; identical decay (`0.05`) / no-decay (`0.0`) split; `betas=(0.9, 0.95)`, `eps=1e-8`, `fused=True`; locked `lr_schedule_488.json` indexed strictly by `update`, zero hidden ramp. |
| Identical `DeterministicBatchPlan` | `spike_split_lmhead/adapter.py:128-199`; `scripts/run_paired_train.py:174-182`, `:269` | PASS | CPU `PCG64(seed_pair=20261214)` permutation over read-only `<u4` memmap; per-microbatch SHA-256 `sample_digest` and `plan_sha256` locked (`ca66e791...`). |
| `direct_grad_accum=False` & balanced cache refresh + CUDA fence | `spike_split_lmhead/adapter.py:427-434`, `:531`, `:829-883`; `scripts/run_paired_train.py:284-305` | PASS | `direct_grad_accum=False` hardcoded; `torch.cuda.synchronize()` fence precedes receipt verification and `opt.step()`; both arms call `refresh_caches()` and verify `cache_version` + `torch.equal(w_live_bf, w_cache_bf)` + finiteness. |
| Isolated Arm B `sr_counter` (`sr_dev_cnt=None`) | `spike_split_lmhead/adapter.py:240-242`, `:475-480`, `:650-651`; `spike_split_lmhead/ops.py:261`, `:269-270` | PASS | Arm B derives 63-bit `fixed_sr_seed` from `(seed_pair, sr_counter)` via SHA-256; `sr_dev_cnt` is `None` (enforced by `SR_DEV_COUNTER_USED` guard); PyTorch CPU/CUDA RNG untouched; `sr_counter` persisted in full-state snapshots. |
| Unforgeable dispatch receipts & hard abort | `spike_split_lmhead/adapter.py:245-371`, `:540-699`; `csrc/bindings.cpp:17-366`; `csrc/launch.cu:253-495` | PASS | `InstrumentedExtProxy` wraps compiled CUDA ext (`ce_spike_split_dual_nvfp4`, `nvfp4_gemm`, `quant_t_nvfp4`, `head_dh_and_hscale_nvfp4`, `head_dw_spike_add`); balanced `grad_fn.register_hook` verifies `bwd_completed`, `dh_delivered`, `dw_delivered`; 1-to-1 `(attempt, update, micro, chunk_idx, chunk_start, chunk_end, role)` set check post-fence and pre-`opt.step()`; hard abort (`DispatchContractViolation`) on any fallback, duplicate, missing chunk, wrong `dw_plan`, unexpected call, or Arm A low-prec call. |
| Pure-BF16 same-GPU evaluator | `scripts/run_eval_bf16.py:39-179`; `hardware/c0_baseline_eval.jsonl:1-6` | PASS | Clean `bfloat16` `sdpa`, `TF32=False`, `model.eval()`, `torch.no_grad()`, FP64 NLL sum, dropout OFF, SR OFF. C0 baseline math independently verified to `0.00e+00` diff (`macro_mean_nats_per_token = 1.9607618383560443`, `total_valid_tokens = 2,105,344`); all 5 domain `val_file_sha256` match `prereg/shards_manifest.json`. |
| Zero proprietary/private backbone leakage | Full repo grep across `<REPO_ROOT>` | PASS | Zero private backbone code, zero credentials/tokens, zero raw GPU UUIDs. (See non-blocking observation #1 for helper CLI defaults before R3.) |

---

## 3. P1 Main-Shape Gate Evidence Audit (`ablation/operator_gate.jsonl` & `hardware/aa_verify.json`)

All **19/19** records in `ablation/operator_gate.jsonl` have `gate_pass: true` (`hardware/aa_verify.json`: `all_p1_gates_pass: true`, `failed_cases: []`).

| Line | Phase | Case ID | Key Numerical Metrics | Status |
|---:|---|---|---|---|
| 1 | `P1_MAIN_SHAPE_REAL` | `real_main_b0_normal` | CE `ref=2.449189` (`A_err=0.0`, `B_err=0.0 <= 4.90e-4`); B `dH`: `rel_l2=0.026301`, `cos=0.999654`; B `dW`: `rel_l2=0.028728`, `cos=0.999592`; `nvfp4_hits=8`, `dw_plan=native_fp32`, `fallback=null` | PASS |
| 2 | `P1_MAIN_SHAPE_REAL` | `real_main_b1_normal` | CE `ref=3.001123` (`A_err=0.0`, `B_err=0.0 <= 6.00e-4`); B `dH`: `rel_l2=0.024326`, `cos=0.999704`; B `dW`: `rel_l2=0.029534`, `cos=0.999571`; `nvfp4_hits=8`, `dw_plan=native_fp32`, `fallback=null` | PASS |
| 3 | `P1_MAIN_SHAPE_REAL` | `real_main_b2_low_margin` | CE `ref=2.843836` (`A_err=2.38e-7`, `B_err=0.0 <= 5.69e-4`); B `dH`: `rel_l2=0.024799`, `cos=0.999693`; B `dW`: `rel_l2=0.035051`, `cos=0.999389`; `nvfp4_hits=8`, `dw_plan=native_fp32`, `fallback=null` | PASS |
| 4 | `P1_EDGE_COUNTEREXAMPLE` | `edge_target_eq_top1` | `ce_err_B=2.38e-7 <= 2.15e-4`, B `dH rel_l2=0.03470`, B `dW rel_l2=0.02267`, `finite_ok=true`, `hits=2` | PASS |
| 5 | `P1_EDGE_COUNTEREXAMPLE` | `edge_target_ne_top1` | `ce_err_B=0.0 <= 5.08e-4`, B `dH rel_l2=0.01442`, B `dW rel_l2=0.01398`, `finite_ok=true`, `hits=2` | PASS |
| 6 | `P1_EDGE_COUNTEREXAMPLE` | `edge_tie_top1_top2` | `ce_err_B=0.0 <= 1.72e-3`, B `dH rel_l2=0.06059` (`cos=0.99854`), B `dW rel_l2=0.00327`, `finite_ok=true`, `hits=2` | PASS |
| 7 | `P1_EDGE_COUNTEREXAMPLE` | `edge_ultra_high_conf` | `ce_err_B=8.27e-7 <= 2.00e-4`, B `dH rel_l2=0.04357`, B `dW rel_l2=0.03478`, `finite_ok=true`, `hits=2` | PASS |
| 8 | `P1_EDGE_COUNTEREXAMPLE` | `edge_zero_tail` | `ce_err_B=1.99e-6 <= 2.00e-4`, B `dH rel_l2=0.03749`, B `dW rel_l2=0.03228`, `finite_ok=true`, `hits=2` | PASS |
| 9 | `P1_EDGE_COUNTEREXAMPLE` | `edge_last_chunk_boundary` | `N=512, chunk=256`; `ce_err_B=0.0 <= 5.18e-4`, B `dH rel_l2=0.02698`, B `dW rel_l2=0.02710`, `finite_ok=true`, `hits=4` | PASS |
| 10 | `P1_MASK_CONTRACT` | `edge_partial_masked` | `ref=A=B=2.8252325`, `arm_a_invalid_dh_max=0.0`, `arm_b_invalid_dh_max=0.0` | PASS |
| 11 | `P1_MASK_CONTRACT` | `edge_all_masked` | `ref=A=B=0.0`, `arm_a_invalid_dh_max=0.0`, `arm_b_invalid_dh_max=0.0`, `arm_b_dw_max=0.0` | PASS |
| 12 | `P1_UPSTREAM_SCALE` | `non_unit_upstream_0.375` | `arm_a_max_abs_err=0.0`, `arm_b_max_abs_err=8.94e-8 < 1e-4` | PASS |
| 13 | `P1_GA4_TIED_ACCUM` | `ga4_shared_embedding_no_projection` | `micros_verified=4`, `dw_max_abs_diff=1.12e-7`, `dw_rel_l2_diff=2.22e-7 < 1e-5` | PASS |
| 14 | `P1_ZEROSUM_FP64_DECODED` | `real_qwen3_chunk4096x151936_dual_layout` | 4096 rows: `R_max_res=5.29e-8 <= 1e-4`, `C_max_res=5.14e-8 <= 1e-4` (vs shared-R diagnostic `0.2573`), `kernel_qsum_vs_fp64=0.0`, `denom_zero=0`, `clamped=0` | PASS |
| 15 | `P1_NEGATIVE_DISPATCH` | `neg_bad_N_100` | Caught `UNSUPPORTED_SHAPE_OR_DEVICE_BF16_FALLBACK`, `rejected_as_required=true` | PASS |
| 16 | `P1_NEGATIVE_DISPATCH` | `neg_bad_D_100` | Caught `UNSUPPORTED_SHAPE_OR_DEVICE_BF16_FALLBACK`, `rejected_as_required=true` | PASS |
| 17 | `P1_NEGATIVE_DISPATCH` | `neg_cpu_device` | Caught `UNSUPPORTED_SHAPE_OR_DEVICE_BF16_FALLBACK`, `rejected_as_required=true` | PASS |
| 18 | `P1_AA_SAVE_RELOAD` | `save_reload_next_update_bf16` | `loss_diff=0.0 < 5e-4`, `gn_diff=1.96e-4 < 5e-3`, `lm_head_l2_diff=0.0`, `sr_counter=0` exact, `adam_step=3` exact, `digest` exact, `nvfp4_hits=0` | PASS |
| 19 | `P1_AA_SAVE_RELOAD` | `save_reload_next_update_nvfp4_spike_split` | `loss_diff=0.0 < 5e-4`, `gn_diff=2.64e-4 < 5e-3`, `lm_head_l2_diff=0.0`, `sr_counter=6` exact, `adam_step=3` exact, `digest` exact, `nvfp4_hits=16` | PASS |

---

## 4. Mandatory Independent Python Recomputation (`p1_oracle_sample_128.npz`)

Executed independently with `<PYTHON_EXE>` on `p1_oracle_sample_128.npz` (`sha256: d746fc3ad4fb376465531c2683e7a1f4bd23632b5d70ef7fc199881ad83e7fe2`):

1. **Manual FP64 LSE/CE from raw `logits_bf16_u16_32` (`uint16 << 16 -> float32 -> float64`, shape `[32, 151936]`):**
   - `mean_ce_manual = 3.897858905440` vs `mean(row_ce_fp64_32) = 3.897858905440`
   - `max_abs_diff = 3.553e-15`, `mean_abs_diff = 3.331e-16` (exact IEEE-754 float64 machine precision).
2. **`dH` Error vs `dh_fp64_128` (`[128, 1024]`) compared with `ablation/operator_gate.jsonl` Line 1 (`fp64_slice_128_check`):**

| Metric | Independent FP64 Recomputation | Recorded `fp64_slice_128_check` | Abs Diff | Status |
|---|---:|---:|---:|---|
| `arm_a` `rel_l2` | `0.002716083392311737` | `0.002716083095012042` | `2.97e-10` | PASS |
| `arm_a` `cos_sim` | `0.9999963168976040` | `0.9999962358934084` | `8.10e-08` | PASS |
| `arm_b` `rel_l2` | `0.022856746319120186` | `0.022856744767667945` | `1.55e-09` | PASS |
| `arm_b` `cos_sim` | `0.9997390176861872` | `0.9997389378940511` | `7.98e-08` | PASS |

*(The `~1e-9` / `~8e-8` delta is solely due to `run_p1_gates.py:408-409` casting `dh64.float()` inside FP32 `tensor_err_metrics`, whereas our independent recomputation stayed in FP64 throughout.)*

---

## 5. Blocking Defects & Non-Blocking Observations

- **Blocking Defects:** **NONE.**
- **Non-Blocking Observations:**
  1. **Pre-R3 cleanup note:** Two orchestration helpers (`scripts/build_prereg.py:28` and `scripts/recompute_and_seal.py:46`, neither in `manifest.json["sources"]["source_files_sha256"]` nor in the training/eval/kernel path) referenced a sibling local private directory (`<PRIVATE_DIR>`). Replace with generic/required CLI arguments before R3 public GitHub release.
  2. **Synthetic tie counterexample (`edge_tie_top1_top2`):** `arm_b_dH.rel_l2 = 0.06059` (`cos_sim = 0.99854`). This is a synthetic zeroed-weight edge counterexample (where the protocol gates finiteness, CE tolerance, and zero fallback); all 3 real main-shape batches are well below the `0.05` `rel_l2` and above the `0.995` `cos_sim` gates (`max rel_l2 = 0.03505`, `min cos_sim = 0.99939`).
  3. **C0 eval fingerprint dtype:** `hardware/c0_baseline_eval.jsonl` records `checkpoint_sha256 = 089143de...` (BF16 model fingerprint from `run_eval_bf16.py:60,73`), whereas `prereg/manifest.json` records `c0.weight_sha256 = eb58798b...` (FP32 master model fingerprint from `hardware/g4_1_p0_probe.json:32`). Both are consistent with their respective dtypes.
  4. **Pre-launch reminder:** Probe `g4_card_2` for exact hardware/software/kernel-`.so` parity and append it to `prereg/hardware_manifest.json` (and update `prereg_SHA256SUMS.txt` if required by launch procedure) prior to launching paired training.

---

**Signed:** `gemini-4-neon` (Independent Read-Only R0 Auditor)  
**Verdict:** `R0_VERDICT: PASS`

---

## R0.1 Pre-Launch Amendment Addendum

**R0.1_VERDICT: PASS**

---
*[Pre-release hygiene redaction note: 3 local host filesystem path literals in this archived `v0.3.1` signoff were replaced with `<REPO_ROOT>`, `<PYTHON_EXE>`, and `<PRIVATE_DIR>` prior to public release; all numerical findings, hashes, and verdicts are unaltered.]*

- **Amended Protocol ID:** `NS-Tau-P415-G4-v0.3.1-Public-Qwen3-SingleG4`
- **Pair ID:** `qwen3_06b_pair_001_single_g4_seed20261214`
- **Audit UTC Timestamp:** `2026-12-14T16:11:13Z`
- **Amended `prereg/manifest.json` SHA-256:** `3faaf74d8d2dda3bcacf8f00c14e176c78c5eed517158d5e6a553dcb27692c15`

### Verification Summary
1. **SHA-256 & Manifest Integrity (PASS):** All **6/6** hashes in `prereg/prereg_SHA256SUMS.txt` (`manifest.json`, `protocol.md`, `thresholds.json`, `lr_schedule_488.json`, `shards_manifest.json`, `hardware_manifest.json`), all **13/13** `sources.source_files_sha256` entries, and all 7 internal cross-hashes in `prereg/manifest.json` matched disk 100%, with **0** null or empty fields.
2. **Strictly Pre-Launch State (PASS):** Verified `X/` (`exists=False`), `Y/` (`exists=False`), and `ablation/timing.jsonl` (`exists=False`); zero timing or paired training has executed.
3. **Protocol & Code Consistency (PASS):** `prereg/protocol.md`, `prereg/thresholds.json`, and `scripts/run_paired_train.py:411` are fully consistent under `NS-Tau-P415-G4-v0.3.1-Public-Qwen3-SingleG4`. Sequential isolated execution of Arm X and Arm Y in fresh processes on the exact same physical `g4_card_1` introduces no control leak and retains all P1, ABBA/BAAB (`p50 >= 1.05`, `>= 4/5` blocks `> 1.0`), counting, receipt, blinding, and R1/R2/R3 bars unchanged, while transparently scoping timing claims to 1 physical G4 card (`§4`, `§7`).
4. **Helper Path Cleanup (PASS):** Verified hardcoded Windows paths in `scripts/build_prereg.py:28` and `scripts/recompute_and_seal.py:46` were replaced with relative `REPO_ROOT.parent` defaults.

**Signed:** `gemini-4-neon` (Independent Read-Only R0.1 Auditor)  
**Verdict:** `R0.1_VERDICT: PASS`
