# Independent R0 Pre-Launch Audit Sign-Off

- **Study / Protocol ID:** `NS-Tau-P415-G4-v0.4-Public-Qwen3-Res2`
- **Pair ID:** `qwen3_06b_pair_002_res2_single_g4_seed20261214`
- **Auditor:** Independent R0 Auditor (`gemini-4-neon`, read-only over all source, `prereg/`, `hardware/`, `ablation/`, and `studies/`)
- **Audit Date (UTC):** `2026-12-15`
- **Audited Artifact Digests (SHA-256):**
  - `prereg/prereg_SHA256SUMS.txt`: `a5cf719a02cafad9ff14e2106d0127f21ffb381dbd25a6b3c242762031056512`
  - `prereg/manifest.json`: `5dad36da2abdb63c659361200653de7a8f9f730a627c07ad4e094f6f19689515`
  - `prereg/protocol.md`: `3c20ac834b23ee462df7efb537d8a99ab278651e3636c7c2a03fa7bc0ac73b10`
  - `ablation/operator_gate.jsonl`: `c6d09ea007cf45a7984bf1dbbbc9650753d92c7a0a712ad00cf7c06191d02aef`
  - `hardware/aa_verify.json`: `a83fae43a5dd43ab662b6f99b24d838f7389c9ce74e24ac1b4677ae2ef024a9f`
  - `hardware/g4_1_p0_probe.json`: `7ed6006458cd1bb3c60466a7ab314afdd7229493d6f70c8cc44a40b2172d196a`
  - `hardware/c0_baseline_eval.jsonl`: `ff1b089ef663e7e54922c65f9ab2f5b63e673c4a4e2df2eb1a5247e15cb6c937`
  - `p1_oracle_sample_128_v04.npz`: `b32cac0031eb79aa03e9a3d555dfde4b78c18cc1922972c6e9c00e7dd3407b5f`

---

## 1. Protocol & Zero-Null Pre-Registration Integrity — PASS

- **Zero-null manifest:** Independently traversed `prereg/manifest.json`; `0` null fields found.
- **Pre-registration SHA-256 sums:** All 6 entries in `prereg/prereg_SHA256SUMS.txt` (`prereg/manifest.json`, `prereg/protocol.md`, `prereg/thresholds.json`, `prereg/lr_schedule_488.json`, `prereg/shards_manifest.json`, `prereg/hardware_manifest.json`) match disk byte-for-byte. All internal cross-reference hashes in `prereg/manifest.json` (`registered_protocol_sha256`, `shards_manifest_sha256`, `hardware_manifest_sha256`, `schedule_sha256`, `schedule_content_sha256`, `thresholds_sha256`, `adapter_sha256`, `evaluator_sha256`) match disk and canonical JSON serialization.
- **Source file hashes:** All 13 entries in `prereg/manifest.json["sources"]["source_files_sha256"]` match disk identically.
- **LR schedule (`prereg/lr_schedule_488.json`):** Contains exactly `488` finite positive entries indexed `1..488` with `no_hidden_resume_ramp: true`, strictly increasing linear warmup (`1..16`, `3.125e-6 -> 5.0e-5`) and monotonically non-increasing cosine decay (`16..488`, `5.0e-5 -> 1.0e-5`). Canonical content SHA-256 `0a40af24f6f4ae3f31e65305b46d427ab9144d5b36644cd2fdb525996751f36c` matches both file and manifest.
- **Negative pilot archive:** `studies/v031_1stage_pilot_negative/` preserves the superseded 1-stage `v0.3.1` prereg, R0 sign-off, ablation logs, and raw `X`/`Y` training & eval logs verbatim (`8M` macro mean `nats_per_token`: `X = 2.003521`, `Y = 2.076631`, `Y - X = +0.073110 nats/tok`, matching `prereg/protocol.md`).

---

## 2. CUDA C++ / PTX & Python Adapter Code Audit (`v0.4` 2-Stage Residual NVFP4) — PASS

- **`csrc/spike_split_nvfp4.cuh` (`p415_nvfp4_t_residual_bf16_kernel`):**
  - Exact 16-entry IEEE E2M1 LUT (`kE2M1[16]`) and bank-conflict-free `sm_w0[64][65]` shared-memory transpose tile.
  - Scale decoding uses `cu_swizzle_128x4(k_gl, m_gl >> 4, M >> 6)`, identically matching `p415_quant_t_nvfp4_64x64_kernel`.
  - Subtraction `__bfloat162float(p[j]) - sm_w0[rl][cl + j]` executes in FP32 prior to `__float2bfloat16` rounding; `vmax` is computed on the stored BF16 residual.
  - `gw1_out` is zero-initialized via `cudaMemsetAsync` in `csrc/launch.cu` (`launch_nvfp4_t_residual_bf16`) and reduced on-GPU via warp/block max + `atomicMax` on positive IEEE 754 float bits (`>= 1e-24f`), guaranteeing monotonic exactness with zero host sync.
- **`csrc/launch.h`, `csrc/launch.cu`, `csrc/bindings.cpp`:**
  - `nvfp4_t_residual_bf16` enforces CUDA same-device, 2D shape, contiguous `uint8` `wt_u8`/`wt_sf`, `M % 128 == 0 && K % 128 == 0`, exact `wt_u8` (`[K, M/2]`) and `wt_sf` (`K * (M/16)`) sizes, and 16-byte pointer alignment (`check_aligned16`).
  - `nvfp4_gemm` implements the native-FP32 scratch-skip optimization: when `out_fp32 == true` and `bf16_scratch_opt` is omitted, `query_nvfp4_plan_native_fp32(M, N, K, dev)` is checked before allocating BF16 scratch, avoiding unnecessary `[M, N]` BF16 allocations on Blackwell `sm_120a`.
  - `launch_cublaslt_nvfp4_gemm` zeros `d_out` when `beta == 0.0f` in device-pointer mode to prevent `0 * NaN` hazards.
- **`spike_split_lmhead/ops.py`:**
  - `LMHeadWeightCache` forbids `residual_w_stage2=True` with `apply_h16=True` and refreshes both Stage-0 (`w_nvfp4_t`, `w_nvfp4_sf_t`, `gw`) and Stage-1 (`w_nvfp4_t_res`, `w_nvfp4_sf_t_res`, `gw_res`) on every `refresh(W)`.
  - `_SpikeSplitNVFP4CEFn.forward` computes `dH_tail = Q @ W_0 + Q @ W_1` in FP32 (`beta=0.0, out=None` then `beta=1.0, out=dh_tail_f32`) before casting to BF16 for the spike-fusion epilogue.
  - `_SpikeSplitNVFP4CEFn.backward` returns a 15-element tuple matching all 15 non-`ctx` forward arguments.
- **`spike_split_lmhead/adapter.py`:**
  - `InstrumentedExtProxy.nvfp4_gemm` enforces unforgeable 3-role classification `{dH_w0, dH_w1, dW}` via `(M, N, K)`, `dh_epilogue_calls` progression, `beta`, and `out is None / not None`, and guards `nvfp4_t_residual_bf16` against calls outside `active_ctx` / `in_cache_refresh`.
  - `verify_and_finalize_update_receipts` enforces 1-to-1 `(attempt_id, attempted_update, micro_idx, chunk_idx, chunk_start, chunk_end, role)` receipts, `dw_plan` & `dh_plan` drift checks, `dw_spike_add_calls == expected_chunks`, and `sr_dev_cnt is None` (isolated SR RNG via `derive_sr_seed(seed_pair, sr_counter)`).
  - `verify_post_step_invariants` checks tied weight identity, `cache_version`, live vs cached `w_bf`, Stage-1 residual cache presence and finiteness of `gw_res`, and parameter/optimizer finiteness.

---

## 3. 21-Gate Main-Shape P1 Verification & Hardware Baseline — PASS

All `21/21` records in `ablation/operator_gate.jsonl` have `gate_pass == true` (`hardware/aa_verify.json`: `all_p1_gates_pass == true`, `failed_cases == []`):

| Gate / Record | Key Observed Metrics | Threshold | Result |
|---|---|---|---|
| `#01` `real_main_b0_normal` (`16384x1024x151936`, chunk `4096`) | CE err `0.0`; `dH` `rel_l2=0.01466`, `cos=0.999892`; `dW` `rel_l2=0.02873`, `cos=0.999592`; coherent `dH` bias `0.03793` (`<= Arm A 0.06001`); `12` NVFP4 hits, `native_fp32`/`native_fp32`, `0` fallback | CE `<= 4.90e-4`, `rel_l2 <= 0.05`, `cos >= 0.995`, bias `<= 0.08 & <= Arm A` | PASS |
| `#02` `real_main_b1_normal` | CE err `0.0`; `dH` `rel_l2=0.01383`, `cos=0.999904`; `dW` `rel_l2=0.02953`, `cos=0.999571`; coherent `dH` bias `0.05008` (`<= Arm A 0.08599`); `12` NVFP4 hits, `native_fp32`/`native_fp32`, `0` fallback | Same per-batch gates | PASS |
| `#03` `real_main_b2_low_margin` | CE err `0.0`; `dH` `rel_l2=0.01380`, `cos=0.999905`; `dW` `rel_l2=0.03505`, `cos=0.999389`; coherent `dH` bias `0.05285` (`<= Arm A 0.08608`); `12` NVFP4 hits, `native_fp32`/`native_fp32`, `0` fallback | Same per-batch gates | PASS |
| `#04`–`#11` Edge & Mask Counterexamples (8 cases) | All finite, CE within tol; `edge_partial_masked` & `edge_all_masked` invalid-row loss & `dH` exact `0.0` | Exact `0.0` masked, finite | PASS |
| `#12`–`#13` Non-unit upstream (`0.375`) & `GA=4` tied accum | `arm_b_max_abs_err=6.71e-8`; `4` micros verified, `dw_rel_l2_diff=2.50e-7` | Exact scaling & tied accum | PASS |
| `#14` `P1_RESIDUAL_W_STAGE2` | `w_stage0_rel_l2=0.09541 -> w_stage2_rel_l2=0.008691` (`10.98x` reduction); `fp64_decode_512rows_max_abs_err=0.0`; `gw1_rel_err=0.0` | `<= 0.015`, `<= 1e-5`, `<= 1e-5` | PASS |
| `#15` `P1_ZEROSUM_FP64_DECODED` (`4096x151936`) | `R` (`dH`) max rel residual `5.29e-8`; `C` (`dW`) max rel residual `5.14e-8`; `kernel_qsum` vs FP64 max rel `0.0`; `0` clamped/zero rows | `<= 1e-4` | PASS |
| `#16`–`#18` `P1_NEGATIVE_DISPATCH` (`N=100`, `D=100`, CPU) | All 3 rejected with `UNSUPPORTED_SHAPE_OR_DEVICE_BF16_FALLBACK` | All 3 rejected | PASS |
| `#19`–`#20` `P1_AA_SAVE_RELOAD` (`bf16` & `nvfp4_spike_split`) | `loss_abs_diff=0.0` both; `grad_norm_abs_diff=2.57e-5` (`bf16`) / `5.84e-5` (`nvfp4_spike_split`); `sr_counter`, `adam_step`, and batch digests exact match | `loss <= 5e-4`, `gn <= 5e-3` | PASS |
| `#21` `P1_COHERENT_CROSS_TOKEN_BIAS` (Update-1 `GA=8`, `131,072` tok) | `grad_norm_rel_diff=0.001367` (`+0.137%`); `global_596m_grad_cos=0.993637`; `min_significant_layer_cos=0.949831`; `loss_abs_diff=1.19e-7` | `<= 0.02`, `>= 0.98`, `>= 0.90` | PASS |

- **Hardware probe (`hardware/g4_1_p0_probe.json`):** `g4_card_1` (`NVIDIA RTX PRO 6000 Blackwell Server Edition`, `sm_120a`, `REDACTED_UUID_g4_card_1`), `so_sha256`, `weight_fingerprint_sha256`, `config_sha256`, `tokenizer_sha256`, and `native_fp32` `dW`/`dH` plans all match `prereg/manifest.json` (`nonfinite_params == []`, `actual_tied == true`).
- **C0 baseline eval (`hardware/c0_baseline_eval.jsonl`):** 5 held-out domains + summary (`2,105,344` valid tokens, `macro_mean_nats_per_token = 1.9607618383560443`), `determinism_tf32_false == true`, `dropout_off == true`, `sr_off == true`, evaluator & heldout manifest SHA-256 match `prereg/manifest.json`.

---

## 4. Independent Python FP64 Recomputation on Frozen Sample — PASS

Independently loaded `p1_oracle_sample_128_v04.npz` (SHA-256 `b32cac0031eb79aa03e9a3d555dfde4b78c18cc1922972c6e9c00e7dd3407b5f`, `9,024,980` bytes):
- **FP64 LSE/CE recomputation (`logits_bf16_u16_32` -> uint32 shift -> FP32 -> FP64 vs `row_ce_fp64_32`):**
  - Recomputed 32-row mean CE: `3.897858905440` (saved mean: `3.897858905440`).
  - Max absolute row difference vs `row_ce_fp64_32`: `3.553e-15` (IEEE 754 binary64 machine epsilon).
- **128-row `dH` error recomputation (`dh_a_f32_128`, `dh_b_f32_128` vs `dh_fp64_128`):**
  - `arm_a_dh_vs_fp64`: recomputed `rel_l2 = 0.0027160834`, `cos_sim = 0.9999963169` (vs `ablation/operator_gate.jsonl` record `#01`: `rel_l2 = 0.0027160831`, `cos_sim = 0.9999962359`).
  - `arm_b_dh_vs_fp64`: recomputed `rel_l2 = 0.0110051720`, `cos_sim = 0.9999394870` (vs `ablation/operator_gate.jsonl` record `#01`: `rel_l2 = 0.0110051716`, `cos_sim = 0.9999394024`).
  - All values match to `>= 7` significant digits (residual `~8e-8` attributable solely to FP64 vs FP32 norm/dot accumulation).

---

## 5. Cleanliness Check — PASS

Scanned all `27` active text/source/config/log files across `csrc/`, `spike_split_lmhead/`, `scripts/`, `prereg/`, `hardware/`, and `ablation/`:
- Raw GPU UUIDs: `0` hits (`hardware/g4_1_p0_probe.json` uses `REDACTED_UUID_g4_card_1`).
- Credentials / API tokens (`hf_`, `sk-`, `gh*_`, `AKIA*`, key assignments): `0` hits.
- Private/proprietary backbone identifiers: `0` hits.
- Host-specific absolute Windows paths: `0` hits.

---

R0_VERDICT: PASS
