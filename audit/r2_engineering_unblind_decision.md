# Independent R2 Engineering & Unblinding Audit Decision Report

- **Study / Protocol ID:** `NS-Tau-P415-G4-v0.4-Public-Qwen3-Res2`
- **Pair ID:** `qwen3_06b_pair_002_res2_single_g4_seed20261214`
- **Auditor Role:** Independent R2 Engineering & Unblinding Auditor (`gemini-4-neon`, strictly read-only over all source code, `prereg/`, `hardware/`, `ablation/`, `X/`, `Y/`, `studies/`, `audit/r0_signoff.md`, `audit/r1_blind_decision.md`, and `audit/SHA256SUMS.txt`)
- **Audit Date (UTC):** `2026-12-15`
- **Primary Audited Digests (SHA-256):**
  - `prereg/manifest.json`: `5dad36da2abdb63c659361200653de7a8f9f730a627c07ad4e094f6f19689515`
  - `arm_mapping_sealed_qwen3_v04.json`: `365f0be3f86ab2777f8be2e1fc9332a707c02214f9a3c256904a0a29f1f77a5b`
  - `X/micros.jsonl`: `2000b7a73b816cc8422442df331ff9c4b0d25c83ec5e393044fcfebe8796fd31`
  - `Y/micros.jsonl`: `0a1e3e713d3f44a072cbd3765db8e5fb8750d5e0a80fa1afe97c443310ae2c9e`
  - `ablation/timing.jsonl`: `945b7be16833bb31d09f265ba04a94127c6c37f46c18f65ab28cc8162f3e3901`

---

## 1. End-to-End Cryptographic Integrity & Source Immutability — PASS

All cryptographic hashes were independently recomputed in Python directly from raw bytes on disk:

- **`audit/SHA256SUMS.txt`:** **25 / 25** entries match disk byte-for-byte (`0` mismatches), covering all 7 files in `prereg/`, 4 files in `hardware/`, 2 files in `ablation/`, 6 files in `X/`, and 6 files in `Y/`.
- **Post-R0 Source Immutability (`prereg/manifest.json["sources"]["source_files_sha256"]`):** **13 / 13** locked CUDA C++ and Python source files (`csrc/spike_split_nvfp4.cuh`, `csrc/launch.h`, `csrc/launch.cu`, `csrc/bindings.cpp`, `spike_split_lmhead/__init__.py`, `spike_split_lmhead/ops.py`, `spike_split_lmhead/adapter.py`, `scripts/prepare_public_data.py`, `scripts/run_p1_gates.py`, `scripts/run_timing_abba.py`, `scripts/run_paired_train.py`, `scripts/run_eval_bf16.py`, `scripts/verify_synthetic.py`) match disk byte-for-byte (`0` mismatches), confirming zero post-R0 code modifications.
- **Prior Audit Gate Continuity:**
  - `audit/r0_signoff.md` exists, records `R0_VERDICT: PASS`, and matches `prereg/manifest.json` (`5dad36da2abdb63c659361200653de7a8f9f730a627c07ad4e094f6f19689515`) and `prereg/protocol.md` (`3c20ac834b23ee462df7efb537d8a99ab278651e3636c7c2a03fa7bc0ac73b10`).
  - `audit/r1_blind_decision.md` exists, records `R1_BLIND_INTEGRITY_VERDICT: PASS`, `R1_PAIRED_CLOSENESS_64M_BOTH_ASSIGNMENTS: PASS`, and `R1_BASELINE_VS_C0_SANITY_GUARD: TRIGGERED_EXPLORATORY_QUALIFICATION`, and binds strictly to the same `prereg/manifest.json` digest.

---

## 2. Cryptographic Unblinding of Sealed Arm Mapping — PASS

Independently read `arm_mapping_sealed_qwen3_v04.json` and hashed its exact raw bytes:

- **Recomputed Raw-Bytes SHA-256 (`arm_mapping_sealed_qwen3_v04.json`):** `365f0be3f86ab2777f8be2e1fc9332a707c02214f9a3c256904a0a29f1f77a5b`
- **Pre-Registered Commit (`prereg/manifest.json["arm_mapping_commit_sha256"]`):** `365f0be3f86ab2777f8be2e1fc9332a707c02214f9a3c256904a0a29f1f77a5b`
- **Commitment Verification:** **EXACT BYTE-FOR-BYTE MATCH**.
- **Metadata Binding:** `protocol == "NS-Tau-P415-G4-v0.4-Public-Qwen3-Res2"`, `pair_id == "qwen3_06b_pair_002_res2_single_g4_seed20261214"`, `created_utc == "2026-12-14T17:15:31Z"` (matching `prereg/manifest.json["signoff"]["locked_utc"]`), `nonce_hex == "05b325a4354911cbc7da3d76cfb21c1c63526823cf41a2fc0411159e35ca5a4d"`.

### Formal Unblinded Arm Assignment

| Blind ID | Arm Letter | Declared Arm | Treatment / Configuration | Assigned Card | Execution Order |
|---|---|---|---|---|---:|
| `X` | **Arm A** | `bf16` | Reference chunked BF16 LM-Head VJP (`residual_w_stage2=False`) | `g4_card_1` | `1` |
| `Y` | **Arm B** | `nvfp4_spike_split` | 2-Stage Residual NVFP4 Spike-Split LM-Head VJP (`residual_w_stage2=True`, `native_fp32` `dH`/`dW`) | `g4_card_1` | `2` |

---

## 3. 100% Exhaustive Microbatch Dispatch Receipt Audit (`X/micros.jsonl` & `Y/micros.jsonl`) — PASS

Parsed all `3,904` records in `X/micros.jsonl` and all `3,904` records in `Y/micros.jsonl` (**`7,808` microbatch receipts total**, `0` skipped lines, `0` schema errors):

### 3.1 Coverage, Data Parity & Execution Integrity
- **Exact 1-to-1 Coverage:** Both `X/micros.jsonl` and `Y/micros.jsonl` contain exact strictly ordered `(attempted_update, micro_idx)` pairs for `attempted_update = 1..488` and `micro_idx = 0..7` (`0` duplicates, `0` missing entries, `0` failed/retried microbatches).
- **Attempt Partitioning:** Both arms match identically: `att_001_pilot8m` = `488` micros (`u = 1..61`), `att_001_continue_64m` = `3,416` micros (`u = 62..488`).
- **Byte-for-Byte Data Stream Parity:** `sample_digest` matches identically between `X` and `Y` on **`3,904 / 3,904`** microbatches.
- **Shape & Valid Token Invariants:** Every record on both arms has `N=16384`, `D=1024`, `V=151936`, `chunk_tok=4096`, `valid_tokens=16384`, `expected_chunks=4`.

### 3.2 Per-Arm Dispatch Receipt Verification (`0` Violations Across All `7,808` Receipts)

| Invariant Checked Across All `3,904` Micros | Arm A (`X`, `bf16`) | Arm B (`Y`, `nvfp4_spike_split`) | Result |
|---|---|---|---|
| `requested_mode` | `"bf16"` (`3,904/3,904`) | `"nvfp4_spike_split"` (`3,904/3,904`) | PASS |
| `actual_dispatch` | `"bf16_exact_chunked"` (`3,904/3,904`) | `"nvfp4_spike_split_res2"` (`3,904/3,904`) | PASS |
| `grad_fn_name` | `"_ExactChunkedBF16CEFnBackward"` (`3,904/3,904`) | `"_SpikeSplitNVFP4CEFnBackward"` (`3,904/3,904`) | PASS |
| `residual_w_stage2` | `False` (`3,904/3,904`) | `True` (`3,904/3,904`) | PASS |
| `actual_nvfp4_hits` (per micro / total) | `0` / **`0`** | `12` / **`46,848`** NVFP4 GEMMs | PASS |
| `actual_bf16_hits` (per micro / total) | `8` / **`31,232`** BF16 GEMMs | `0` / **`0`** | PASS |
| `dw_plan` / `dh_plan` | `"bf16_matmul_fp32_accum"` / `"bf16_matmul"` | `"native_fp32"` / `"native_fp32"` (`3,904/3,904`) | PASS |
| `fallback_code` | `None` (`0` fallbacks) | `None` (`0` fallbacks) | PASS |
| `bwd_completed`, `dh_delivered`, `dw_delivered`, `fenced` | All `True` (`3,904/3,904`) | All `True` (`3,904/3,904`) | PASS |
| Exact `receipt_keys` | `4` chunks × `{dH, dW}` (`8` keys/micro) | `4` chunks × `{dH_w0, dH_w1, dW}` (`12` keys/micro) | PASS |
| `local_sr_counter` | `None` (`3,904/3,904`) | Strictly consecutive **`1..3904`** (`0` gaps/resets) | PASS |

- **Seamless Resume Continuity (`8M` `u=61 -> u=62`):** On Arm B (`Y`), `local_sr_counter` transitions cleanly from `(u=61, micro=7, att_001_pilot8m, local_sr_counter=488)` to `(u=62, micro=0, att_001_continue_64m, local_sr_counter=489)`, proving deterministic SR RNG state persistence across the checkpoint reload boundary.

### 3.3 Wall-Clock Budget & Attempt Ledger Audit (`X/run.json`, `Y/run.json`, `attempt_ledger.jsonl`)

| Arm | Attempt ID | Updates | Wall Time | `max_minutes` Cap | Exit Code / Reason |
|---|---|---|---:|---:|---|
| Arm A (`X`) | `att_001_pilot8m` | `0 -> 61` (`7,995,392` tok) | `361.0 s` (`6.02 min`) | `60.0 min` | `0` (`completed_target_updates`) |
| Arm A (`X`) | `att_001_continue_64m` | `61 -> 488` (`63,963,136` tok) | `2,390.885 s` (`39.85 min`) | `60.0 min` | `0` (`completed_target_updates`) |
| Arm B (`Y`) | `att_001_pilot8m` | `0 -> 61` (`7,995,392` tok) | `312.0 s` (`5.20 min`) | `60.0 min` | `0` (`completed_target_updates`) |
| Arm B (`Y`) | `att_001_continue_64m` | `61 -> 488` (`63,963,136` tok) | `2,025.905 s` (`33.77 min`) | `60.0 min` | `0` (`completed_target_updates`) |

- Both attempts per arm completed cleanly within the pre-registered `60.0`-minute per-attempt cap (and combined wall time is also `< 60.0 min`: `45.87 min` for Arm A, `38.97 min` for Arm B), with `0` failed or skipped updates. Notably, the uncontrolled production `continue_64m` wall-clock ratio (`2390.885 / 2025.905 = 1.1802x`) aligns closely with the controlled ABBA/BAAB `e2e_fixed_segment` `p50` (`1.1847x`).

---

## 4. Independent Recomputation of 5-Block Same-Card ABBA/BAAB Timing (`ablation/timing.jsonl`) — PASS

Parsed all `46` records in `ablation/timing.jsonl` (`44` `timing_trial` records = `2` warmup + `20` measured trials per suite, plus `2` `timing_card_summary` records) on `g4_card_1`:

### 4.1 Execution & Hardware Verification Across All 40 Measured Trials
- **Block Design:** Both `head_only_frozen` and `e2e_fixed_segment` contain `n_complete_blocks == 5` (`block_idx = 1..5`) with exact alternating patterns (`block 1,3,5 = ABBA`, `block 2,4 = BAAB`).
- **Dispatch & Plan Invariants:**
  - `fallback_count == 0` across all `40 / 40` measured trials.
  - `head_only_frozen` (Arm B, `10` measured trials): `nvfp4_hits_total == 96` (`8 iters × 12`), `bf16_hits_total == 0`, `dw_plan == "native_fp32"`, `dh_plan == "native_fp32"`, `residual_w_stage2 == True`, `uses_dw_scratch == False`. (Arm A: `bf16_hits_total == 64`, `nvfp4_hits_total == 0`.)
  - `e2e_fixed_segment` (Arm B, `10` measured trials): `nvfp4_hits_total == 192` (`2 updates × 8 GA × 12`, confirming 3 NVFP4 GEMMs/chunk = 2-stage residual active), `bf16_hits_total == 0`, `dw_plan == "native_fp32"`, `uses_dw_scratch == False`. (Arm A: `bf16_hits_total == 128`, `nvfp4_hits_total == 0`. Note: the `e2e_fixed_segment` trial schema logs `dw_plan` and `nvfp4_hits_total=192` directly without repeating the `dh_plan`/`residual_w_stage2` keys that appear on `head_only_frozen` and `Y/micros.jsonl`.)

### 4.2 Independently Recomputed Paired Block Ratios (`median(B_tps) / median(A_tps)`)

| Suite (`g4_card_1`) | Block 1 (`ABBA`) | Block 2 (`BAAB`) | Block 3 (`ABBA`) | Block 4 (`BAAB`) | Block 5 (`ABBA`) | `p50` | `min` | `max` | Blocks `> 1.0` | Pre-Registered Gate (`p50 >= 1.05`, `>= 4/5`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `head_only_frozen` (Wall) | `3.972035` | `3.924663` | `3.920581` | `3.919599` | `3.916555` | **`3.920581`** | `3.916555` | `3.972035` | `5 / 5` | **PASS** |
| `head_only_frozen` (GPU Event) | `3.972295` | `3.924971` | `3.920820` | `3.919906` | `3.916836` | **`3.920820`** | `3.916836` | `3.972295` | `5 / 5` | **PASS** |
| `e2e_fixed_segment` (Wall) | `1.184983` | `1.184761` | `1.184731` | `1.180594` | `1.184673` | **`1.184731`** | `1.180594` | `1.184983` | `5 / 5` | **PASS** |
| `e2e_fixed_segment` (GPU Event) | `1.184984` | `1.184762` | `1.184732` | `1.180595` | `1.184674` | **`1.184732`** | `1.180595` | `1.184984` | `5 / 5` | **PASS** |

- **Exact Summary Match:** Independently recomputed wall-clock block ratios, `p50`, `min`, `max`, and `blocks_gt_1_0` match `timing_card_summary` in `ablation/timing.jsonl` to `0.00e+00` (`< 1e-12`) for both suites. GPU-event ratios agree with wall-clock ratios within `<= 3.1e-4` (`head_only_frozen`) and `<= 1.2e-6` (`e2e_fixed_segment`).
- **Median Absolute Throughput (Wall):**
  - `head_only_frozen`: Arm A `116,019.6 tok/s` vs Arm B `455,123.3 tok/s` (**`3.92x`**).
  - `e2e_fixed_segment`: Arm A `24,223.6 tok/s` vs Arm B `28,695.6 tok/s` (**`1.185x`**, `+18.5%` end-to-end).

### 4.3 Memory Footprint & GPU Telemetry Ranges (Measured Trials)

| Suite | Peak Alloc GB (Arm A) | Peak Alloc GB (Arm B) | Peak Alloc Delta (`B - A`) | Peak Reserved GB (A / B) | Temp (`°C`) | SM Clock (`MHz`) | Mem Clock (`MHz`) | Power (`W`) |
|---|---|---|---|---|---:|---:|---:|---:|
| `head_only_frozen` | `16.910–16.911` | `10.178–10.181` | **`-6.73 GB`** | `20.315` / `20.315` | `44.0–57.0` | `2332–2407` | `12481` | `420.2–547.7` |
| `e2e_fixed_segment` | `62.840–62.843` | `56.110–56.112` | **`-6.73 GB`** | `64.089` / `64.089` | `58.0–68.0` | `2392–2400` | `12481` | `431.8–461.4` |

Telemetry remained thermally stable with no clock throttling (`2392–2400 MHz` SM clock across all 20 measured `e2e_fixed_segment` trials).

---

## 5. Final Unblinded Verdict (`Arm B - Arm A`) & Claim Grading (E0/E1/E2)

Applying the cryptographically verified unblinding (`X = Arm A [bf16]`, `Y = Arm B [nvfp4_spike_split, residual_w_stage2=True]`) to R1's independently recomputed held-out pure-BF16 evaluation tables (`X/eval.jsonl` & `Y/eval.jsonl`):

### 5.1 Unblinded Held-Out `nats_per_token` Deltas: `Arm B (2-Stage Residual NVFP4) - Arm A (BF16)`

| Milestone | Updates | Arm A (`bf16`) Macro | Arm B (`nvfp4_res2`) Macro | Macro `B - A` | Max Domain `B - A` | `en_wiki` | `en_web` | `code` | `math` | `zh` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `0M` (`C0`) | `0` | `1.960762` | `1.960762` | `+0.000000` | `+0.000000` | `+0.000000` | `+0.000000` | `+0.000000` | `+0.000000` | `+0.000000` |
| `8M` | `61` | `2.003642` | `2.004377` | **`+0.000735`** | `+0.001814` (`zh`) | `+0.000505` | `+0.000070` | `+0.001375` | `-0.000090` | `+0.001814` |
| `16M` | `122` | `2.027494` | `2.028080` | **`+0.000585`** | `+0.004426` (`zh`) | `-0.002729` | `+0.000323` | `-0.000542` | `+0.001448` | `+0.004426` |
| `32M` | `244` | `2.040638` | `2.038513` | **`-0.002124`** | `+0.003283` (`zh`) | `-0.005637` | `-0.000514` | `-0.005472` | `-0.002282` | `+0.003283` |
| **`64M` (Endpoint)** | **`488`** | **`2.048138`** | **`2.044798`** | **`-0.003340`** | **`+0.001282`** (`zh`) | `-0.009286` | `-0.000790` | `-0.006326` | `-0.001581` | `+0.001282` |

- **Pre-Registered `64M` Conditional Closeness Gate (`prereg/thresholds.json`):**
  - Macro `B - A = -0.003340 <= +0.014 nats/tok` — **PASS**.
  - Max Domain `B - A = +0.001282 (zh) <= +0.056 nats/tok` — **PASS**.
  - Quality Stop rules (`2 consecutive > +0.042` or `single domain > +0.14`) — **NOT TRIGGERED**.
- **Pre-Registered `Arm A vs C0` Sanity Guard (`prereg/protocol.md` §5):**
  - **TRIGGERED:** Arm A (`bf16`) exceeds `+0.042 nats/tok` above `C0` on the 5-domain macro mean at four consecutive milestones (`8M: +0.042880`, `16M: +0.066733`, `32M: +0.079876`, `64M: +0.087376`), driven by out-of-distribution drift (`math: +0.128171`, `zh: +0.110635`, `code: +0.102918`, `en_wiki: +0.094432` at `64M`) during English-only `HuggingFaceFW/fineweb-edu` continued pretraining while in-distribution `en_web` returns to `C0` parity (`+0.000723` for Arm A, `-0.000067` for Arm B). Per binding `prereg/protocol.md` §5, this formally **downgrades the quality claim to exploratory**.

### 5.2 Explicit Contrast with Archived Negative `v0.3.1` 1-Stage Pilot (`studies/v031_1stage_pilot_negative/`)

| Metric | Archived `v0.3.1` 1-Stage NVFP4 (`studies/v031_1stage_pilot_negative/`) | `v0.4` 2-Stage Residual NVFP4 (`Res2`) | Improvement |
|---|---:|---:|---|
| Update-1 `grad_norm_pre_clip` ratio (`B / A`) | `1.209057` (`+20.91%`, `1.288407 / 1.065630`) | `1.001507` (`+0.15%`, `1.067291 / 1.065685`) | Eliminates `+20.9%` coherent trunk bias |
| `8M` (`u=61`) Macro `B - A` (`nats/tok`) | **`+0.073110`** (FAILED 8M pilot; `zh: +0.102382`, `en_wiki: +0.075647`) | **`+0.000735`** (`zh: +0.001814`) | `~99.5x` smaller `8M` gap |
| `64M` (`u=488`) Macro `B - A` (`nats/tok`) | Halted at `8M` (did not run to `64M`) | **`-0.003340`** (max domain `zh: +0.001282`) | Passes `64M` closeness gate |
| Same-card `head_only_frozen` `p50(B/A)` | `4.3731x` | `3.9206x` | Retains `3.92x` head speedup |
| Same-card `e2e_fixed_segment` `p50(B/A)` | `1.1923x` | `1.1847x` | Retains `+18.5%` E2E speedup (`-0.76%` delta) |

### 5.3 Exact Calm E2 Claim Scope & Mandatory Limitations (`prereg/protocol.md` §7)
- **Achieved Evidence Level:** **E2 (with mandatory Exploratory Quality Qualification per §5)**.
- **What Is Supported:** Under the fixed pre-registered setup (`Qwen/Qwen3-0.6B-Base@da87bfb608c1`, `N=16384, D=1024, V=151936, chunk=4096, GA=8`, `HuggingFaceFW/fineweb-edu`, `AdamW(fused=True)`, `seed_pair=20261214`, `0 -> 64M` tokens on `1` physical Blackwell `RTX PRO 6000` G4 card `g4_card_1`), replacing the chunked BF16 LM-Head backward VJP with 2-Stage Residual NVFP4 Spike-Split (`residual_w_stage2=True`, `native_fp32` `dH`/`dW`, `0` fallbacks across `46,848` NVFP4 GEMMs) achieved:
  1. `64M` held-out 5-domain macro `B - A = -0.003340 nats/tok` (max domain `zh: +0.001282 nats/tok`), passing the pre-registered conditional closeness thresholds (`<= +0.014` macro, `<= +0.056` max domain) with exploratory qualification due to the `Arm A vs C0` domain-shift sanity guard trigger;
  2. Same-card 5-block ABBA/BAAB throughput speedups of `3.9206x` (`min 3.9166x`, `max 3.9720x`, `5/5 > 1.0`) on `head_only_frozen` and `1.1847x` (`min 1.1806x`, `max 1.1850x`, `5/5 > 1.0`) on `e2e_fixed_segment`, alongside a `-6.73 GB` peak allocated memory reduction.
- **Explicit Non-Claims & Limitations:**
  - Single physical Blackwell G4 card (`g4_card_1`, sequential pairing); no multi-card or multi-node scaling claim.
  - Single seed pair (`20261214`); no multi-seed statistical generalization claim.
  - `64M`-token continued-pretraining horizon on English FineWeb-Edu with significant `Arm A vs C0` out-of-distribution drift (`+0.087 nats/tok` macro at `64M`); quality closeness is formally **exploratory** and does not establish long-horizon stability or lossless quantization.
  - No claim of transfer to untested model architectures, vocabulary/hidden shapes, optimizers, or non-Blackwell GPU architectures.

---

## 6. Signed R2 Engineering & Unblinding Verdict

R2_ENGINEERING_RECEIPTS_VERDICT: PASS
R2_SPEED_GATE_VERDICT: PASS
R2_UNBLINDING_COMMIT_VERDICT: PASS
R2_FINAL_VERDICT: PASS_E2_CONDITIONAL_CLOSENESS_AND_SPEED_GATE_WITH_EXPLORATORY_QUALIFICATION
