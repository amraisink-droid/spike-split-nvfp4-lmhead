# Independent R1 Blind Quality Audit Decision Report

- **Study Protocol:** `NS-Tau-P415-G4-v0.4-Public-Qwen3-Res2`
- **Pair ID:** `qwen3_06b_pair_002_res2_single_g4_seed20261214`
- **Auditor Role:** Independent R1 Blind Quality Auditor (`gemini-4-neon`, read-only on all evidence files)
- **Audit Scope:** Physically isolated blind bundle (`r1_blind_bundle`) containing `prereg/`, `hardware/c0_baseline_eval.jsonl`, `X/`, `Y/`, `BLIND_SHA256SUMS.txt`, and `CANONICAL_SHA256SUMS.txt`
- **Blinding Status:** Strictly blind (`X` and `Y` arm identities unknown; no inference attempted; all thresholds evaluated symmetrically under both `(X=A, Y=B)` and `(X=B, Y=A)` assignments)

---

## 1. Bundle Integrity, Blinding Hygiene & Pre-Registration Alignment

### 1.1 File Inventory & Blinding Hygiene
- **Total files inspected:** 20 regular files in the bundle.
- **Forbidden unblinding / timing files:** `0` found. Confirmed absence of `micros.jsonl`, `timing.jsonl`, arm-mapping files, or unblinding artifacts.
- **Timing column scan across all JSON and JSONL files:** `0` occurrences of `elapsed_wall_s`, `elapsed_gpu_ms`, `elapsed_total_s`, `wall_s`, `gpu_ms`, `elapsed_s`, `step_time_s`, or `tokens_per_sec`.

### 1.2 Cryptographic Hash Verification (Independently Recomputed)
- `BLIND_SHA256SUMS.txt`: **10 / 10** exact SHA-256 matches on disk (`0` failures).
- `prereg/prereg_SHA256SUMS.txt`: **6 / 6** exact SHA-256 matches on disk (`0` failures).
- `CANONICAL_SHA256SUMS.txt`: **14 / 14** present canonical files match identically (`0` failures), including:
  - `X/eval.jsonl`, `Y/eval.jsonl`
  - `X/snapshot_index.jsonl`, `Y/snapshot_index.jsonl`
  - `X/attempt_ledger.jsonl`, `Y/attempt_ledger.jsonl`
  - `hardware/c0_baseline_eval.jsonl`
  - All 7 files under `prereg/` (`manifest.json`, `protocol.md`, `thresholds.json`, `lr_schedule_488.json`, `shards_manifest.json`, `hardware_manifest.json`, `prereg_SHA256SUMS.txt`).

### 1.3 Run Metadata & Pre-Registration Alignment (`X/run_blind.json`, `Y/run_blind.json`, `prereg/manifest.json`)
All shared experimental control fields match identically between `X/run_blind.json`, `Y/run_blind.json`, and `prereg/manifest.json`:

| Field | `X == Y` | Matches `prereg/manifest.json` | Value |
|---|---|---|---|
| `manifest_sha256` | Exact | Exact (`sha256(prereg/manifest.json)`) | `5dad36da2abdb63c659361200653de7a8f9f730a627c07ad4e094f6f19689515` |
| `pair_id` | Exact | Exact | `qwen3_06b_pair_002_res2_single_g4_seed20261214` |
| `sampler_plan_sha256` | Exact | Exact | `ca66e791ecec5fdac81789b5f44600b579225e89616ef4965b830b7cd870433f` |
| `schedule_sha256` | Exact | Exact (`policy.schedule_content_sha256`) | `0a40af24f6f4ae3f31e65305b46d427ab9144d5b36644cd2fdb525996751f36c` |
| `c0_weight_fingerprint_sha256` | Exact | Exact (`c0.weight_sha256`) | `eb58798b44df71c06c97ab4e0dbf8e6b88fc7442479c24fb5faecd5e94197b92` |
| `seed_pair` | Exact | Exact | `20261214` |
| `shape` | Exact | Exact | `micro_batch=8, seq_len=2048, N=16384, D=1024, V=151936, chunk_tok=4096, GA=8` |
| `state_mode` / `primary_metric` | Exact | Exact | `weight_restart_fresh_opt` / `nats_per_token` |
| `successful_updates` / `committed_valid_tokens` | Exact | Exact | `488` / `63,963,136` |
| `exit_code` / `exit_reason` | Exact | N/A | `0` / `completed_target_updates` |

- **Attempt ledgers (`X/attempt_ledger.jsonl`, `Y/attempt_ledger.jsonl`):** Both arms cleanly executed two sequential attempts on `g4_card_1`:
  1. `att_001_pilot8m`: `0 -> 61` updates (`7,995,392` valid tokens), `exit_code=0`, `completed_target_updates`.
  2. `att_001_continue_64m`: resumed from `X_u0061_8M.pt` / `Y_u0061_8M.pt`, `61 -> 488` updates (`427` attempted steps, `3,416` completed microbatches, `63,963,136` cumulative valid tokens), `exit_code=0`, `completed_target_updates`.
- **Snapshot-to-Eval Integrity (`X/snapshot_index.jsonl`, `Y/snapshot_index.jsonl`):** Every milestone (`0M`, `8M`, `16M`, `32M`, `64M`) matches the exact pre-registered update and token counts in `prereg/thresholds.json`, every `eval.jsonl` `checkpoint_sha256` matches `eval_snapshot_sha256` in `snapshot_index.jsonl`, and both arms' `0M` `weight_fingerprint_sha256` equals `c0.weight_sha256`.
- **Non-material metadata observation:** Both `X/run_blind.json` and `Y/run_blind.json` record `"protocol": "NS-Tau-P415-G4-v0.3.1-Public-Qwen3-SingleG4"` (a cosmetic string inherited from the runner script), while their cryptographic `manifest_sha256` (`5dad36da...`), `pair_id`, `sampler_plan_sha256`, `schedule_sha256`, and `c0_weight_fingerprint_sha256` all bind strictly to the locked `v0.4` `prereg/manifest.json`. This is identical across `X` and `Y` and has zero effect on blinding or experimental validity.

---

## 2. Independent Counting, Trajectory & Data/LR Parity Audit

Recomputed directly from all 488 records of `X/updates_blind.jsonl` and `Y/updates_blind.jsonl` against `prereg/lr_schedule_488.json`:

### 2.1 Counting, Finiteness & Parity Invariants
- **Consecutive `successful_update`:** Exact `1..488` for both `X` and `Y`.
- **Committed valid tokens:** Exact `131,072` per update; exact cumulative `63,963,136` (`488 × 131,072`) for both `X` and `Y`.
- **Cursor progression:** Exact `cursor_before = u - 1`, `cursor_after = u`, ending at `cursor_after = 488` for both `X` and `Y`.
- **Optimizer step alignment:** Exact `adam_step_count == successful_update` on all `488 / 488` updates for both `X` and `Y`.
- **Commit & skip invariants:** `committed == True`, `nan_or_skip == False`, `n_micros_verified == 8` on all `488 / 488` updates for both `X` and `Y`.
- **Finiteness check:** `0` NaN/Inf values across all scalar metrics (`loss_nll_sum`, `loss_mean_nats`, `lr`, `grad_norm_pre_clip`, `grad_norm_post_clip`) and all `param_probes` entries on all `488 / 488` updates for both `X` and `Y`.
- **Loss recomputation (`loss_nll_sum / loss_denom_valid_tokens`):** Exact match (`max_abs_err = 0.000e+00`) for both `X` and `Y`.
- **Byte-for-byte data parity:** `micro_sample_digests_sha256` matches identically between `X` and `Y` on **`488 / 488`** updates.
- **Exact LR schedule parity (zero hidden resume ramp):** `lr` matches `prereg/lr_schedule_488.json` exactly on **`488 / 488`** updates for both `X` and `Y` (`u=1: 3.125e-6`, `u=16: 5.0e-5`, `u=488: 1.0e-5`, `0` mismatches, including across the `u=61 -> u=62` pilot-to-64M resume boundary).

### 2.2 Training Loss & Gradient-Norm Trajectories (`u = 1..488`)

| Metric | Arm `X` | Arm `Y` | Diff (`Y - X`) |
|---|---|---|---|
| `u=1` `loss_mean_nats` | `2.64646882` | `2.64646894` | `+1.192e-07` |
| `u=1` `grad_norm_pre_clip` | `1.06568515` | `1.06729078` | `+0.00160563` (`Y/X = 1.001507`, `+0.1507%`) |
| `u=61` (`8M`) `loss_mean_nats` | `2.59624788` | `2.59632966` | `+0.00008178` |
| `u=122` (`16M`) `loss_mean_nats` | `2.63179946` | `2.63228062` | `+0.00048116` |
| `u=244` (`32M`) `loss_mean_nats` | `2.65342352` | `2.65208548` | `-0.00133804` |
| `u=488` (`64M`) `loss_mean_nats` | `2.55094075` | `2.54978120` | `-0.00115955` |
| `1..488` `loss_mean_nats` mean | `2.66366021` | `2.66322788` | `-0.00043233` |
| `1..488` `loss_mean_nats` [min, max] | `[2.43115653, 2.91867661]` | `[2.43142438, 2.91865426]` | `[-0.00199437, +0.00242856]` |
| `u=61` (`8M`) `grad_norm_pre_clip` | `1.12405050` | `1.09458458` | `-0.02946592` |
| `u=122` (`16M`) `grad_norm_pre_clip` | `1.16105747` | `1.12846065` | `-0.03259682` |
| `u=244` (`32M`) `grad_norm_pre_clip` | `1.15251851` | `1.04007792` | `-0.11244059` |
| `u=488` (`64M`) `grad_norm_pre_clip` | `0.93920273` | `0.89440131` | `-0.04480141` |
| `1..488` `grad_norm_pre_clip` mean | `1.09501524` | `1.05270209` | `-0.04231315` |
| `1..488` `grad_norm_pre_clip` [min, max] | `[0.89860994, 3.29753494]` | `[0.86575043, 3.37439394]` | `[-0.56873930, +0.33013189]` |
| `1..488` clip count (`clipped == True`) | `349 / 488` (`71.52%`) | `253 / 488` (`51.84%`) | `-96` |

Both trajectories are smooth, finite, and tightly coupled across all 488 updates (mean training loss difference `Y - X = -0.000432 nats/tok`, Update-1 `grad_norm_pre_clip` ratio `1.001507`).

---

## 3. Independent Pure-BF16 Held-Out Evaluation Recomputation

### 3.1 Evaluator Invariants & `0M` Baseline Identity
Verified across every record in `hardware/c0_baseline_eval.jsonl`, `X/eval.jsonl`, and `Y/eval.jsonl`:
- `evaluator_pseudonym == "g4_card_1"` on all records (`0` exceptions).
- `evaluator_script_sha256 == 035f1711acbef8c91a6f422cae77d0a338388fb3bae7ae2306eefd2567ef979a` (matches `prereg/manifest.json`) on all records.
- `heldout_manifest_sha256 == a51342254bc7cb5923fce051bd90c35395b7dabeddd14ce5455c9c6a46f036b2` (matches `prereg/manifest.json`) on all records.
- `determinism_tf32_false == True`, `dropout_off == True`, `sr_off == True` on all `domain_eval` records.
- **Exact `0M` identity with `C0`:** `X` (`0M`) and `Y` (`0M`) match `hardware/c0_baseline_eval.jsonl` identically on `val_file_sha256`, `window_order_sha256`, `n_windows`, `seq_len`, `nll_sum`, `valid_tokens`, `nats_per_token`, `macro_mean_nats_per_token`, `micro_mean_nats_per_token`, `total_nll_sum`, and `total_valid_tokens` (`0` discrepancies).
- **Independent recomputation from raw `nll_sum / valid_tokens`:** `max_abs_err = 0.000e+00` for per-domain `nats_per_token`, 5-domain equal-weight macro mean, and micro mean across all milestones and arms.

### 3.2 Recomputed Held-Out `nats_per_token` (5 Domains + Equal-Weight Macro Mean)

| Milestone | Arm | Macro Mean | `en_wiki` | `en_web` | `code` | `math` | `zh` |
|---|---|---:|---:|---:|---:|---:|---:|
| `0M` | `C0` | `1.960762` | `2.536518` | `2.569324` | `0.857428` | `0.953969` | `2.886569` |
| `0M` | `X` | `1.960762` | `2.536518` | `2.569324` | `0.857428` | `0.953969` | `2.886569` |
| `0M` | `Y` | `1.960762` | `2.536518` | `2.569324` | `0.857428` | `0.953969` | `2.886569` |
| `8M` | `X` | `2.003642` | `2.594416` | `2.596522` | `0.850395` | `1.031365` | `2.945511` |
| `8M` | `Y` | `2.004377` | `2.594921` | `2.596592` | `0.851770` | `1.031276` | `2.947325` |
| `16M` | `X` | `2.027494` | `2.617012` | `2.598967` | `0.888540` | `1.055120` | `2.977832` |
| `16M` | `Y` | `2.028080` | `2.614283` | `2.599291` | `0.887998` | `1.056569` | `2.982258` |
| `32M` | `X` | `2.040638` | `2.628072` | `2.588228` | `0.925111` | `1.071612` | `2.990165` |
| `32M` | `Y` | `2.038513` | `2.622435` | `2.587715` | `0.919639` | `1.069331` | `2.993448` |
| `64M` | `X` | `2.048138` | `2.630951` | `2.570047` | `0.960346` | `1.082140` | `2.997205` |
| `64M` | `Y` | `2.044798` | `2.621665` | `2.569257` | `0.954020` | `1.080559` | `2.998487` |

### 3.3 Complete Paired Difference Tables (Both Blind Directions)

#### Direction 1: `Y - X` (Relevant if `X = Arm A`, `Y = Arm B`)

| Milestone | Macro `Y - X` | Max Domain `Y - X` | `en_wiki` | `en_web` | `code` | `math` | `zh` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `0M` | `+0.000000` | `+0.000000` | `+0.000000` | `+0.000000` | `+0.000000` | `+0.000000` | `+0.000000` |
| `8M` | `+0.000735` | `+0.001814` (`zh`) | `+0.000505` | `+0.000070` | `+0.001375` | `-0.000090` | `+0.001814` |
| `16M` | `+0.000585` | `+0.004426` (`zh`) | `-0.002729` | `+0.000323` | `-0.000542` | `+0.001448` | `+0.004426` |
| `32M` | `-0.002124` | `+0.003283` (`zh`) | `-0.005637` | `-0.000514` | `-0.005472` | `-0.002282` | `+0.003283` |
| `64M` | `-0.003340` | `+0.001282` (`zh`) | `-0.009286` | `-0.000790` | `-0.006326` | `-0.001581` | `+0.001282` |

#### Direction 2: `X - Y` (Relevant if `X = Arm B`, `Y = Arm A`)

| Milestone | Macro `X - Y` | Max Domain `X - Y` | `en_wiki` | `en_web` | `code` | `math` | `zh` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `0M` | `+0.000000` | `+0.000000` | `+0.000000` | `+0.000000` | `+0.000000` | `+0.000000` | `+0.000000` |
| `8M` | `-0.000735` | `+0.000090` (`math`) | `-0.000505` | `-0.000070` | `-0.001375` | `+0.000090` | `-0.001814` |
| `16M` | `-0.000585` | `+0.002729` (`en_wiki`) | `+0.002729` | `-0.000323` | `+0.000542` | `-0.001448` | `-0.004426` |
| `32M` | `+0.002124` | `+0.005637` (`en_wiki`) | `+0.005637` | `+0.000514` | `+0.005472` | `+0.002282` | `-0.003283` |
| `64M` | `+0.003340` | `+0.009286` (`en_wiki`) | `+0.009286` | `+0.000790` | `+0.006326` | `+0.001581` | `-0.001282` |

### 3.4 Complete Deltas vs `C0` (`X - C0` and `Y - C0`)

#### Arm `X - C0`

| Milestone | Macro `X - C0` | Max Domain `X - C0` | `en_wiki` | `en_web` | `code` | `math` | `zh` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `0M` | `+0.000000` | `+0.000000` | `+0.000000` | `+0.000000` | `+0.000000` | `+0.000000` | `+0.000000` |
| `8M` | `+0.042880` | `+0.077396` (`math`) | `+0.057898` | `+0.027198` | `-0.007033` | `+0.077396` | `+0.058942` |
| `16M` | `+0.066733` | `+0.101151` (`math`) | `+0.080494` | `+0.029643` | `+0.031112` | `+0.101151` | `+0.091263` |
| `32M` | `+0.079876` | `+0.117643` (`math`) | `+0.091554` | `+0.018904` | `+0.067683` | `+0.117643` | `+0.103595` |
| `64M` | `+0.087376` | `+0.128171` (`math`) | `+0.094432` | `+0.000723` | `+0.102918` | `+0.128171` | `+0.110635` |

#### Arm `Y - C0`

| Milestone | Macro `Y - C0` | Max Domain `Y - C0` | `en_wiki` | `en_web` | `code` | `math` | `zh` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `0M` | `+0.000000` | `+0.000000` | `+0.000000` | `+0.000000` | `+0.000000` | `+0.000000` | `+0.000000` |
| `8M` | `+0.043615` | `+0.077306` (`math`) | `+0.058403` | `+0.027268` | `-0.005658` | `+0.077306` | `+0.060756` |
| `16M` | `+0.067318` | `+0.102599` (`math`) | `+0.077765` | `+0.029967` | `+0.030570` | `+0.102599` | `+0.095689` |
| `32M` | `+0.077752` | `+0.115361` (`math`) | `+0.085916` | `+0.018391` | `+0.062211` | `+0.115361` | `+0.106878` |
| `64M` | `+0.084036` | `+0.126590` (`math`) | `+0.085146` | `-0.000067` | `+0.096592` | `+0.126590` | `+0.111917` |

---

## 4. Strict Application of Pre-Registered Quality Thresholds (`prereg/thresholds.json` & `prereg/protocol.md` §5)

All thresholds are evaluated strictly and symmetrically under both possible unblinding assignments:

| Pre-Registered Gate (`nats_per_token`) | Threshold | Assignment 1 (`X=A, Y=B`) | Assignment 2 (`X=B, Y=A`) |
|---|---|---|---|
| `64M` Conditional Closeness (Macro `B - A`) | `<= +0.014` | `-0.003340` (**PASS**) | `+0.003340` (**PASS**) |
| `64M` Conditional Closeness (Max Domain `B - A`) | `<= +0.056` | `+0.001282` (`zh`, **PASS**) | `+0.009286` (`en_wiki`, **PASS**) |
| Quality Stop (2 Consecutive Macro `B - A > +0.042`) | None allowed | `0` pairs (**PASS / NOT TRIGGERED**) | `0` pairs (**PASS / NOT TRIGGERED**) |
| Quality Stop (Any Single Domain `B - A > +0.14`) | None allowed | `0` hits (**PASS / NOT TRIGGERED**) | `0` hits (**PASS / NOT TRIGGERED**) |
| Baseline (`Arm A vs C0`) Sanity Guard — 2 Consecutive Macro `> +0.042` | `<= +0.042` | **TRIGGERED** (`8M: +0.042880`, `16M: +0.066733`, `32M: +0.079876`, `64M: +0.087376`) | **TRIGGERED** (`8M: +0.043615`, `16M: +0.067318`, `32M: +0.077752`, `64M: +0.084036`) |
| Baseline (`Arm A vs C0`) Sanity Guard — Single Domain `> +0.14` | `<= +0.14` | Not triggered (max `math` `64M`: `+0.128171`) | Not triggered (max `math` `64M`: `+0.126590`) |

### Scientific & Protocol §5 Interpretation of the `Arm A vs C0` Sanity Guard Trigger
- **Unambiguous Guard Trigger:** Under **both** possible unblinding assignments (`Arm A = X` and `Arm A = Y`), the baseline arm exceeds `+0.042 nats/tok` above `C0` on the 5-domain macro mean at **four consecutive milestones** (`8M`, `16M`, `32M`, `64M`, reaching `+0.087376` for `X` and `+0.084036` for `Y` at `64M`). Neither arm breaches the `+0.14` single-domain ceiling.
- **Empirical Domain Pattern:** The `vs C0` drift is concentrated in domains outside the English-only `HuggingFaceFW/fineweb-edu` continued-pretraining corpus (`math`: `+0.128`/`+0.127`, `zh`: `+0.111`/`+0.112`, `code`: `+0.103`/`+0.097`, `en_wiki`: `+0.094`/`+0.085` at `64M`), whereas the in-distribution `en_web` domain returns to `C0` parity at `64M` (`X - C0 = +0.000723`, `Y - C0 = -0.000067`).
- **Mandatory Pre-Registered Consequence (`prereg/protocol.md` §5):** Regardless of this plausible domain-shift mechanism, the pre-registered rule is explicit and binding: *"Arm A vs C0 sanity guard: same +0.042 (2 consecutive) / +0.14 (single domain); violation downgrades quality claim to exploratory."* Therefore, while the paired closeness between `X` and `Y` passes by a wide margin under both assignments (`|mean(Y - X)| = 0.003340 <= 0.014`, `max_domain <= 0.009286 <= 0.056`), the formal quality claim **must be downgraded to exploratory / conditional on English-only continued-pretraining domain drift** in all post-unblinding reports and releases.

---

## 5. Signed Blind Audit Decision

`R1_BLIND_INTEGRITY_VERDICT: PASS`
`R1_PAIRED_CLOSENESS_64M_BOTH_ASSIGNMENTS: PASS`
`R1_BASELINE_VS_C0_SANITY_GUARD: TRIGGERED_EXPLORATORY_QUALIFICATION`
`R1_OVERALL_BLIND_DECISION: PASS_INTEGRITY_AND_PAIRED_CLOSENESS_WITH_EXPLORATORY_QUALIFICATION`
