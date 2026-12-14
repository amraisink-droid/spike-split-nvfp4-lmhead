# Pre-Registered Paired Study Protocol: Blackwell Native NVFP4 Spike-Split LM-Head on Public Qwen3-0.6B-Base

**Protocol ID:** `NS-Tau-P415-G4-v0.3.1-Public-Qwen3-SingleG4`  
**Supersedes:** `NS-Tau-P415-G4-v0.3-Public-Qwen3` (pre-launch single-card sequential amendment: platform returned HTTP `412 Precondition Failed` across 405 attempts when requesting a 2nd concurrent G4 on the same account; zero training or timing had run prior to this amendment. Executing Arm X and Arm Y sequentially on the exact same physical `g4_card_1` eliminates cross-card silicon/thermal variance while keeping all P1, ABBA/BAAB, counting, blinding, and quality gates identical.)  
**Date:** 2026-12-14

## 1. Objective, Fixed Controls, and Single Intervention

From the exact same public **`Qwen/Qwen3-0.6B-Base`** checkpoint (pinned to immutable HuggingFace commit SHA `da87bfb608c14b7cf20ba1ce41287e8de496c0cd`, `D=1024`, `V=151936`, `L=28`, tied input/output embeddings `embed_tokens.weight is lm_head.weight`), evaluate the quality cost and speed/memory impact of replacing **only** the LM-Head backward VJP:

| Dimension | Arm A (Reference) | Arm B (Treatment) |
|---|---|---|
| Backbone & C0 | Public `Qwen/Qwen3-0.6B-Base@da87bfb608c1`, FP32 master weights + `torch.amp.autocast("cuda", dtype=torch.bfloat16)` SDPA Transformer trunk | Identical |
| Forward logits & targets | Identical `F.linear(hc_bf16, W_bf16)` logits, identical uint32 hard labels (`0 <= y < 151936`), identical valid-token reduction (`N=16384`, `chunk=4096`) | Identical semantics; forward equivalence explicitly gated in P1 |
| LM-Head backward VJP | `compute_universal_lm_head_ce(mode="bf16", direct_grad_accum=False)` (chunked BF16 matmul + FP32 dW accumulation; reference, NOT FP32 mathematical gold standard) | `compute_universal_lm_head_ce(mode="nvfp4_spike_split", zero_sum_renorm=True, independent_dw_zerosum=True, use_sr=True, apply_h16=False, direct_grad_accum=False)` |
| Native `dW` epilogue | BF16 matmul -> FP32 accum | Pre-registered **`native_fp32`** cuBLASLt Blackwell NVFP4 (`V=151936, D=1024, K=4096`), verified via `nvfp4_plan_uses_native_fp32 == True` |
| Optimizer & LR | `state_mode = weight_restart_fresh_opt`: `torch.optim.AdamW(betas=(0.9,0.95), eps=1e-8, wd=0.05 decay / 0.0 nodecay, fused=True)`; explicit locked 488-update numeric LR schedule (`warmup 16 -> peak 5e-5 -> cosine 1e-5`, zero hidden ramp) | Identical |
| Batch geometry & data | `micro_batch=8, seq_len=2048 -> N=16384, GA=8 -> 131,072 valid tokens/update`, locked CPU `DeterministicBatchPlan(seed_pair=20261214)` over pinned public `HuggingFaceFW/fineweb-edu` (`sample-10BT`) | Identical byte-for-byte microbatch stream |
| SR RNG isolation | N/A | Deterministic 63-bit key derived solely from `(seed_pair, sr_counter)`; `sr_dev_cnt=None`; PyTorch CPU/CUDA RNG untouched; snapshots do not reset `sr_counter` |

The primary comparison is the full replacement of the LM-Head VJP (BF16 vs NVFP4 Spike-Split). Observed differences cannot be attributed exclusively to "4-bit quantization" or "independent dual zero-sum" in isolation without separate ablations.

## 2. P0 Pre-Checks, Dual-GPU Parity, and Counting Contract

- **Dedicated Blackwell G4 GPU (`g4_card_1`)**: `NVIDIA RTX PRO 6000 Blackwell Server Edition`, 96 GB, `sm_120a`, MIG Disabled (physical UUID recorded privately, pseudonymized as `g4_card_1`). Because the compute platform limits concurrency to 1 G4 per account (`HTTP 412 Precondition Failed`), Arm X and Arm Y execute **sequentially** on the exact same physical GPU (`g4_card_1`), each in a fresh isolated Python process restoring the exact same read-only C0 (`Qwen/Qwen3-0.6B-Base@da87bfb608c1`), fresh `AdamW(fused=True)`, locked `seed_pair=20261214`, and identical read-only `.u32.bin` dataset shards.
- **Same-card timing (ABBA/BAAB)**: Run 5 complete interleaved blocks (`odd=ABBA, even=BAAB`) on `g4_card_1` for BOTH `head_only_frozen` and `e2e_fixed_segment`. Pre-registered usable-speed gate on `g4_card_1`: `p50(B/A) >= 1.05` AND `>= 4/5` blocks `> 1.0`. Thermal/clock telemetry is recorded on every trial.
- **Counting contract**: `attempted_step`, `completed_microbatches`, `successful_updates`, and `committed_valid_tokens` are tracked independently. Cursor, valid tokens, and `sr_counter` commit ONLY after all `GA=8` microbatches complete backward, pass the shared CUDA stream fence, pass 1-to-1 `(attempt, update, micro, chunk_start, chunk_end, role)` receipt validation, finish `opt.step()` + `refresh_caches()` + post-step fence + finiteness/tying checks. Skipping a failed step to consume the next batch is strictly prohibited.

## 3. Main-Shape P1 Operator & A/A Gates (Required Before R0 Sign-Off)

Executed on real `Qwen/Qwen3-0.6B-Base` hidden states at exact main shape `(N=16384, D=1024, V=151936, chunk=4096)`:
1. **Forward equivalence**: 3 frozen real FineWeb-Edu batches (2 normal + 1 lowest-margin bucket selected from 16 windows) + 8 edge/mask counterexamples (`target==top1`, `target!=top1`, `tie`, `ultra_high_conf`, `zero_tail`, `last_chunk_boundary`, `partial_masked`, `all_masked`). Independent FP32 (`TF32=False`) + 128-row FP64 LSE/CE oracle on identical BF16 logits. Gate: `abs_err <= 2e-4 * max(1.0, |ref|)`, invalid-row loss & dH exact `0.0`. Frozen sample exported for independent R0 recomputation.
2. **Backward gradient accuracy**: Primary oracle = exact FP32 (`TF32=False`) backward from identical BF16 logits (separate Full-FP32 logits column reported independently). Gate on EACH regular batch individually (no averaging across batches): both `dH` and `dW_head` satisfy `rel_l2 <= 0.05` and `cos_sim >= 0.995`, all finite. Stratified error by `p_y`, `tail_mass`, and `target==top1`. Non-unit upstream (`0.375`) and `GA=4` tied embedding accumulation verified.
3. **FP64 decoded dual-layout zero-sum**: Decode all 4096 rows × 151,936 vocab of BOTH `R` (`q_u8/q_sf`) and `C` (`qt_u8/qt_sf`) 128×4 swizzled NVFP4 buffers in exact FP64 using actual GPU-executed `(rs_r, rs_c)`. Pre-stage gate: max `|sum g| / sum |g| <= 1e-4` on non-zero rows.
4. **Dispatch & A/A gates**: Positive main-shape NVFP4 hit (`8` role-hits per micro = `4 chunks × {dH, dW}`, `fallback=None`, `dw_plan=native_fp32`); negative bad-shape (`N=100`, `D=100`, CPU) MUST raise `DispatchContractViolation`; A/A save→reload→next-update test passed for BOTH Arm A and Arm B (exact `sr_counter`, exact `adam_step_count`, exact batch digest, loss diff `< 5e-4`, grad norm diff `< 5e-3`).

## 4. Same-Card Timing Protocol (ABBA / BAAB)

On **`g4_card_1`**, run 5 complete interleaved blocks (odd `ABBA`, even `BAAB`) for TWO separate suites:
- `head_only_frozen`: identical frozen C0 `(H, W, y)` full head forward+backward.
- `e2e_fixed_segment`: restores identical full C0/AdamW/RNG/cache before every letter, executes `2` full updates (`262,144` valid tokens).
- Primary speed metric: same-card paired block ratio `median(B_tps) / median(A_tps)` (p50, min, max, count > 1.0). Pre-registered usable-speed gate: `p50 >= 1.05` and `>= 4/5` blocks `> 1.0` on `g4_card_1`. Note: single-card coverage (`1` physical G4) is explicitly stated in final claims per §7.

## 5. Paired Training Milestones, Evaluation, and Stopping Rules

- **Budget & Milestones** (`131,072` valid tokens/update, 60-minute cap per arm):
  - `0M`: `0` updates (`0` tokens)
  - `8M`: `61` updates (`7,995,392` tokens) — **Go/No-Go pilot gate** (both arms must pass hard & quality checks before continuing!)
  - `16M`: `122` updates (`15,990,784` tokens)
  - `32M`: `244` updates (`31,981,568` tokens)
  - `64M`: `488` updates (`63,963,136` tokens) — **Pre-registered primary endpoint**
- **Same-Physical-GPU Pure-BF16 Evaluator**: All snapshots from BOTH blind arms `X` and `Y` are evaluated sequentially on **`g4_card_1`** using pure `bfloat16` `Qwen3-0.6B-Base` (`model.eval()`, `TF32=False`, FP64 NLL accumulation, dropout OFF, SR OFF) across 5 disjoint public held-out domains (`en_wiki`, `en_web`, `code`, `math`, `zh`).
- **Primary metric & pre-registered thresholds (`nats_per_token`, equal-weight 5-domain macro mean)**:
  - Conditional closeness at primary endpoint (`64M`, `488` updates): `mean(B - A) <= +0.014 nats/tok` AND `max_domain(B - A) <= +0.056 nats/tok`.
  - Quality stop: 2 consecutive common milestones with `mean(B - A) > +0.042 nats/tok` OR any single domain `> +0.14 nats/tok`.
  - Arm A vs C0 sanity guard: same `+0.042` (2 consecutive) / `+0.14` (single domain); violation downgrades quality claim to exploratory.
  - Hard stop: any NaN/Inf, fallback, missing/wrong-role receipt, stale cache, broken weight tying, or LR/data drift immediately halts the formal comparison.

## 6. Independent Review Gates (Separation of Duties)

Independent reviewer: **`gemini-4-neon` (`reasoning_effort="medium"`)** (read-only auditor; never edits source code or logs):
- **R0 (Pre-launch)**: Audits protocol, standalone CUDA C++ & Python source, zero-null `prereg/manifest.json`, P1 main-shape gates, negative dispatch, A/A save/reload, and independently recomputes LSE/CE & dH error on the frozen sample. Must sign `PASS` before paired training starts.
- **R1 (Blind Quality Audit)**: Operates inside physically isolated `audit/r1_blind_bundle/` containing ONLY `prereg/` and blinded `X/` & `Y/` logs (no arm mapping, no `micros.jsonl`, no `timing.jsonl`, no wall/GPU timing columns). Independently recomputes updates, valid tokens, per-domain `nats/token`, deltas, and signs `audit/r1_blind_decision.md`.
- **R2 (Engineering & Unblinding Audit)**: Audits `X/micros.jsonl` & `Y/micros.jsonl` dispatch receipts (0 fallback, exact chunk/role hits, `native_fp32`), recomputes per-card ABBA/BAAB timing from raw `ablation/timing.jsonl`, verifies `SHA256SUMS.txt` and sealed mapping commitment SHA, unblinds `X`/`Y`, and signs `audit/r2_engineering_unblind_decision.md`.
- **R3 (Pre-GitHub Release Audit)**: Audits the repository for zero credentials/tokens/private paths/GPU UUIDs/private backbone leakage, verifies strict E0/E1/E2 claim compliance in `README.md`, and signs `audit/r3_release_decision.md`.

## 7. Claim Grading (E0 / E1 / E2)

- **E0**: Specification only.
- **E1**: Verified main-shape frozen replay on `Qwen3-0.6B-Base` (`D=1024, V=151936, chunk=4096`) — no stability/lossless claims.
- **E2**: Completed single-seed paired study (`0 -> 64M` tokens) under fixed `Qwen/Qwen3-0.6B-Base`, FineWeb-Edu, AdamW, and Blackwell G4 conditions. Reports exact observed held-out `B - A` delta and per-card ABBA/BAAB block ratios with ranges. Does NOT claim long-horizon stability, multi-seed generalization, lossless quantization, or transfer to untested architectures/hardware.
