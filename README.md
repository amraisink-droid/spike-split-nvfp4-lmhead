# Spike-Split NVFP4 LM-Head (`sm_120a`)

Standalone Blackwell (`sm_120a`) CUDA C++ / inline-PTX **2-Stage Residual NVFP4 Row-Absorbed Spike-Split Cross-Entropy LM-Head** for large-vocabulary language model training, with a pre-registered, independently audited paired study on public **`Qwen/Qwen3-0.6B-Base`** (`D=1024, V=151936, L=28`, tied input/output embeddings).

> **Evidence Level & Scope (`E2`, Exploratory Quality Qualification):** All timing, operator accuracy, and paired training numbers below are audited under protocol `NS-Tau-P415-G4-v0.4-Public-Qwen3-Res2` on `1` physical Blackwell GPU (`NVIDIA RTX PRO 6000 Blackwell Server Edition`, `sm_120a`), `1` seed pair (`20261214`), `0 -> 64M` valid tokens (`488` updates) of English-only `HuggingFaceFW/fineweb-edu` continued pretraining. Per pre-registered §5, the `Arm A vs C0` out-of-distribution drift guard triggered during English-only continued pretraining, so quality closeness is formally qualified as **exploratory**. This repository makes **no claim** of lossless quantization, multi-seed generalization, long-horizon (>64M) stability, or transfer to untested architectures/GPUs.

---

## 1. Key Results Summary (`Qwen/Qwen3-0.6B-Base`, `N=16384, D=1024, V=151936, chunk=4096`)

### 1.1 Same-Card 5-Block Interleaved `ABBA/BAAB` Timing & Memory (`g4_card_1`)

Measured on the same physical Blackwell GPU across 5 complete interleaved blocks (`odd=ABBA`, `even=BAAB`, `40` measured trials, `0` fallbacks, `native_fp32` epilogue for both `dH` and `dW`; raw log: [`ablation/timing.jsonl`](ablation/timing.jsonl)):

| Benchmark Suite | Arm A (`bf16` chunked) Median | Arm B (`nvfp4_res2`) Median | Paired Block Ratio `p50 (B / A)` | Range `[min, max]` | Blocks `> 1.0` | Peak Alloc VRAM (`B - A`) |
|---|---:|---:|---:|---|---:|---:|
| **`head_only_frozen`** (LM-Head Fwd+Bwd) | `116,020 tok/s` (`141.2 ms`) | `455,123 tok/s` (`36.0 ms`) | **`3.9206x`** | `[3.9166x, 3.9720x]` | `5 / 5` | **`-6.73 GB`** (`16.91 -> 10.18 GB`) |
| **`e2e_fixed_segment`** (Full Qwen3 Step) | `24,224 tok/s` | `28,696 tok/s` | **`1.1847x`** (`+18.5%`) | `[1.1806x, 1.1850x]` | `5 / 5` | **`-6.73 GB`** (`62.84 -> 56.11 GB`) |

*(GPU-event ratios match wall-clock ratios within `<= 3.1e-4`: `3.9208x` head-only, `1.1847x` E2E. Uncontrolled full `61 -> 488` continued-pretraining wall times on `g4_card_1` were `39.85 min` for Arm A vs `33.77 min` for Arm B, a `1.1802x` ratio.)*

### 1.2 Paired `0M -> 64M` Held-Out Pure-BF16 Evaluation (`5` Public Domains)

Both arms train from identical public `Qwen/Qwen3-0.6B-Base@da87bfb608c1` FP32 master weights + BF16 autocast SDPA trunk + `AdamW(fused=True)` + locked 488-update LR schedule + byte-identical microbatch stream (`3,904 / 3,904` verified SHA-256 digests), differing **only** in the LM-Head backward VJP. All checkpoints are evaluated on the same physical GPU in pure BF16 (`TF32=False`, FP64 NLL sum, dropout OFF, SR OFF; raw logs: [`X/eval.jsonl`](X/eval.jsonl), [`Y/eval.jsonl`](Y/eval.jsonl)):

| Milestone | Updates | Valid Tokens | Arm A (`bf16`) Macro `nats/tok` | Arm B (`nvfp4_res2`) Macro `nats/tok` | **Macro `B - A`** | Max Domain `B - A` | `en_wiki` | `en_web` | `code` | `math` | `zh` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `0M` (`C0`) | `0` | `0` | `1.960762` | `1.960762` | `+0.000000` | `+0.000000` | `+0.000000` | `+0.000000` | `+0.000000` | `+0.000000` | `+0.000000` |
| `8M` | `61` | `7,995,392` | `2.003642` | `2.004377` | **`+0.000735`** | `+0.001814` (`zh`) | `+0.000505` | `+0.000070` | `+0.001375` | `-0.000090` | `+0.001814` |
| `16M` | `122` | `15,990,784` | `2.027494` | `2.028080` | **`+0.000585`** | `+0.004426` (`zh`) | `-0.002729` | `+0.000323` | `-0.000542` | `+0.001448` | `+0.004426` |
| `32M` | `244` | `31,981,568` | `2.040638` | `2.038513` | **`-0.002124`** | `+0.003283` (`zh`) | `-0.005637` | `-0.000514` | `-0.005472` | `-0.002282` | `+0.003283` |
| **`64M`** | **`488`** | **`63,963,136`** | **`2.048138`** | **`2.044798`** | **`-0.003340`** | **`+0.001282`** (`zh`) | `-0.009286` | `-0.000790` | `-0.006326` | `-0.001581` | `+0.001282` |

- **Pre-registered `64M` conditional closeness bar (`<= +0.014` macro, `<= +0.056` max domain):** **PASS** (`-0.003340` macro, `+0.001282` max domain).
- **Pre-registered `Arm A vs C0` sanity guard (`> +0.042` on 2 consecutive milestones):** **TRIGGERED** (`Arm A - C0`: `8M +0.0429`, `16M +0.0667`, `32M +0.0799`, `64M +0.0874`; `Arm B - C0` tracks identically at `8M +0.0436` to `64M +0.0840`) because English-only FineWeb-Edu continued pretraining induces out-of-distribution drift on `math`/`zh`/`code`/`en_wiki`, while in-distribution `en_web` returns to `C0` parity (`2.5700` / `2.5693` vs `C0 2.5693`). Per protocol §5, this formally qualifies the paired closeness result as **exploratory**.

---

## 2. Algorithm & Root-Cause Discovery: Why 1-Stage Failed and 2-Stage Residual NVFP4 Works

### 2.1 Spike-Split Row-Absorbed Dual-NVFP4 Backward

In large-vocabulary cross-entropy backward ($G = P - Y \in \mathbb{R}^{N \times V}$), the target entry $p_y - 1$ and top-1 prediction $p_{\text{top1}}$ dominate each row's dynamic range while tens of thousands of tiny non-negative tail probabilities carry non-negligible total mass. Our operator splits each row into:
1. **Exact FP32 Spike Bypass:** $(y, \text{top1})$ are accumulated in FP32 directly into `dH` and `dW` (`p415_head_dh_and_hscale_nvfp4_kernel`, `p415_head_dw_spike_add_kernel`).
2. **Confidence-Decoupled Row-Scaled Dual-NVFP4 Tail:** Using $s_i = e^{m_i} / (2048 Z_i)$, the normalized tail $p_{ij}/s_i = 2048 e^{z_{ij} - m_i}$ cancels $Z_i$ identically and is quantized in a single fused `64x64` SMEM pass (`p415_ce_dual_nvfp4_64x64_kernel`) into both row-major `Q` (for `dH`) and transposed `Q^T` (for `dW`) using Blackwell `cvt.rn.satfinite.e2m1x2.f32`, unbiased 32-bit stochastic rounding (`use_sr=True`), and `128x4` swizzled `UE4M3` block scales.
3. **Independent Bit-Exact `uint64_t x1024` Dual Zero-Sum:** Because `Q` and `Q^T` are quantized along orthogonal 16-element blocks, sharing a single zero-sum correction factor leaves up to `0.257` relative row-sum residual on the `dW` layout. Accumulating exact integer `x1024` sums for both `R` and `C` layouts produces independent scales `rs_R` (for `dH`) and `rs_C` (absorbed into `H_scaled = diag(rs_C) H` for `dW`), reducing decoded FP64 pre-stage row-sum residuals to **`5.29e-8` (`R`)** and **`5.14e-8` (`C`)**.

### 2.2 Negative Pilot (`v0.3.1`, Preserved) & Cross-Token Coherent Bias Fix (`v0.4`)

Our initial pre-registered 1-stage study (`NS-Tau-P415-G4-v0.3.1-Public-Qwen3-SingleG4`, preserved verbatim in [`studies/v031_1stage_pilot_negative/`](studies/v031_1stage_pilot_negative/)) passed all single-batch per-token gradient gates (`dH rel_l2 <= 0.026`, `cos >= 0.9996`), yet **failed the 8M Go/No-Go pilot** with `B - A = +0.073110 nats/tok` (`zh: +0.102382`) and `+20.9%` Update-1 trunk `grad_norm` inflation.

Forensic decomposition revealed a failure mode invisible to per-token error metrics:
- Deterministic RTN 1-stage NVFP4 quantization of the static weight matrix $W$ has `9.54%` relative L2 error ($\Delta W = W_0 - W_{\text{bf16}}$).
- Because the tail probabilities $R \ge 0$ are strictly non-negative, the term $R \Delta W$ projects the **same fixed error vector** $\Delta\mu = \bar{p}_{\text{tail}}^\top \Delta W$ coherently onto **every token** across the `131,072`-token update (`cos = 0.9969` with total mean `dH` error). When backpropagated into high-RMS residual channels in Qwen3, this coherent bias amplified early MLP gradients by `94%–167%`.
- Meanwhile, stochastic-rounded `Q` contributed negligible cross-token bias.

**`v0.4` Fix (`p415_nvfp4_t_residual_bf16_kernel`):** Once per optimizer step during cache refresh (`~0.15 ms`), we compute the exact GPU dequantization residual $W_{\text{res}} = \text{BF16}(W_{\text{bf16}} - W_0)$ and quantize a Stage-1 NVFP4^T factor $W_1$, reducing weight reconstruction error **`10.98x`** (`9.54% -> 0.87%`). During `dH` backward, we accumulate `dH_tail = Q @ W_0 + Q @ W_1` directly in native FP32 cuBLASLt (`dW` stays single-stage native FP32 NVFP4):

| Diagnostic / Pilot Metric | Archived `v0.3.1` 1-Stage ([`studies/v031_1stage_pilot_negative/`](studies/v031_1stage_pilot_negative/)) | `v0.4` 2-Stage Residual (`Res2`) | Change |
|---|---:|---:|---|
| Weight reconstruction `rel_l2` (`W [151936, 1024]`) | `0.09541` | `0.00869` | **`10.98x` lower** |
| Real-batch coherent `dH` bias (`\|\|mean(ddH)\|\|/\|\|mean(dH)\|\|`) | `~0.199` (`2.3–3.3x` worse than BF16) | `0.0379–0.0529` (lower than BF16 `0.0600–0.0861`) | **`~4x` lower** |
| Update-1 (`GA=8`) trunk `grad_norm` ratio `B / A` | `1.2091` (`+20.91%`) | `1.0015` (`+0.15%`, `global_596m_grad_cos = 0.9936`) | **`139x` lower inflation** |
| `8M` (`61` updates) held-out macro `B - A` (`nats/tok`) | `+0.073110` (**FAILED 8M pilot**) | **`+0.000735`** (`zh: +0.001814`) | **`99.5x` smaller gap** |
| `64M` (`488` updates) held-out macro `B - A` (`nats/tok`) | Halted at `8M` | **`-0.003340`** (max domain `zh: +0.001282`) | Passes closeness gate |
| Same-card `e2e_fixed_segment` `p50(B/A)` | `1.1923x` | **`1.1847x`** | `-0.76%` E2E cost |

---

## 3. Independent Audit Trail & Cryptographic Evidence

Every stage of `v0.4` was audited by an independent read-only reviewer (`gemini-4-neon`, `reasoning_effort=medium`) under strict separation of duties:

- **R0 Pre-Launch Audit ([`audit/r0_signoff.md`](audit/r0_signoff.md)):** `R0_VERDICT: PASS` — verified zero-null [`prereg/manifest.json`](prereg/manifest.json), all `13/13` source file hashes, `21/21` main-shape P1 operator/coherent-bias/A-A gates ([`ablation/operator_gate.jsonl`](ablation/operator_gate.jsonl)), and independent Python FP64 LSE/CE (`max_abs_diff = 3.55e-15`) & `dH` recomputation.
- **R1 Physically Isolated Blind Quality Audit ([`audit/r1_blind_decision.md`](audit/r1_blind_decision.md)):** `R1_BLIND_INTEGRITY_VERDICT: PASS`, `R1_PAIRED_CLOSENESS_64M_BOTH_ASSIGNMENTS: PASS`, `R1_BASELINE_VS_C0_SANITY_GUARD: TRIGGERED_EXPLORATORY_QUALIFICATION` — verified `488/488` byte-identical microbatch digests, exact LR match, `0` NaN/skips, and `0.000e+00` NLL recomputation error without access to arm identities or timing.
- **R2 Engineering Receipts & Cryptographic Unblinding ([`audit/r2_engineering_unblind_decision.md`](audit/r2_engineering_unblind_decision.md)):** `R2_ENGINEERING_RECEIPTS_VERDICT: PASS`, `R2_SPEED_GATE_VERDICT: PASS`, `R2_UNBLINDING_COMMIT_VERDICT: PASS` — verified `25/25` hashes in [`audit/SHA256SUMS.txt`](audit/SHA256SUMS.txt), `13/13` immutable source hashes, raw-byte unblinding commitment match (`X = Arm A [bf16]`, `Y = Arm B [nvfp4_spike_split, residual_w_stage2=True]`), all `7,808` microbatch receipts (`46,848` verified native-FP32 NVFP4 GEMMs, `0` fallbacks, strictly consecutive `local_sr_counter = 1..3904` across `8M` resume), and raw 5-block `ABBA/BAAB` timing recomputation.
- **R3 Pre-Release Audit ([`audit/r3_release_decision.md`](audit/r3_release_decision.md)):** Repository cleanliness, zero secrets/PII/private-code leakage, and strict E0/E1/E2 claim compliance verification prior to public publication.

---

## 4. Repository Layout

```text
csrc/                                  Standalone Blackwell sm_120a CUDA C++/PTX extension
  spike_split_nvfp4.cuh                Dual-NVFP4 CE, 2-Stage residual W kernel, dual zero-sum epilogue
  launch.h, launch.cu, bindings.cpp    cuBLASLt VEC16_UE4M3 plan cache & PyTorch C++ bindings
spike_split_lmhead/                    Architecture-agnostic Python package
  ops.py                               LMHeadWeightCache & compute_universal_lm_head_ce
  adapter.py                           Qwen3 paired adapter, InstrumentedExtProxy receipts, BatchPlan
scripts/                               End-to-end public reproduction scripts
  verify_synthetic.py                  30-second zero-download Blackwell self-test
  prepare_public_data.py               Deterministic pinned HuggingFace dataset builder (5 domains + train)
  run_p1_gates.py                      21-gate main-shape P1 operator, residual, zerosum, A/A & U1 parity suite
  run_timing_abba.py                   Same-card 5-block interleaved ABBA/BAAB timing harness
  run_paired_train.py                  Single-arm controlled paired trainer with unforgeable receipts
  run_eval_bf16.py                     Deterministic pure-BF16 (TF32=False, FP64 NLL) 5-domain evaluator
  build_prereg.py, recompute_and_seal.py
prereg/                                Locked v0.4 protocol, zero-null manifest, thresholds, LR schedule
hardware/, ablation/, X/, Y/           Complete raw v0.4 P0/P1, ABBA timing, updates, receipts & eval logs
audit/                                 SHA256SUMS.txt and signed R0 / R1 / R2 / R3 audit reports
studies/v031_1stage_pilot_negative/    Archived negative 1-stage 8M pilot preserved verbatim
```

---

## 5. Reproduction Guide

### Requirements
- NVIDIA Blackwell GPU with `sm_120a` support (verified on `NVIDIA RTX PRO 6000 Blackwell Server Edition`, `96 GB`, CUDA `13.0`, cuBLASLt `130101`)
- Python 3.10+, PyTorch `2.14+cu130` (or Blackwell NVFP4 cuBLASLt-compatible PyTorch), `ninja`, `transformers`, `datasets`, `huggingface_hub`, `numpy`

### Step 1: 30-Second Standalone Blackwell Self-Test (No Downloads Required)
```bash
python -u scripts/verify_synthetic.py
```

### Step 2: Download Pinned Public `Qwen/Qwen3-0.6B-Base` & Build Public Datasets
```bash
python -c "from huggingface_hub import snapshot_download; snapshot_download('Qwen/Qwen3-0.6B-Base', revision='da87bfb608c14b7cf20ba1ce41287e8de496c0cd', local_dir='./public_qwen3_06b_base')"
python -u scripts/prepare_public_data.py --model-dir ./public_qwen3_06b_base --out-dir ./public_qwen3_data
```
*(Verify resulting SHA-256 digests against [`hardware/dataset_manifest.json`](hardware/dataset_manifest.json).)*

### Step 3: Run 21-Gate Main-Shape P1 Suite & 5-Block ABBA/BAAB Timing
```bash
python -u scripts/run_p1_gates.py --model-dir ./public_qwen3_06b_base --train-bin ./public_qwen3_data/train_fineweb_edu.u32.bin --out-dir ./repro_p1
python -u scripts/run_timing_abba.py --model-dir ./public_qwen3_06b_base --train-bin ./public_qwen3_data/train_fineweb_edu.u32.bin --out-jsonl ./repro_timing.jsonl --card-pseudonym g4_card_1 --n-blocks 5
```

### Step 4: Verify Sealed `v0.4` Artifacts Locally (No GPU Required)
```bash
sha256sum -c audit/SHA256SUMS.txt
```

---

## 6. Explicit Limitations & Non-Claims

1. **Exploratory Quality Qualification:** In this continued-pretraining setting (`HuggingFaceFW/fineweb-edu` only, fresh AdamW moments from public `Qwen/Qwen3-0.6B-Base`), both Arm A (`bf16`) and Arm B (`nvfp4_res2`) shifted above `C0` on out-of-distribution `math`/`zh`/`code`/`en_wiki` domains (`+0.087` / `+0.084` macro at `64M`), triggering the pre-registered `Arm A vs C0` sanity guard. Paired closeness (`B - A = -0.003340 nats/tok`) therefore carries a formal exploratory qualification; multilingual/balanced-mixture continued pretraining or from-scratch pretraining remains future work.
2. **Horizon & Sample Size:** Verified over `64M` valid tokens (`488` updates) with a single seed pair (`20261214`) on a single physical Blackwell GPU (`g4_card_1`). Long-horizon stability (multi-billion tokens) and multi-seed variance are not established here.
3. **Hardware & Shape Scope:** Tested exclusively on Blackwell `sm_120a` (`V=151936, D=1024, chunk=4096`, `128`-aligned shapes). Shapes failing alignment fall back to chunked BF16 unless strict dispatch checks abort.
4. **No Lossless Claim:** NVFP4 backward introduces measurable finite-precision differences (`~1.4%` per-token `dH` rel L2, `~2.9–3.5%` `dW` rel L2 vs FP32 oracle) and is not lossless.

## License

Apache License 2.0 — see [`LICENSE`](LICENSE).
