# Pre-Registered Protocol v0.5: Controlled `1 + 6` Inference PTQ vs QAT-KL LM-Head Study & Blackwell Native `UE8M0-MXFP8` Training Kernel

**Protocol ID:** `NS-Tau-P415-G4-v0.5-Infer1Plus6-And-UE8M0Train`  
**Additive Companion To:** `NS-Tau-P415-G4-v0.4-Public-Qwen3-Res2` (all 25 files in `audit/SHA256SUMS.txt` and all 13 locked `v0.4` source files remain byte-for-byte untouched).  
**Base Model (Both Tracks):** Public `Qwen/Qwen3-0.6B-Base` pinned to HuggingFace commit `da87bfb608c14b7cf20ba1ce41287e8de496c0cd` (`D=1024, V=151936, L=28`, `596,049,920` params).  
**Held-Out Evaluation Domains (Both Tracks):** Exact same 5 locked public validation `.u32.bin` files (`en_wiki`, `en_web`, `code`, `math`, `zh`, total `2,105,344` valid tokens) documented in `hardware/dataset_manifest.json`.  
**Date:** 2026-12-15

---

## Track 1 (Executed First): Controlled `1 + 6` Inference LM-Head Quantization & QAT-KL Distillation Study

### 1.1 Objective & Reviewer-Proof Experimental Design

Replacing a BF16-trained LM-Head post-hoc (`PTQ`) naturally introduces token-level logit perturbations and sequence divergence because the weights were never trained to accommodate low-precision discretization. Track 1 cleanly separates **format-inherent capacity** from **post-training quantization shock** under strictly controlled variables on `Qwen/Qwen3-0.6B-Base`:

| Arm ID | Category | Quantization Specification | Training / Adaptation |
|---|---|---|---|
| `0_bf16_stock` | Stock Reference (1) | Untouched stock BF16 `lm_head.weight` (`311.16 MB`) | None (Teacher & Ground Truth) |
| `ptq_ue8m0_mxfp8` | PTQ (3) | `E4M3` + `1×32 UE8M0` power-of-two block scale (`160.44 MB`) | None (direct quantization in `H_1024` space) |
| `ptq_nvfp4_hot8k` | PTQ (3) | Top-8K hot vocab in `1×32 UE8M0-MXFP8` + `143,744` cold rows in `1×16 NVFP4` (`92.75 MB`) | None (direct quantization in `H_1024` space) |
| `ptq_nvfp4_pure` | PTQ (3) | All `151,936` rows in `1×16 NVFP4 (E2M1 × UE4M3 × g_scale)` (`87.52 MB`) | None (direct quantization in `H_1024` space) |
| `qat_kl_ue8m0_mxfp8` | QAT-KL (3) | Bit-exact identical `1×32 UE8M0-MXFP8` format (`160.44 MB`) | Fixed-budget STE QAT + pure teacher KL distillation |
| `qat_kl_nvfp4_hot8k` | QAT-KL (3) | Bit-exact identical `Hot-8K UE8M0 + Cold NVFP4` format (`92.75 MB`) | Fixed-budget STE QAT + pure teacher KL distillation |
| `qat_kl_nvfp4_pure` | QAT-KL (3) | Bit-exact identical `1×16 NVFP4` format (`87.52 MB`) | Fixed-budget STE QAT + pure teacher KL distillation |

### 1.2 Strictly Locked Control Variables (`1 + 6` Parity)

1. **Frozen Trunk & Untied Inference Head:** `embed_tokens` and all 28 Transformer layers remain strictly frozen in stock BF16 (`eval()` mode, dropout OFF). A cloned `lm_head_q` weight (`untied_lm_head_for_inference_distillation = True`) is quantized/distilled independently so EVERY arm (`0` through `6`) consumes **bit-identical** hidden states `h` (matching real inference deployment where only `lm_head` is swapped while `embed_tokens` stays stock).
2. **Identical Reversible Orthogonal Preprocessing (`H_1024`):** All 6 quantized arms (`3 PTQ + 3 QAT-KL`) apply the exact same orthonormal 1024-point Walsh-Hadamard transform ($H_{1024}^\top H_{1024} = I$) to both `h` and `W` prior to block quantization (matching standard Hadamard-rotated low-precision decode kernels). An auxiliary unrotated RTN PTQ diagnostic is logged separately to quantify the orthogonal transform's standalone effect without polluting the `1 + 6` comparison.
3. **Identical Hot-8K Vocabulary Mask:** `hot_idx` (`8,192` token IDs) is selected once by empirical token frequency on the strictly disjoint 5-domain distillation corpus and locked identically for both `ptq_nvfp4_hot8k` and `qat_kl_nvfp4_hot8k`.
4. **Strictly Disjoint 5-Domain Distillation Corpus (`0` Overlap With Held-Out Val):**
   - Balanced across all 5 domains (`en_web` from FineWeb-Edu early train slice, `en_wiki` from `wikitext-103-raw-v1` `train` split, `code` from `flytech/python-codes-25k` tail strictly after val rows + safety gap, `math` from `openai/gsm8k` `train` split, `zh` from `wikimedia/wikipedia 20231101.zh` disjoint slice strictly after val docs + safety gap).
   - Total pre-extracted frozen hidden states: `1,048,576` tokens (`209,715` per domain; exact SHA-256 recorded and checked for `0` overlap with `hardware/dataset_manifest.json` val shards).
5. **Identical QAT-KL Optimization Hyperparameters Across All 3 QAT Arms:**
   - Objective: **Pure Teacher KL Divergence** $L = \frac{1}{N}\sum_{t=1}^N D_{\text{KL}}\!\left(P_{\text{bf16}}(h_t) \,\|\, P_{q}(h_t)\right)$ computed in FP32 (`log_softmax` + `softmax`), with Straight-Through Estimator (STE) applied around bit-exact format quantization of `W` in `H_1024` space. (Pure teacher KL ensures the distilled head preserves the stock model's original multilingual/code/math distribution without hard-label domain drift.)
   - Optimizer & Schedule: `AdamW(lr=5e-4, betas=(0.9, 0.95), eps=1e-8, weight_decay=0.0)`, `800` updates (`batch = 4,096` tokens/update -> `3,276,800` token exposures = `3.125` epochs over the balanced `1.05M` stream), linear warmup `40` updates -> cosine decay to `1e-5`, gradient clip `1.0`, locked seed `20261215`, identical batch permutation across all 3 QAT arms.
6. **Real Bit-Exact Quantized Evaluation (Not Fake-Quant Master Weights):**
   - Prior to held-out evaluation, each arm's final weight is **actually quantized into its target discrete representation** (`E4M3 + UE8M0` and/or `E2M1 + UE4M3 + g_scale`) and reconstructed from those discrete bytes, then evaluated on all 5 locked public held-out shards (`2,105,344` tokens, `TF32=False`, FP64 accumulation) reporting:
     - Per-domain & 5-domain macro `nats_per_token` and `delta_nats_vs_bf16`
     - Exact FP64 `kl_vs_bf16`
     - Exact `top1_agreement` vs `0_bf16_stock`
     - **Fixed-prefix `top-1` flip rate stratified by BF16 `top1 - top2` logit margin** across 6 fixed buckets: `[0, 0.25)`, `[0.25, 0.5)`, `[0.5, 1.0)`, `[1.0, 2.0)`, `[2.0, 4.0)`, `[4.0, inf)`
     - Exact discrete weight + scale memory footprint (`MB`).
7. **Honest Reviewer Disclosure (Untied Head & Direct Replacement Scope):**
   - Directly replacing a quantized `lm_head` on a frozen trunk evaluates **LM-Head fidelity in isolation** (it proves whether the head quantization itself degrades token probability distributions and argmax decisions; it does NOT claim whole-network 4-bit/8-bit quantization).

---

## Track 2 (Executed Second): Blackwell Native `UE8M0-MXFP8` (`1×32`) Spike-Split Training Kernel

### 2.1 Architecture & Additive Zero-Breakage Integration

To keep all `25/25` `v0.4` sealed hashes in `audit/SHA256SUMS.txt` byte-for-byte intact, the new Blackwell `sm_120a` `UE8M0-MXFP8` training operator is implemented additively in:
- `csrc/spike_split_mxfp8_ue8m0.cuh`, `csrc/mxfp8_launch.h`, `csrc/mxfp8_launch.cu`, `csrc/mxfp8_bindings.cpp`
- `spike_split_lmhead/mxfp8_ops.py`

**Operator Specification (`mxfp8_ue8m0_spike_split`):**
- Forward logits: exact BF16 `F.linear(hc_bf16, W_bf16)` (identical to BF16 and NVFP4).
- Spike bypass: exact FP32 `(y, top1)` bypass into `dH` and `dW`.
- Tail quantization (`p415_ce_dual_mxfp8_ue8m0_64x64_kernel`): 1-pass `64×64` SMEM fused dual-layout (`R` for `dH`, `C` for `dW`) `CUDA_R_8F_E4M3` with `1×32` power-of-two `UE8M0` scales (`224*d < amax <= 448*d`, zero overflow, `128×4` swizzle) + independent dual FP64 (`double`) zero-sum accumulators (`rs_R` for `dH`, `rs_C` for `dW`).
- Weight quantization (`p415_quant_t_mxfp8_ue8m0_64x64_kernel`): single-stage `1×32 UE8M0-MXFP8` transposed weight `W^T` (FP8 `E4M3` has `~0.8%` single-stage weight error — directly comparable to 2-stage NVFP4's `0.87%` — requiring **only 1 `dH` GEMM + 1 `dW` GEMM**!).
- GEMM backend: native Blackwell cuBLASLt `CUBLASLT_MATMUL_MATRIX_SCALE_VEC32_UE8M0` (`CUDA_R_8F_E4M3 × CUDA_R_8F_E4M3`, native FP32 `dW` & `dH` epilogue verified via `mxfp8_plan_uses_native_fp32`).

### 2.2 Controlled 3-Way Training Comparison (`Qwen/Qwen3-0.6B-Base`, `0 -> 64M`)

Executed on the exact same pinned `Qwen/Qwen3-0.6B-Base@da87bfb608c1`, exact same `FineWeb-Edu` `DeterministicBatchPlan(seed_pair=20261214)`, exact same `lr_schedule_488.json` (`488` updates = `63,963,136` valid tokens), and exact same 5-domain pure-BF16 evaluator:
1. **P1 Main-Shape Operator & Coherent-Bias Gates:** Same 21-gate suite (`dH`/`dW` `rel_l2 <= 0.05`, `cos >= 0.995`, cross-token coherent `dH` bias `<= 0.08` & `<= Arm A`, FP64 decoded dual-layout zero-sum `<= 1e-4`, Update-1 `GA=8` `grad_norm_rel_diff <= 0.02`, `global_596m_grad_cos >= 0.98`, negative dispatch rejection, A/A save/reload).
2. **Same-Card 5-Block Interleaved Timing (`head_only_frozen` & `e2e_fixed_segment`):** 5 complete interleaved blocks comparing `BF16` vs `UE8M0-MXFP8` vs `2-Stage NVFP4` on the exact same physical G4 card (`g4_card_1`).
3. **Full `0 -> 64M` (`488` updates) Training & Pure-BF16 5-Domain Eval:** Compared directly against `v0.4`'s locked `Arm A (bf16)` and `Arm B (2-Stage NVFP4)` trajectories (and verified via identical C0 & Update-1 `BF16` cross-check on the same card).

---

## Section 3: Explicit PTX / Kernel Performance Bottlenecks & Throughput Variables

All timing reports in `v0.5` MUST explicitly disclose the following implementation-level throughput variables so reviewers distinguish **algorithmic format limits** from **current kernel engineering bottlenecks**:

1. **Inference Micro-Batch Regime (`M=1..2` vs `M=4..16`):**
   - At `M=1..2` (single-request autoregressive decode), LM-Head latency is strictly **GDDR7 memory-bandwidth bound** (`~1.8 TB/s` peak); reducing weight footprint (`311 MB BF16 -> 160 MB MXFP8 -> 93 MB Hot-8K -> 88 MB NVFP4`) directly bounds achievable latency, while scale-load coalescing, CTA occupancy, and `H_1024` FWHT launch overhead (`~0.01–0.02 ms`) add fixed floor overhead.
   - At `M=4..16` (batched / speculative decode), custom decode PTX kernels that perform register dequantization into `mma.sync.aligned.m16n8k16.f16` Tensor Core instructions rather than Blackwell `sm_120a` native hardware block-scaled `tcgen05` / `mma.block_scale` instructions are **unpack-ALU limited** at `M >= 4` and do NOT represent Blackwell's native hardware ceiling.
   - Calling cuBLASLt `VEC32_UE8M0` / `VEC16_UE4M3` at tiny `M=1..16` incurs tile-padding waste (`M` padded to `128`), so cuBLASLt shines at training/prefill (`M >= 128`), NOT decode (`M=1..16`).
2. **Training Backward Kernel Bottlenecks (`2-Stage NVFP4` vs `UE8M0-MXFP8`):**
   - `2-Stage NVFP4` executes **3 NVFP4 GEMMs per chunk** (`dH_w0`, `dH_w1`, `dW`) plus an unfused `fp32 -> bf16` cast before the spike epilogue, whereas `UE8M0-MXFP8` executes **2 MXFP8 GEMMs per chunk** (`dH`, `dW`) at `2×` higher operand bandwidth per GEMM (`8-bit` vs `4-bit`) and `0.5×` Tensor Core peak TOPS (`FP8` vs `FP4`).
   - In both training operators, `logits = F.linear(hc_bf16, W_bf16)` remains BF16 and the `64×64` dual-quantizer reads BF16 logits from HBM twice (Pass 1 stats + Pass 2 dual quant); fusing forward logits or epilogue stages represents remaining unexploited engineering headroom beyond the measured `3.92×` head / `1.185×` E2E speedups.
   - E2E speedup on `Qwen3-0.6B-Base` is strongly Amdahl-bounded by the 28-layer BF16 SDPA trunk (~74% of step time); models with larger `V / D` ratios or shorter trunks see larger E2E gains, while deeper trunks see smaller relative E2E gains.

---

## Dated Protocol Amendment (`v0.5.1`, 2026-12-15): Track 1 QAT-KL Optimizer Calibration (`lr=3e-5, eps=1e-6`) & Track 2 Single-Stage `coh_bias` Logging

1. **Track 1 QAT-KL Sensitivity Finding (`lr=5e-4, eps=1e-8` vs `lr=3e-5, eps=1e-6`):**
   - The initial `lr=5e-4, eps=1e-8` execution is preserved verbatim in `infer_1plus6_report_lr5e4_overlr_diag.json`. Because `Qwen3-0.6B-Base`'s `151,936`-row LM-Head has weight RMS `~0.025` and sparse gradients across rare vocab tokens, `AdamW(lr=5e-4, eps=1e-8)` normalized tiny `~1e-7` tail gradients up to full `±5e-4` steps (`2%` of weight RMS per step), causing `train_kl` on `qat_kl_ue8m0_mxfp8` to jump `28×` (`0.0035 -> 0.0985`) and inflating `weight_rel_l2` (`0.0265 -> 0.1001`).
   - A single calibrated follow-up execution (`infer_1plus6_report.json`) was run under identical frozen hidden states, identical disjoint 5-domain stream, identical Hot-8K mask, identical `H_1024`, identical `800` steps (`batch=4096`), and identical seed `20261215`, changing only `peak_lr: 5e-4 -> 3e-5`, `min_lr: 1e-5 -> 1e-6`, and `adam_eps: 1e-8 -> 1e-6` so gradients below `1e-6` on quiet vocab rows are damped rather than amplified. Both raw reports are preserved in full.
2. **Track 2 Single-Stage `UE8M0-MXFP8` P1 Gate Logging:**
   - Single-stage `UE8M0-MXFP8` has `2.66%` static weight quantization error (`rel_l2`), yielding cross-token coherent `dH` bias `0.0874–0.1049` (`1.21–1.46×` of BF16's `0.0600–0.0861`, vs `0.0379–0.0529` for 2-stage NVFP4 and `0.199–0.369` for 1-stage NVFP4). Rather than halting Track 2 at `0.08` or switching MXFP8 to 2-stage, `mxfp8_coh_bias_le_008=false` is logged explicitly and Track 2 proceeds to the full `0 -> 64M` training run to directly measure the empirical downstream effect of `2.66%` single-stage weight error.
   - Similarly, A/A determinism splits isolated LM-Head determinism (`aa_head_only_dh_rel_l2 = 0.0`, `aa_head_only_dw_rel_l2 = 2.76e-7`) from full-model A/A (`aa_full_model_grad_norm_rel_diff = 2.58e-5`, `cos = 0.999998`, isolating 28-layer SDPA backward atomicAdd variance on tied `embed_tokens`).
