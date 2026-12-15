# Spike-Split NVFP4 & UE8M0-MXFP8 LM-Head (`sm_120a`)

Standalone Blackwell (`sm_120a`) CUDA C++ / inline-PTX **Row-Absorbed Spike-Split Cross-Entropy LM-Head** operators for large-vocabulary language models (`2-Stage Residual NVFP4` and `1-Stage UE8M0-MXFP8`), with pre-registered, independently audited training and inference studies on public **`Qwen/Qwen3-0.6B-Base@da87bfb608c1`** (`D=1024, V=151936, L=28`, tied input/output embeddings).

> **Evidence Level & Scope (`E2`, Exploratory Quality Qualification):**
> - **Training (`v0.4` & `v0.5` Track 2):** All timing, operator accuracy, and `0 -> 64M` (`488` updates) continued-pretraining numbers are audited on `1` physical Blackwell GPU (`NVIDIA RTX PRO 6000 Blackwell Server Edition`, `sm_120a`), `1` seed pair (`20261214`), English-only `HuggingFaceFW/fineweb-edu`. Because the pre-registered `Arm A vs C0` out-of-distribution drift guard triggered during English-only continued pretraining, paired training closeness carries a formal **exploratory qualification**.
> - **Inference (`v0.5` Track 1):** The controlled `1 + 6` PTQ vs QAT-KL study evaluates **untied LM-Head quantization fidelity in isolation** on frozen stock `Qwen/Qwen3-0.6B-Base` hidden states across all 5 locked public held-out domains (`2,105,344` valid tokens, real discrete quantized-dequantized weights, `TF32=False`, FP64 accumulation). It makes **no claim** of whole-network 4-bit/8-bit quantization, lossless quantization, multi-seed generalization, or transfer to untested architectures/GPUs.

---

## 1. Training Results (`v0.4` + `v0.5` Track 2): 3-Way Comparison (`BF16` vs `2-Stage NVFP4` vs `1-Stage UE8M0-MXFP8`)

### 1.1 Same-Card 5-Block Interleaved Timing & Memory (`Qwen/Qwen3-0.6B-Base`, `N=16384, D=1024, V=151936, chunk=4096`)

Measured on the same physical Blackwell GPU (`g4_card_1`) across 5 complete interleaved Latin-balanced palindrome blocks (`30` measured trials per suite, `native_fp32` epilogue for both `dH` and `dW`, `0` fallbacks; raw logs: [`ablation/timing.jsonl`](ablation/timing.jsonl) for `v0.4` 2-way `ABBA/BAAB`, [`studies/v05_infer_1plus6_and_mxfp8_ue8m0/timing_3way_abba.jsonl`](studies/v05_infer_1plus6_and_mxfp8_ue8m0/timing_3way_abba.jsonl) for `v0.5` 3-way):

| Benchmark Suite (`v0.5` Same-Card 3-Way) | `A: BF16` Chunked | `C: UE8M0-MXFP8` (1-Stage) | `B: 2-Stage NVFP4` (`Res2`) | Peak Alloc VRAM (`A / C / B`) |
|---|---:|---:|---:|---|
| **`head_only_frozen`** (LM-Head Fwd+Bwd) | `115,952 tok/s` (`1.000x`) | **`295,405 tok/s` (`2.547x`, `5/5`)** | **`456,072 tok/s` (`3.931x`, `5/5`)** | `16.63 / 10.51 / 9.90 GB` (`-6.12 / -6.73 GB`) |
| **`e2e_fixed_segment`** (Full Qwen3 Step, `GA=8`) | `24,282 tok/s` (`1.000x`) | **`27,822 tok/s` (`1.146x`, `5/5`)** | **`28,779 tok/s` (`1.185x`, `5/5`)** | `63.25 / 57.13 / 56.52 GB` (`-6.12 / -6.73 GB`) |

*(In `v0.4`'s sealed 2-way `ABBA/BAAB` suite, `2-Stage NVFP4` measured `p50 = 3.9206x` head-only `[3.9166x, 3.9720x]` and `p50 = 1.1847x` E2E `[1.1806x, 1.1850x]`, matching the `v0.5` 3-way rerun within `0.3%`.)*

### 1.2 Controlled `0M -> 64M` Held-Out Pure-BF16 Evaluation & Cross-Format Coherent-Bias Law

All three arms start from identical public `Qwen/Qwen3-0.6B-Base@da87bfb608c1` FP32 master weights + BF16 autocast SDPA trunk + `AdamW(fused=True)` + locked 488-update LR schedule (`sha256: 0a40af24f6f4...`) + byte-identical microbatch stream (`DeterministicBatchPlan(20261214)`, `sha256: ca66e791ecec...`), differing **only** in the LM-Head backward VJP. All checkpoints are evaluated in pure BF16 (`TF32=False`, FP64 NLL sum, dropout OFF, SR OFF; raw logs: [`X/eval.jsonl`](X/eval.jsonl), [`Y/eval.jsonl`](Y/eval.jsonl), [`studies/v05_infer_1plus6_and_mxfp8_ue8m0/mxfp8_train/eval.jsonl`](studies/v05_infer_1plus6_and_mxfp8_ue8m0/mxfp8_train/eval.jsonl)):

| Milestone | Updates | Valid Tokens | `A: BF16` Macro | `B: 2-Stage NVFP4` (`B - A`) | `C: 1-Stage UE8M0-MXFP8` (`C - A`) |
|---|---:|---:|---:|---:|---:|
| `0M` (`C0`) | `0` | `0` | `1.960762` | `1.960762` (`+0.000000`) | `1.960762` (`+0.000000`) |
| `8M` | `61` | `7,995,392` | `2.003642` | `2.004377` (**`+0.000735`**) | `2.013439` (`+0.009797`) |
| `16M` | `122` | `15,990,784` | `2.027494` | `2.028080` (**`+0.000585`**) | `2.038956` (`+0.011462`) |
| `32M` | `244` | `31,981,568` | `2.040638` | `2.038513` (**`-0.002124`**) | `2.062902` (`+0.022265`) |
| **`64M`** | **`488`** | **`63,963,136`** | **`2.048138`** | **`2.044798` (`-0.003340`)** | **`2.077709` (`+0.029572`)** |

**`64M` Per-Domain Breakdown (`nats/tok`, Pure-BF16 Eval):**

| Domain (`valid_tokens`) | `A: BF16` | `B: 2-Stage NVFP4` (`B - A`) | `C: 1-Stage UE8M0-MXFP8` (`C - A`) |
|---|---:|---:|---:|
| `en_wiki` (`419,840`) | `2.630951` | `2.621665` (`-0.009286`) | `2.654903` (`+0.023952`) |
| `en_web` (`419,840`) | `2.570047` | `2.569257` (`-0.000790`) | `2.579242` (`+0.009194`) |
| `code` (`419,840`) | `0.960346` | `0.954020` (`-0.006326`) | `0.998874` (`+0.038528`) |
| `math` (`419,840`) | `1.082140` | `1.080559` (`-0.001581`) | `1.106165` (`+0.024025`) |
| `zh` (`425,984`) | `2.997205` | `2.998487` (`+0.001282`) | `3.049364` (`+0.052159`) |

**Key Mechanistic Finding — Cross-Format Coherent Weight-Quantization Bias Law:**
Comparing all three low-precision training variants (`v0.3.1` archived negative 1-stage NVFP4, `v0.5` 1-stage UE8M0-MXFP8, and `v0.4` 2-stage residual NVFP4) confirms a counterintuitive law: **per-token gradient error does NOT govern multi-hundred-step LM-Head training fidelity — static weight quantization error $\Delta W$ does**:

| Training Operator | Static `W` Quant `rel_l2` | Per-Token `dH rel_l2` | Cross-Token Coherent `dH` Bias | Update-1 `grad_norm` Ratio | `8M` Macro `Δ vs BF16` | `64M` Macro `Δ vs BF16` | `head_only` Speedup |
|---|---:|---:|---:|---:|---:|---:|---:|
| Archived 1-Stage `NVFP4` ([`v0.3.1`](studies/v031_1stage_pilot_negative/)) | `9.54%` | `0.026` | `0.199–0.369` | `1.2091` (`+20.9%`) | `+0.073110` (FAIL) | Halted | `~4.4x` |
| 1-Stage `UE8M0-MXFP8` (`v0.5`) | `2.66%` | **`0.0063–0.0068`** (`cos 0.99998`) | `0.0874–0.1049` | `1.0124` (`+1.24%`) | `+0.009797` | `+0.029572` (drifts `> +0.014` bar) | `2.547x` |
| **2-Stage Residual `NVFP4` (`v0.4`)** | **`0.87%`** | `0.014` (`cos 0.9999`) | **`0.0379–0.0529`** (`< BF16`) | **`1.0015`** (`+0.15%`) | **`+0.000735`** | **`-0.003340`** (PASSES bar) | **`3.931x`** |
| Chunked `BF16` Reference | `0.23%` | `0.0044` | `0.0600–0.0861` | `1.0000` | `0.000000` | `0.000000` | `1.000x` |

Even though 1-stage `UE8M0-MXFP8` has `>2x` lower per-token `dH` error (`0.65%` vs `1.4%`), `5x` lower `dW` error (`0.58%` vs `3.1%`), and `7.75e-8` / `7.18e-8` decoded FP64 dual zero-sum residuals, its `2.66%` deterministic weight error projects a fixed coherent vector $\bar{p}_{\text{tail}}^\top \Delta W$ onto every token via the non-negative softmax tail $R \ge 0$, accumulating `+0.029572 nats/tok` over `488` updates (zero NaNs, `31,232` native-FP32 `VEC32_UE8M0` GEMMs, `27,638 tok/s` mean). By cutting static `W` error to `0.87%` via a `~0.15 ms` step-cached residual stage, **2-Stage Residual `NVFP4` is Pareto-dominant for training in both speed (`3.93x` vs `2.55x` head-only, `1.185x` vs `1.146x` E2E, `-6.73 GB` vs `-6.12 GB` VRAM) and `64M` quality (`-0.003340` vs `+0.029572`)**.

*(Qualification Reminder: Per `v0.4` §5, English-only FineWeb-Edu continued pretraining caused both Arm A and Arm B to drift `+0.087` / `+0.084` above `C0` on out-of-distribution domains while `en_web` remained at `C0` parity `2.5700 / 2.5693` vs `2.5693`, triggering the `Arm A vs C0` sanity guard and qualifying paired training closeness as exploratory.)*

---

## 2. Controlled `1 + 6` Inference PTQ vs QAT-KL Study (`v0.5` Track 1)

Post-hoc replacement (`PTQ`) of a BF16-trained LM-Head introduces quantization shock because weights were never adapted to low-precision grids. Track 1 evaluates **`1` stock BF16 reference + `3` PTQ arms + `3` QAT-KL distilled arms** under locked controls on `Qwen/Qwen3-0.6B-Base@da87bfb608c1` (raw report: [`studies/v05_infer_1plus6_and_mxfp8_ue8m0/infer_1plus6_report.json`](studies/v05_infer_1plus6_and_mxfp8_ue8m0/infer_1plus6_report.json)):

- **Locked Controls:** Frozen stock BF16 trunk & `embed_tokens` (untied quantized `lm_head` only), identical orthonormal `H_1024` transform (`max_abs_err = 1.63e-6`), identical Hot-8K frequency mask (`88.79%` token coverage, selected solely on disjoint distill data), strictly disjoint 5-domain public distillation corpus (`1,054,720` tokens, `0` overlap with held-out val shards), identical STE + pure teacher KL objective (`800` steps, `batch=4096`, calibrated `AdamW(lr=3e-5 -> 1e-6, warmup=40, eps=1e-6)`, seed `20261215`), and **real discrete quantized-dequantized weights** evaluated on all 5 locked held-out domains (`2,105,344` tokens, `TF32=False`, FP64 NLL/KL).

### 2.1 `1 + 6` Held-Out 5-Domain Metrics & Fixed-Prefix Margin-Stratified `Top-1` Flip Rate

| Arm (`H_1024` unless noted) | Head Size | 5-Dom `nats/tok` | `Δ vs BF16` | `KL vs BF16` | `Top-1` Match | Flip `[0, 0.25)` | Flip `[0.25, 0.5)` | Flip `[0.5, 1.0)` | Flip `[1.0, 2.0)` | Flip `[2.0, 4.0)` | Flip `[4.0, ∞)` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`0_bf16_stock`** (Teacher) | `311.16 MB` | `1.960762` | `+0.000000` | `0.000000` | `100.00%` | `0.000%` | `0.000%` | `0.000%` | `0.000%` | `0.000%` | `0.000%` |
| `diag_ptq_unrot_ue8m0_mxfp8` *(no `H_1024`)* | `160.44 MB` | `1.964523` | `+0.003761` | `0.004914` | `95.64%` | `37.418%` | `7.551%` | `0.237%` | `0.000%` | `0.000%` | `0.000%` |
| `ptq_ue8m0_mxfp8` (PTQ) | `160.44 MB` | `1.963749` | `+0.002987` | `0.003230` | `96.43%` | `33.149%` | `4.135%` | `0.053%` | **`0.000%`** | **`0.000%`** | **`0.000%`** |
| **`qat_kl_ue8m0_mxfp8` (QAT-KL)** | **`160.44 MB`** | **`1.961475`** | **`+0.000713`** | **`0.001232`** | **`97.49%`** | **`26.106%`** | **`0.447%`** | **`0.0003%`** | **`0.000%`** | **`0.000%`** | **`0.000%`** |
| `ptq_nvfp4_hot8k` (PTQ) | `92.06 MB` | `1.972384` | `+0.011622` | `0.011810` | `94.90%` | `37.713%` | `10.735%` | `2.483%` | `0.176%` | `0.0005%` | `0.000%` |
| **`qat_kl_nvfp4_hot8k` (QAT-KL)** | **`92.06 MB`** | **`1.962659`** | **`+0.001897`** | **`0.002948`** | **`96.97%`** | **`28.688%`** | **`2.787%`** | **`0.159%`** | **`0.002%`** | **`0.000%`** | **`0.000%`** |
| `diag_ptq_unrot_nvfp4_pure` *(no `H_1024`)* | `87.52 MB` | `2.005925` | `+0.045163` | `0.046814` | `87.60%` | `52.515%` | `37.715%` | `18.876%` | `2.851%` | `0.015%` | `0.000%` |
| `ptq_nvfp4_pure` (PTQ) | `87.52 MB` | `1.997524` | `+0.036762` | `0.035413` | `89.27%` | `50.948%` | `34.028%` | `13.582%` | `1.236%` | `0.003%` | `0.000%` |
| **`qat_kl_nvfp4_pure` (QAT-KL)** | **`87.52 MB`** | **`1.968306`** | **`+0.007544`** | **`0.008852`** | **`94.31%`** | **`42.356%`** | **`13.706%`** | **`1.592%`** | **`0.020%`** | **`0.000%`** | **`0.000%`** |

*(Token counts per BF16 `top1 - top2` logit margin bucket across all 5 domains: `[0, 0.25): 199,084`, `[0.25, 0.5): 219,677`, `[0.5, 1.0): 331,787`, `[1.0, 2.0): 397,041`, `[2.0, 4.0): 381,969`, `[4.0, ∞): 575,786`.)*

**Key Inference Takeaways:**
1. **QAT-KL Improves All Three Formats Monotonically (`4.0x–6.1x` `Δnats` Reduction):**
   - `qat_kl_ue8m0_mxfp8` (`160.44 MB`, `1.94x` smaller): cuts `Δnats` **`4.2x`** (`+0.002987 -> +0.000713`), cuts `KL` **`2.6x`** (`0.003230 -> 0.001232`), reaches `97.49%` top-1 agreement, and produces only **`1` flip out of `1,686,583` tokens with BF16 margin `>= 0.5`** (`0 / 1,354,796` at `margin >= 1.0`).
   - `qat_kl_nvfp4_hot8k` (`92.06 MB`, `3.38x` smaller, `+4.54 MB` over pure FP4): cuts `Δnats` **`6.1x`** (`+0.011622 -> +0.001897`), cuts `KL` **`4.0x`** (`0.011810 -> 0.002948`), reaches `96.97%` top-1 agreement (`0 / 957,755` flips at `margin >= 2.0`, `9 / 397,041 = 0.002%` at `[1.0, 2.0)`), **outperforming zero-training `ptq_ue8m0_mxfp8` on every metric at `1.74x` smaller memory**.
   - `qat_kl_nvfp4_pure` (`87.52 MB`, `3.56x` smaller): cuts `Δnats` **`4.9x`** (`+0.036762 -> +0.007544`), cuts `KL` **`4.0x`**, raises top-1 agreement `+5.04 pp` (`89.27% -> 94.31%`), and cuts `[1.0, 2.0)` flips **`62x`** (`1.236% -> 0.020%`, `0 / 957,755` flips at `margin >= 2.0`).
2. **Where Remaining Flips Live:** Across calibrated QAT-KL arms, **`98.1%`** (`qat_kl_ue8m0_mxfp8`), **`89.6%`** (`qat_kl_nvfp4_hot8k`), and **`70.4%`** (`qat_kl_nvfp4_pure`) of all top-1 flips occur strictly inside the near-tie `[0, 0.25)` logit-margin bucket (`>95.5%` within `[0, 0.5)` across all three arms), while high-confidence decisions (`margin >= 2.0`, `957,755` tokens) exhibit **`0.000%` flips (`0 / 957,755`)** across all three formats.
3. **Optimizer Hyperparameter Sensitivity (Archived Transparently):** An initial uncalibrated QAT-KL run with `AdamW(peak_lr=5e-4, eps=1e-8)` (preserved in [`studies/v05_infer_1plus6_and_mxfp8_ue8m0/infer_1plus6_report_lr5e4_overlr_diag.json`](studies/v05_infer_1plus6_and_mxfp8_ue8m0/infer_1plus6_report_lr5e4_overlr_diag.json)) degraded `ue8m0_mxfp8` (`KL: 0.00323 -> 0.01070`) and `nvfp4_hot8k` (`KL: 0.01181 -> 0.01314`) because small `eps=1e-8` amplified `~1e-7` gradients on rare vocab rows into full `±5e-4` steps. Damping quiet rows via `lr=3e-5, eps=1e-6` completely eliminated this overshoot.

---

## 3. Explicit PTX / Kernel Performance Bottlenecks & Remaining Optimization Headroom

To separate **quantization-format limits** from **current kernel engineering bottlenecks**, all measured throughput figures must be read with the following hardware/PTX constraints:

### 3.1 Forward Inference Decode Microbenchmark (`M=1..4096`, `D=1024, V=151936`, Blackwell RTX PRO 6000)

Measured directly on `g4_card_1` ([`studies/v05_infer_1plus6_and_mxfp8_ue8m0/timing_3way_abba.jsonl`](studies/v05_infer_1plus6_and_mxfp8_ue8m0/timing_3way_abba.jsonl)):

| Batch `M` | `BF16 F.linear` | `cuBLASLt VEC32_UE8M0` *(padded `M_pad`)* | Speedup (`LT / BF16`) | `1.792 TB/s` GDDR7 Weight-Read Floor (`BF16 / MXFP8 / NVFP4`) |
|---:|---:|---:|---:|---|
| `1` | `0.2086 ms` | `0.1416 ms` (`M_pad=128`) | `1.474x` | `0.1736 / 0.0895 / 0.0488 ms` |
| `4` | `0.2118 ms` | `0.1415 ms` (`M_pad=128`) | `1.497x` | `0.1736 / 0.0895 / 0.0488 ms` |
| `8` | `0.2134 ms` | `0.1417 ms` (`M_pad=128`) | `1.506x` | `0.1736 / 0.0895 / 0.0488 ms` |
| `16` | `0.2171 ms` | `0.1415 ms` (`M_pad=128`) | `1.534x` | `0.1736 / 0.0895 / 0.0488 ms` |
| `128` | `0.2488 ms` | `0.1416 ms` (`M_pad=128`) | **`1.756x`** | `0.1736 / 0.0895 / 0.0488 ms` |
| `4096` | `3.3302 ms` | `2.8709 ms` (`M_pad=4096`) | `1.160x` | Compute-bound regime |

- **Memory-Bandwidth vs Tile-Padding Overhead (`M=1..16`):** At tiny decode batch sizes, cuBLASLt `VEC32_UE8M0` pads `M` to `128` (paying a fixed `0.1416 ms` floor vs `0.0895 ms` MXFP8 GDDR7 bandwidth floor, `63%` BW efficiency) and still outperforms BF16 (`0.209–0.217 ms`, `1.47–1.53x`). Custom decode PTX kernels that unpack 4-bit/8-bit weights into `mma.sync.aligned.m16n8k16.f16` (rather than native Blackwell `tcgen05` hardware block-scaled MMA) remain **unpack-ALU limited at `M >= 4`** and incur fixed `H_1024` FWHT launch latency (`~0.01–0.02 ms`). Consequently, measured decode latencies reflect current kernel ceilings, **not** Blackwell's native `tcgen05` hardware limit.
- **Training Backward Bottlenecks (`M=4096`):**
  1. Forward logits (`F.linear(hc_bf16, W_bf16)`) remain full BF16 and the `64x64` dual-quantizer reads BF16 logits from HBM twice (Pass 1 stats + Pass 2 dual quantization); fusing forward logits or chunk-level tiling offers further headroom.
  2. `2-Stage NVFP4` launches 3 NVFP4 GEMMs (`dH_w0`, `dH_w1`, `dW`) plus an unfused `fp32 -> bf16` cast before the spike epilogue, yet still beats 2-GEMM `UE8M0-MXFP8` (`3.93x` vs `2.55x` head-only) because Blackwell `sm_120a` FP4 Tensor Cores deliver `2x` the compute throughput and `0.5x` the operand bandwidth of FP8.
  3. Whole-model E2E training speedup (`1.185x` NVFP4 / `1.146x` MXFP8) is **Amdahl-bounded** by the 28-layer BF16 SDPA trunk (~74% of step time); architectures with larger `V / D` ratios or shallower trunks gain proportionally more E2E speedup.

---

## 4. Algorithm Details & Independent Audit Trail

### 4.1 Spike-Split Row-Absorbed Operators
- **2-Stage Residual NVFP4 (`csrc/spike_split_nvfp4.cuh`):** Exact FP32 `(y, top1)` spike bypass + confidence-decoupled `Z_i`-cancelling tail ($p_{ij}/s_i = 2048 e^{z_{ij}-m_i}$) in 1-pass `64x64` SMEM dual-layout (`cvt.rn.satfinite.e2m1x2.f32`, unbiased 32-bit SR, `128x4` swizzled `UE4M3`) + exact `uint64_t x1024` independent dual zero-sum (`rs_R`, `rs_C`, decoded FP64 residual `5.29e-8` / `5.14e-8`) + GPU residual weight decomposition `W ≈ W_0 + W_1` (`p415_nvfp4_t_residual_bf16_kernel`, `10.98x` weight error cut).
- **1-Stage `UE8M0-MXFP8` (`csrc/spike_split_mxfp8_ue8m0.cuh`):** Exact FP32 `(y, top1)` spike bypass + `c_max = 384.0f` 1-pass `64x64` SMEM FP32-staged dual-layout (`cvt.rn.satfinite.e4m3x2.f32`, round-up power-of-two `1x32 UE8M0` scales satisfying $224 d < \text{amax} \le 448 d$ with zero overflow/NaN) + exact FP64 (`double`) independent dual zero-sum (`7.75e-8` / `7.18e-8` decoded FP64 residual) + native cuBLASLt `CUBLASLT_MATMUL_MATRIX_SCALE_VEC32_UE8M0` FP32 `dH`/`dW` output (0 spills across all 6 kernels, `1.45e-8` synthetic GEMM parity vs FP64).

### 4.2 Independent Audit Trail (`gemini-4-neon`, `reasoning_effort=medium`)
- **`v0.4` R0 / R1 / R2 / R3 Audits (All `PASS`, `25/25` hashes intact in [`audit/SHA256SUMS.txt`](audit/SHA256SUMS.txt)):**
  - [`audit/r0_signoff.md`](audit/r0_signoff.md) (`R0_VERDICT: PASS`), [`audit/r1_blind_decision.md`](audit/r1_blind_decision.md) (`R1_BLIND_INTEGRITY_VERDICT: PASS`, `R1_PAIRED_CLOSENESS_64M_BOTH_ASSIGNMENTS: PASS`, `R1_BASELINE_VS_C0_SANITY_GUARD: TRIGGERED_EXPLORATORY_QUALIFICATION`), [`audit/r2_engineering_unblind_decision.md`](audit/r2_engineering_unblind_decision.md) (`R2_*_VERDICT: PASS`, `46,848` verified native-FP32 NVFP4 GEMMs), [`audit/r3_release_decision.md`](audit/r3_release_decision.md) (`R3_VERDICT: PASS`).
- **`v0.5` Independent Audit ([`studies/v05_infer_1plus6_and_mxfp8_ue8m0/audit/v05_audit_decision.md`](studies/v05_infer_1plus6_and_mxfp8_ue8m0/audit/v05_audit_decision.md)):**
  - Verifies `25/25` `v0.4` sealed hashes untouched, `v0.5` [`SHA256SUMS.txt`](studies/v05_infer_1plus6_and_mxfp8_ue8m0/audit/SHA256SUMS.txt), Track 1 `1+6` disjoint corpus & real-discrete-weight evaluation, Track 2 `UE8M0-MXFP8` P1 / 3-way timing / 64M logs, exact README numerical fidelity, and zero secrets/host-path/private-code leakage.

---

## 5. Repository Layout & Reproduction Guide

```text
csrc/                                  Standalone Blackwell sm_120a CUDA C++/PTX extensions
  spike_split_nvfp4.cuh                v0.4 2-Stage Residual NVFP4 kernels (sealed)
  launch.h, launch.cu, bindings.cpp    v0.4 cuBLASLt VEC16_UE4M3 plan cache & bindings (sealed)
  spike_split_mxfp8_ue8m0.cuh          v0.5 additive 1-Stage UE8M0-MXFP8 kernels
  mxfp8_launch.{h,cu}, mxfp8_bindings.cpp  v0.5 cuBLASLt VEC32_UE8M0 plan cache & bindings
spike_split_lmhead/
  ops.py, adapter.py                   v0.4 NVFP4 autograd ops, Qwen3 adapter & receipts (sealed)
  mxfp8_ops.py                         v0.5 additive UE8M0-MXFP8 autograd ops & cache
scripts/
  verify_synthetic.py, prepare_public_data.py, run_p1_gates.py, run_timing_abba.py,
  run_paired_train.py, run_eval_bf16.py, build_prereg.py, recompute_and_seal.py
  run_infer_1plus6_qat_distill.py      v0.5 Track 1 controlled 1+6 PTQ vs QAT-KL study
  run_mxfp8_ue8m0_study.py             v0.5 Track 2 UE8M0-MXFP8 P1, 3-way timing & 64M trainer
prereg/, hardware/, ablation/, X/, Y/, audit/   Sealed v0.4 protocol, logs & R0–R3 audits
studies/v031_1stage_pilot_negative/             Archived negative 1-stage NVFP4 8M pilot
studies/v05_infer_1plus6_and_mxfp8_ue8m0/       v0.5 spec, Track 1 (1+6), Track 2 (UE8M0) & audit
```

### Quick Verification (Blackwell `sm_120a`, CUDA `13.0+`, `ninja`)
```bash
# 1. Verify sealed v0.4 & v0.5 cryptographic hashes locally (no GPU required)
sha256sum -c audit/SHA256SUMS.txt
sha256sum -c studies/v05_infer_1plus6_and_mxfp8_ue8m0/audit/SHA256SUMS.txt

# 2. 30-second zero-download Blackwell NVFP4 self-test
python -u scripts/verify_synthetic.py

# 3. Reproduce v0.5 Track 1 (1+6 PTQ vs QAT-KL) and Track 2 (UE8M0-MXFP8 P1 + 3-way timing + 64M)
python -u scripts/run_infer_1plus6_qat_distill.py --model-dir ./public_qwen3_06b_base --data-dir ./public_qwen3_data --cache-dir ./distill_cache --out-json ./infer_1plus6_report.json --peak-lr 3e-5 --min-lr 1e-6 --adam-eps 1e-6
python -u scripts/run_mxfp8_ue8m0_study.py --stage all --model-dir ./public_qwen3_06b_base --data-dir ./public_qwen3_data --out-dir ./repro_mxfp8
```

## License

Apache License 2.0 — see [`LICENSE`](LICENSE).
