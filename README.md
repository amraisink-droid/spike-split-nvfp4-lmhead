# Spike-Split NVFP4 & UE8M0-MXFP8 LM-Head (`sm_120a`)

Standalone Blackwell (`sm_120a`) CUDA C++ / inline-PTX **Row-Absorbed Spike-Split Cross-Entropy LM-Head** operators for large-vocabulary language models (`2-Stage Residual NVFP4` and `1-Stage UE8M0-MXFP8`), with pre-registered, independently audited training (`v0.4` / `v0.5`) and companion inference (`v0.5` / `v0.6`) studies on public **`Qwen/Qwen3-0.6B-Base@da87bfb608c1`** (`D=1024, V=151936, L=28`, tied input/output embeddings).

> **Architectural Positioning & Strict Scope (`E2`, Exploratory Quality Qualification):**
> 1. **Low-Precision Quantization Is Inherently Lossy:** Every technique in this repository (`Spike-Split`, `Dual Zero-Sum`, `2-Stage Residual W`, `H_1024`, `Hot-8K`, `QAT-KL`) is designed for **numerical stability and error recovery**, never "lossless quantization" or "free quality gains." Any tiny negative NLL difference (e.g., `-0.0033 nats/tok` at `64M` single-seed training) or small positive jitter on a finite benchmark is **finite-sample / stochastic variance around BF16**, NOT evidence that low precision improves model quality.
> 2. **Primary Contribution — Training Backward Operators (`v0.4` & `v0.5` Track 2):** Addresses large-vocabulary hard-label cross-entropy backward mechanics (exact FP32 `(y, top1)` spike bypass, separate dual-layout tail-mass normalization, and two-stage residual weight quantization), cutting `-6.73 GB` peak allocated VRAM and measuring `3.9206x` head-only / `1.1847x` E2E paired medians in `v0.4` (`3.931x` / `1.185x` in `v0.5` 3-way) against this repository's chunked BF16 reference (not an upstream TorchAO/Liger benchmark). Audited on `1` Blackwell GPU (`NVIDIA RTX PRO 6000 Blackwell Server Edition`, `sm_120a`), `1` seed pair (`20261214`), `0 -> 64M` valid tokens (`488` updates) of English-only `HuggingFaceFW/fineweb-edu` (exploratory qualification per triggered `Arm A vs C0` OOD drift guard).
> 3. **Companion Study — Inference Post-Hoc LM-Head Quantization (`v0.5` Track 1 & `v0.6`):** **Training convergence stability does NOT imply post-hoc inference output equivalence.** Replacing a pretrained BF16 LM-Head post-hoc is a **lossy trade-off** evaluated on an untied quantized head over a frozen stock BF16 trunk (`embed_tokens` + 28 layers untouched); the reported `311.16 -> 160.44 / 92.06 / 87.52 MB` figures are **estimated packed head payloads (not measured allocator VRAM or whole-model size)**. Even the highest-fidelity `QAT-KL UE8M0-MXFP8` head retains nonzero KL (`0.00123`) and diverges in exact generated text on `47.5%` (`51.3%` in the `s20261215` repeat) of 1,319 multi-step `GSM8K` trajectories. We release code and audit traces (not downloadable QAT checkpoints) and make no claim of whole-network quantization, lossless deployment, `sm_100a` coverage, or transfer to untested architectures/GPUs.

---

## Quickstart

**Requirements:** PyTorch `>= 2.6`, CUDA `>= 12.8`, and a Blackwell `sm_120a` GPU for the native PTX/cuBLASLt kernels (CPU or non-`128`-multiple shapes automatically fall back to exact chunked BF16). Extensions compile via `torch.utils.cpp_extension` JIT on first CUDA call.

```bash
git clone https://github.com/amraisink-droid/spike-split-nvfp4-lmhead.git
cd spike-split-nvfp4-lmhead
pip install -e ".[dev]"
pytest -v  # CPU smoke tests (exact BF16 parity, ignore_index masking, fallback contracts)
```

```python
import torch
from spike_split_lmhead import LMHeadWeightCache, compute_universal_lm_head_ce
from spike_split_lmhead.mxfp8_ops import MXFP8WeightCache, compute_mxfp8_ue8m0_lm_head_ce

# Native sm_120a kernel path requires CUDA tensors with N, chunk_tok, V, D multiples of 128
N, D, V = 16384, 1024, 151936
h = torch.randn(N, D, device="cuda", dtype=torch.bfloat16, requires_grad=True)
W = torch.randn(V, D, device="cuda", dtype=torch.float32, requires_grad=True)  # FP32 master weight
y = torch.randint(0, V, (N,), device="cuda", dtype=torch.int64)

# 1) Recommended training operator: 2-Stage Residual NVFP4 (3.93x head speedup, -6.73 GB VRAM vs repo BF16 ref)
nvfp4_cache = LMHeadWeightCache(mode="nvfp4_spike_split", residual_w_stage2=True)
nvfp4_cache.refresh(W)  # call once per optimizer.step() (2.30 ms/step at V=151,936, D=1024; 0.29 ms/microbatch at GA=8)
loss = compute_universal_lm_head_ce(
    h, W, y,
    mode="nvfp4_spike_split",
    cache=nvfp4_cache,
    chunk_tok=4096,  # use chunk_tok=2048 for lower transient VRAM (1.63 GB @ 152K / 2.64 GB @ 248K after v0.6.2)
    residual_w_stage2=True,
    ignore_index_mean=True,
)
loss.backward()

# 2) Companion 1-Stage UE8M0-MXFP8 operator (2.55x head speedup, -6.12 GB VRAM)
mxfp8_cache = MXFP8WeightCache()
mxfp8_cache.refresh(W)
loss_fp8 = compute_mxfp8_ue8m0_lm_head_ce(
    h, W, y, cache=mxfp8_cache, chunk_tok=4096, ignore_index_mean=True,
)
```

---

## 1. Primary Contribution — Training Backward Operators (`v0.4` + `v0.5` Track 2)

![Blackwell sm_120a Training Stability and Speedup](assets/fig1_training_stability_and_speed.png)

*Figure 1 (generated directly from sealed `v0.3.1` / `v0.4` / `v0.5` logs): **(A)** Exploratory single-pair held-out 5-domain pure-BF16 macro NLL drift (`Δ vs BF16`) over `64M` continued-pretraining tokens (`Qwen3-0.6B-Base`; BF16 OOD start-check guard triggered, and separate 1-stage `UE8M0-MXFP8` missed the original coherent-`dH` bias gate). **(B)** Same-card 5-block interleaved Blackwell `sm_120a` training throughput vs this repo's chunked BF16 baseline (`v0.5` 3-way: `3.931x` LM-Head, `1.185x` E2E against the `1.265x` BF16-trunk Amdahl ceiling, `-6.73 GB` peak allocated VRAM; `v0.4` 2-way paired medians: `3.9206x` / `1.1847x`).*

### 1.1 Same-Card 5-Block Interleaved Timing & Memory (`Qwen/Qwen3-0.6B-Base`, `N=16384, D=1024, V=151936, chunk=4096`)

Measured on the same physical Blackwell GPU (`g4_card_1`) across 5 complete interleaved Latin-balanced palindrome blocks (`30` measured trials per suite, `native_fp32` epilogue for both `dH` and `dW`, `0` fallbacks; raw logs: [`ablation/timing.jsonl`](ablation/timing.jsonl) for `v0.4` 2-way `ABBA/BAAB`, [`studies/v05_infer_1plus6_and_mxfp8_ue8m0/timing_3way_abba.jsonl`](studies/v05_infer_1plus6_and_mxfp8_ue8m0/timing_3way_abba.jsonl) for `v0.5` 3-way):

| Benchmark Suite (`v0.5` Same-Card 3-Way) | `A: BF16` Chunked | `C: UE8M0-MXFP8` (1-Stage) | `B: 2-Stage NVFP4` (`Res2`) | Peak Alloc VRAM (`A / C / B`) |
|---|---:|---:|---:|---|
| **`head_only_frozen`** (LM-Head Fwd+Bwd) | `115,952 tok/s` (`141.3 ms`) | **`295,405 tok/s` (`2.547x`, `5/5`)** | **`456,072 tok/s` (`3.931x`, `5/5`)** | `16.63 / 10.51 / 9.90 GB` (`-6.12 / -6.73 GB`) |
| **`e2e_fixed_segment`** (Full Qwen3 Step, `GA=8`) | `24,282 tok/s` (`674.7 ms`) | **`27,822 tok/s` (`1.146x`, `5/5`)** | **`28,779 tok/s` (`1.185x`, `5/5`)** | `63.25 / 57.13 / 56.52 GB` (`-6.12 / -6.73 GB`) |

*(Amdahl decomposition per `16,384`-token microbatch: non-head 28-layer BF16 trunk + AdamW accounts for `533.4 ms` [`79.1%`] of total `674.7 ms` BF16 time, capping any isolated LM-Head optimization at a theoretical `0 ms` ceiling of `1.265x`. `2-Stage NVFP4` cuts LM-Head from `141.3 ms -> 35.9 ms` [`13.3 ms` exact BF16 forward logits + `22.6 ms` full backward = `5.66x` backward speedup], capturing `74.6%` of the theoretical Amdahl ceiling with `100%` transfer into E2E wall time. In `v0.4`'s sealed 2-way `ABBA/BAAB` suite, `2-Stage NVFP4` measured `p50 = 3.9206x` head-only `[3.9166x, 3.9720x]` and `p50 = 1.1847x` E2E `[1.1806x, 1.1850x]`.)*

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

**Key Empirical Observation & Working Hypothesis — Coherent Static-Weight Quantization Bias:**
Comparing all three low-precision training variants (`v0.3.1` archived negative 1-stage NVFP4, `v0.5` separate 1-stage UE8M0-MXFP8 arm, and `v0.4` 2-stage residual NVFP4) supports the working hypothesis that **deterministic static weight quantization error $\Delta W$ (projected coherently across tokens via the non-negative softmax tail $R \ge 0$) is a primary driver to control for multi-hundred-step drift**, rather than per-token gradient variance alone (while noting this observational comparison does not uniquely isolate a single causal factor):

| Training Operator | Static `W` Quant `rel_l2` | Per-Token `dH rel_l2` | Cross-Token Coherent `dH` Bias | Update-1 `grad_norm` Ratio | `8M` Macro `Δ vs BF16` | `64M` Macro `Δ vs BF16` | `head_only` Speedup |
|---|---:|---:|---:|---:|---:|---:|---:|
| Archived 1-Stage `NVFP4` ([`v0.3.1`](studies/v031_1stage_pilot_negative/)) | `9.54%` | `0.026` | `0.199–0.369` | `1.2091` (`+20.9%`) | `+0.073110` (FAIL) | Halted | `~4.4x` |
| 1-Stage `UE8M0-MXFP8` (`v0.5`) | `2.66%` | **`0.0063–0.0068`** (`cos 0.99998`) | `0.0874–0.1049` | `1.0124` (`+1.24%`) | `+0.009797` | `+0.029572` (drifts `> +0.014` bar) | `2.547x` |
| **2-Stage Residual `NVFP4` (`v0.4`)** | **`0.87%`** | `0.014` (`cos 0.9999`) | **`0.0379–0.0529`** (`< BF16`) | **`1.0015`** (`+0.15%`) | **`+0.000735`** | **`-0.003340`** (tracks BF16 within noise) | **`3.931x`** |
| Chunked `BF16` Reference | `0.23%` | `0.0044` | `0.0600–0.0861` | `1.0000` | `0.000000` | `0.000000` | `1.000x` |

Even though the separate 1-stage `UE8M0-MXFP8` arm had `>2x` lower per-token `dH` error (`0.65%` vs `1.4%`), `5x` lower `dW` error (`0.58%` vs `3.1%`), and `7.75e-8` / `7.18e-8` decoded FP64 dual zero-sum residuals, it missed the original `v0.4` coherent-`dH` bias gate across all three diagnostic batches (`0.0874–0.1049`; threshold relaxed solely to continue engineering verification) and drifted `+0.029572 nats/tok` over `488` updates (zero NaNs, `31,232` native-FP32 `VEC32_UE8M0` GEMMs, `27,638 tok/s` mean). By cutting static `W` error to `0.87%` via a step-cached residual stage, **2-Stage Residual `NVFP4` outperformed 1-stage `UE8M0-MXFP8` in this study on both measured training throughput (`3.931x` vs `2.547x` head-only, `1.185x` vs `1.146x` E2E, `-6.73 GB` vs `-6.12 GB` peak allocated VRAM) and `64M` BF16-eval closeness (`-0.003340` vs `+0.029572`)**.

*(Qualification Reminder: Per `v0.4` §5, English-only FineWeb-Edu continued pretraining caused both Arm A and Arm B to drift `+0.087` / `+0.084` above `C0` on out-of-distribution domains while `en_web` remained at `C0` parity `2.5700 / 2.5693` vs `2.5693`, triggering the `Arm A vs C0` sanity guard and qualifying paired training closeness as exploratory. The small `-0.003340` single-seed difference is interpreted as finite-horizon variance around BF16 parity, not a quality improvement.)*

---

## 2. Companion Study — Inference `1 + 6` PTQ vs QAT-KL Head Replacement (`v0.5` Track 1 & `v0.6`)

![Inference Logit-Margin Flips and GSM8K Pareto Frontier](assets/fig2_inference_frontier_and_margin_flips.png)

*Figure 2 (generated directly from two separate studies: `v0.5` single-eval & `v0.6` 3-seed downstream): **(A) `v0.5` Fixed-Prefix Dequantized Reference Eval:** Top-1 flip rate stratified by BF16 `top1 - top2` logit margin across `2,105,344` common held-out positions (`0 / 957,755` flips per calibrated QAT-KL arm at `margin >= 2.0`; shared positions across arms, not 3-seed replicates or lossless generation). **(B) `v0.6` Downstream Eval:** `3`-seed `GSM8K` 8-shot greedy accuracy (`mean ± sample std`, `N = 1,319`, same test set) vs **estimated packed head payload** (`311.2 -> 160.4 / 92.1 / 87.5 MB`; not measured allocator VRAM), showing `qat_kl_nvfp4_hot8k` (`92.1 MB`) alongside `qat_kl_ue8m0_mxfp8` (`160.4 MB`) while preserving `qat_kl_nvfp4_pure` (`-1.82 pp`, uncorrected `min_p = 0.021`) as an explicit negative result.*

Replacing a pretrained BF16 LM-Head post-hoc (`PTQ`) reduces **estimated packed head payload** (`311.16 -> 160.44 / 92.06 / 87.52 MB`; discrete-encoding estimates, not whole-model size or measured inference allocator VRAM) at the cost of finite discretization loss. We evaluate **`1` stock BF16 reference + `3` PTQ arms + `3` QAT-KL arms** (plus `2` unrotated direct drop-in PTQ diagnostics) under strictly locked controls on `Qwen/Qwen3-0.6B-Base@da87bfb608c1`: frozen stock BF16 trunk & `embed_tokens` (untied quantized `lm_head` only), identical orthonormal `H_1024` transform (`max_abs_err = 1.63e-6`), identical Hot-8K frequency mask (`88.79%` token coverage), strictly disjoint 5-domain public distillation corpus (`1,054,720` tokens, `0` overlap with held-out val shards or downstream test sets), calibrated STE + pure teacher KL (`800` steps, `batch=4096`, `AdamW lr=3e-5 -> 1e-6, warmup=40, eps=1e-6`), and **real discrete quantized-dequantized weights** (`TF32=False`, FP64 accumulation).

### 2.1 Held-Out 5-Domain NLL, KL & Margin-Stratified `Top-1` Flip Rate (`v0.5`, `2,105,344` Common Positions)

Raw report: [`studies/v05_infer_1plus6_and_mxfp8_ue8m0/infer_1plus6_report.json`](studies/v05_infer_1plus6_and_mxfp8_ue8m0/infer_1plus6_report.json).

| Arm (`H_1024` unless noted) | Packed Payload | 5-Dom `nats/tok` | `Δ vs BF16` | `KL vs BF16` | `Top-1` Match | Flip `[0, 0.25)` | Flip `[0.25, 0.5)` | Flip `[0.5, 1.0)` | Flip `[1.0, 2.0)` | Flip `[2.0, 4.0)` | Flip `[4.0, ∞)` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`0_bf16_stock`** (Teacher) | `311.16 MB` | `1.960762` | `+0.000000` | `0.000000` | `100.00%` | `0.000%` | `0.000%` | `0.000%` | `0.000%` | `0.000%` | `0.000%` |
| `diag_ptq_unrot_ue8m0_mxfp8` *(no `H_1024`)* | `160.44 MB` | `1.964523` | `+0.003761` | `0.004914` | `95.64%` | `37.418%` | `7.551%` | `0.237%` | `0.000%` | `0.000%` | `0.000%` |
| `ptq_ue8m0_mxfp8` (PTQ) | `160.44 MB` | `1.963749` | `+0.002987` | `0.003230` | `96.43%` | `33.149%` | `4.135%` | `0.053%` | `0.000%` | `0.000%` | `0.000%` |
| **`qat_kl_ue8m0_mxfp8` (QAT-KL)** | **`160.44 MB`** | **`1.961475`** | **`+0.000713`** | **`0.001232`** | **`97.49%`** | **`26.106%`** | **`0.447%`** | **`0.0003%`** | **`0.000%`** | **`0.000%`** | **`0.000%`** |
| `ptq_nvfp4_hot8k` (PTQ) | `92.06 MB` | `1.972384` | `+0.011622` | `0.011810` | `94.90%` | `37.713%` | `10.735%` | `2.483%` | `0.176%` | `0.0005%` | `0.000%` |
| **`qat_kl_nvfp4_hot8k` (QAT-KL)** | **`92.06 MB`** | **`1.962659`** | **`+0.001897`** | **`0.002948`** | **`96.97%`** | **`28.688%`** | **`2.787%`** | **`0.159%`** | **`0.002%`** | **`0.000%`** | **`0.000%`** |
| `diag_ptq_unrot_nvfp4_pure` *(no `H_1024`)* | `87.52 MB` | `2.005925` | `+0.045163` | `0.046814` | `87.60%` | `52.515%` | `37.715%` | `18.876%` | `2.851%` | `0.015%` | `0.000%` |
| `ptq_nvfp4_pure` (PTQ) | `87.52 MB` | `1.997524` | `+0.036762` | `0.035413` | `89.27%` | `50.948%` | `34.028%` | `13.582%` | `1.236%` | `0.003%` | `0.000%` |
| **`qat_kl_nvfp4_pure` (QAT-KL)** | **`87.52 MB`** | **`1.968306`** | **`+0.007544`** | **`0.008852`** | **`94.31%`** | **`42.356%`** | **`13.706%`** | **`1.592%`** | **`0.020%`** | **`0.000%`** | **`0.000%`** |

*(Token counts per BF16 `top1 - top2` logit margin bucket: `[0, 0.25): 199,084`, `[0.25, 0.5): 219,677`, `[0.5, 1.0): 331,787`, `[1.0, 2.0): 397,041`, `[2.0, 4.0): 381,969`, `[4.0, ∞): 575,786`. Across calibrated QAT-KL arms, `98.1%` [`qat_kl_ue8m0_mxfp8`], `89.6%` [`qat_kl_nvfp4_hot8k`], and `70.4%` [`qat_kl_nvfp4_pure`] of remaining flips lie inside `[0, 0.25)` [`>95.5%` inside `[0, 0.5)`], with `0 / 957,755` flips at `margin >= 2.0`. An archived uncalibrated run with `AdamW(peak_lr=5e-4, eps=1e-8)` is preserved verbatim in [`studies/v05_infer_1plus6_and_mxfp8_ue8m0/infer_1plus6_report_lr5e4_overlr_diag.json`](studies/v05_infer_1plus6_and_mxfp8_ue8m0/infer_1plus6_report_lr5e4_overlr_diag.json) showing how small `eps=1e-8` over-steps quiet vocab rows.)*

### 2.2 Official-Aligned Downstream Benchmarks with 3-Seed QAT-KL & Paired Tests (`v0.6`, `17,879` Questions)

To quantify downstream accuracy impact beyond perplexity, deterministic PTQ arms were evaluated once (single run; not zero experimental variance) while QAT-KL arms were distilled across **3 independent seeds (`20261215`, `20261216`, `20261217`)** on the same fixed test sets, reporting `mean ± sample std`, per-seed two-sided McNemar p-values (`min_p` denotes the uncorrected minimum across the 3 per-seed comparisons vs `0_bf16_stock`, not a cross-seed equivalence or superiority test), and 10,000× paired Bootstrap 95% CIs (raw report & per-question 0/1 arrays: [`studies/v06_downstream_benchmarks_1plus6/downstream_1plus6_report.json`](studies/v06_downstream_benchmarks_1plus6/downstream_1plus6_report.json), [`per_question_correct.npz`](studies/v06_downstream_benchmarks_1plus6/per_question_correct.npz)):

| Arm (`Qwen/Qwen3-0.6B-Base`, `15` evaluated arms) | `MMLU` 5-shot *(Pure OOD, `N=14,042`)* | `C-Eval` 5-shot *(Pure OOD, `N=1,346`)* | `ARC-C` 25-shot `acc_norm` *(Pure OOD, `N=1,172`)* | `GSM8K` 8-shot greedy *(0-Overlap In-Dom, `N=1,319`)* | `GSM8K` Exact-Text Match |
|---|---:|---:|---:|---:|---:|
| **`0_bf16_stock`** (`311.16 MB`) | `52.40%` (`0.00pp`) | `56.17%` (`0.00pp`) | `44.71%` (`0.00pp`) | **`58.38%`** (`0.00pp`) | `100.0%` |
| `diag_ptq_unrot_ue8m0_mxfp8` *(no `H`)* | `52.12%` (`-0.28pp`, `p=0.21`) | `56.24%` (`+0.07pp`, `p=1.00`) | `44.97%` (`+0.26pp`, `p=0.66`) | `57.85%` (`-0.53pp`, `p=0.55`) | `33.8%` |
| `ptq_ue8m0_mxfp8` (`160.44 MB`) | `52.56%` (`+0.16pp`, `p=0.42`) | `55.50%` (`-0.67pp`, `p=0.26`) | `45.56%` (`+0.85pp`, `p=0.03`) | `57.24%` (`-1.14pp`, `p=0.13`) | `43.7%` |
| **`qat_kl_ue8m0_mxfp8` (3-seed)** | **`52.45% ± 0.04%`** (`+0.05pp`, `min_p=0.45`) | **`56.29% ± 0.48%`** (`+0.12pp`, `min_p=0.21`) | **`45.02% ± 0.05%`** (`+0.31pp`, `min_p=0.29`) | **`57.59% ± 0.75%`** (`-0.78pp`, `min_p=0.04`) | **`52.5%`** |
| `ptq_nvfp4_hot8k` (`92.06 MB`) | `52.56%` (`+0.16pp`, `p=0.42`)* | `55.50%` (`-0.67pp`, `p=0.26`)* | `44.80%` (`+0.09pp`, `p=1.00`) | `56.94%` (`-1.44pp`, `p=0.08`) | `39.6%` |
| **`qat_kl_nvfp4_hot8k` (3-seed)** | **`52.50% ± 0.08%`** (`+0.10pp`, `min_p=0.22`) | **`56.22% ± 0.19%`** (`+0.05pp`, `min_p=0.71`) | **`44.57% ± 0.13%`** (`-0.14pp`, `min_p=0.65`) | **`57.75% ± 0.48%`** (`-0.63pp`, `min_p=0.22`) | **`46.1%`** |
| `diag_ptq_unrot_nvfp4_pure` *(no `H`)* | `51.82%` (`-0.58pp`, `p=0.055`) | `55.65%` (`-0.52pp`, `p=0.66`) | `44.97%` (`+0.26pp`, `p=0.81`) | `56.94%` (`-1.44pp`, `p=0.20`) | `8.0%` |
| `ptq_nvfp4_pure` (`87.52 MB`) | `51.82%` (`-0.58pp`, `p=0.061`) | `56.46%` (`+0.30pp`, `p=0.79`) | `44.88%` (`+0.17pp`, `p=0.90`) | `57.16%` (`-1.21pp`, `p=0.28`) | `9.6%` |
| **`qat_kl_nvfp4_pure` (3-seed)** | `52.26% ± 0.33%` (`-0.14pp`, `min_p=0.03`) | `55.65% ± 0.58%` (`-0.52pp`, `min_p=0.28`) | `44.54% ± 0.51%` (`-0.17pp`, `min_p=0.22`) | **`56.56% ± 0.15%`** (`-1.82pp`, `min_p=0.02`) | `24.2%` |

*\*Methodological note on `ptq_nvfp4_hot8k`: single-token multiple-choice options (`" A".." D"`, `"A".."D"`) all reside inside the Top-8K hot vocabulary, so zero-training `ptq_nvfp4_hot8k` shares the exact same `UE8M0-MXFP8` choice rows as `ptq_ue8m0_mxfp8` on `MMLU` and `C-Eval` (whereas full-vocab `ARC-Challenge` completion log-likelihood and autoregressive `GSM8K` CoT exercise all `151,936` rows).*

**Honest Interpretation of Downstream Results:**
1. **Pure OOD Multiple-Choice (`MMLU 14,042`, `C-Eval 1,346`, `ARC-C 1,172`):** Both `qat_kl_ue8m0_mxfp8` (`160.44 MB` packed payload) and `qat_kl_nvfp4_hot8k` (`92.06 MB` packed payload) are close to `0_bf16_stock` (`|Δ| <= 0.31 pp`, uncorrected per-seed `min_p >= 0.21`), with tight seed spread on `MMLU` (`±0.04%` / `±0.08%`); non-significance is not a formal equivalence test and does not establish superiority of `Hot-8K` over `MXFP8`. Zero-training `ptq_nvfp4_pure` drops `-0.58 pp` (`-82` net questions on `MMLU`, `p=0.061`); `QAT-KL` recovers most of this loss (`52.26% ± 0.33%`, `-0.14 pp`).
2. **Multi-Step Autoregressive `GSM8K` (`1,319` Qs) Shows Real Lossy Trade-Offs:**
   - **All post-hoc quantized heads incur measurable generation loss and trajectory divergence** — even `qat_kl_ue8m0_mxfp8` averages **`-0.78 ± 0.75 pp`** (`seeds=[58.45%, 57.24%, 57.09%]`) with `52.5%` 3-seed mean exact-text match (`48.7%` on `s20261215`).
   - **`qat_kl_nvfp4_hot8k` (`92.06 MB` packed payload, `+4.54 MB` over pure FP4) offers a strong low-payload trade-off:** recovers `+0.81 pp` over PTQ (`56.94% -> 57.75% ± 0.48%`, `-0.63 pp`, uncorrected `min_p = 0.22`), comparable to 8-bit `qat_kl_ue8m0_mxfp8` (`57.59% ± 0.75%`) at `1.74x` smaller packed payload, with `46.1%` 3-seed mean exact-text match (`45.6%` on `s20261215`; does not prove superiority over MXFP8).
   - **Negative Result Preserved (`qat_kl_nvfp4_pure`):** Quantizing all `151,936` rows to 4-bit (`87.52 MB` packed payload) leaves a persistent **`-1.82 ± 0.15 pp`** drop on `GSM8K` (`56.56%`, uncorrected `min_p = 0.021`, `24.2%` 3-seed mean exact-text match) even after `QAT-KL` — preserved as an explicit negative result motivating `Hot-8K` protection.

### 2.3 Single-Seed Repeat, Raw Generation Archive & Bounded Surface Diagnostics (`v0.6` Seed `20261215`, `1 + 6` Core Arms)

To inspect the raw generated text behind `GSM8K` trajectory divergence, we re-ran all `1 + 6` core arms for a single seed (`seed = 20261215`) on a second Blackwell G4 instance, matching all **`9,233 / 9,233` per-question `0/1` correctness flags** against sealed `v0.6` `per_question_correct.npz` *(this verifies `0/1` correctness-flag agreement across the two runs, NOT bit-identical logits or identical text across instances)*, and archived all `1,319 x 7 = 9,233` GSM8K generations ([`gsm8k_raw_generations_1plus6.jsonl.gz`](studies/v06_downstream_benchmarks_1plus6/qualitative_outputs/gsm8k_raw_generations_1plus6.jsonl.gz)) plus `16 x 7 = 112` multi-domain open-ended prompts (`EN / ZH / Python / Math`, [`open_ended_fluency_1plus6.jsonl`](studies/v06_downstream_benchmarks_1plus6/qualitative_outputs/open_ended_fluency_1plus6.jsonl)), with side-by-side raw text excerpts in [`qualitative_samples.md`](studies/v06_downstream_benchmarks_1plus6/qualitative_outputs/qualitative_samples.md):

| Arm (`seed = 20261215`, `N = 1,319` GSM8K) | GSM8K Acc | Exact Text Match | Diverged & Still Correct | Mean Tokens (vs BF16) | Parseable Ans | Rep-Loop (`rep4>0.30`) | Hit `512` Cap | UTF-8 `\ufffd` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`0_bf16_stock`** | `58.38%` | `100.0%` | `0/0 (-)` | `111.8` (`1.000x`) | `100.00%` | `2.73%` | `0.76%` | `0.00%` |
| `ptq_ue8m0_mxfp8` | `57.24%` | `43.7%` | `373/742` (`50.3%`) | `111.8` (`1.000x`) | `100.00%` | `3.18%` | `0.99%` | `0.00%` |
| **`qat_kl_ue8m0_mxfp8`** | `58.45%` | `48.7%` | `356/677` (`52.6%`) | `111.0` (`0.993x`) | `100.00%` | `2.65%` | `0.53%` | `0.00%` |
| `ptq_nvfp4_hot8k` | `56.94%` | `39.6%` | `398/797` (`49.9%`) | `112.8` (`1.009x`) | `100.00%` | `3.11%` | `1.14%` | `0.00%` |
| **`qat_kl_nvfp4_hot8k`** | `58.30%` | `45.6%` | `371/718` (`51.7%`) | `112.3` (`1.005x`) | `100.00%` | `3.11%` | `0.61%` | `0.00%` |
| `ptq_nvfp4_pure` | `57.16%` | `9.6%` | `652/1193` (`54.6%`) | `116.4` (`1.041x`) | `100.00%` | `4.25%` | `1.29%` | `0.00%` |
| `qat_kl_nvfp4_pure` | `56.41%` | `25.9%` | `505/977` (`51.7%`) | `112.0` (`1.002x`) | `100.00%` | `2.88%` | `0.91%` | `0.00%` |

- **Bounded Single-Seed Surface Diagnostics:** Across all `9,233` archived GSM8K outputs and `112` open-ended `EN / ZH / Python / Math` continuations (`seed = 20261215`), every arm observed `0.00%` replacement characters (`U+FFFD`) and `100.00%` parseable GSM8K final answers. On `qat_kl_ue8m0_mxfp8` and `qat_kl_nvfp4_hot8k`, output lengths (`0.993x` / `1.005x`), 4-gram repetition proxies (`2.65%` / `3.11%` vs `2.73%`), and `512`-token truncation rates (`0.53%` / `0.61%` vs `0.76%`) stay close to stock BF16; `51.7%–52.6%` of diverged trajectories still reached the correct final answer (nearly symmetric gain/drop: `39/38` and `40/41`). *(Note: parseability, length, `rep4`, truncation, and absence of `U+FFFD` are bounded proxies for a single seed—not exhaustive raw UTF-8 byte validation or a proof of fluency; likewise, reaching a correct final answer after diverging does not prove intermediate reasoning validity or strict paraphrase equivalence.)*
- **Qualitative Observation on `qat_kl_nvfp4_pure` (`-1.97 pp` on `s20261215`):** On the archived single-seed transcripts ([`qualitative_samples.md` §3.2](studies/v06_downstream_benchmarks_1plus6/qualitative_outputs/qualitative_samples.md)), `QAT-KL` reduced the surface repetition proxy (`4.25% -> 2.88%`) and length ratio (`1.041x -> 1.002x`), while qualitative failures showed fluent-looking incorrect arithmetic steps (this single-seed inspection does not isolate a sole root cause from repetition proxies or sample excerpts alone). On the 16 open-ended prompts, stock `Qwen3-0.6B-Base` itself entered greedy loops on `7/16` prompts as expected for an unaligned base model; quantized arms exhibited `4/16–6/16` loops with `0/16` `U+FFFD` occurrences.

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

- **Memory-Bandwidth vs Tile-Padding Overhead (`M=1..16`):** At tiny decode batch sizes, cuBLASLt `VEC32_UE8M0` pads `M` to `128` (`0.1416 ms` floor vs `0.0895 ms` MXFP8 GDDR7 bandwidth floor, `63%` BW efficiency) and still outperforms BF16 (`0.209–0.217 ms`, `1.47–1.53x`). Custom decode PTX kernels that unpack 4-bit/8-bit weights into `mma.sync.aligned.m16n8k16.f16` (rather than native Blackwell `tcgen05` hardware block-scaled MMA) remain **unpack-ALU limited at `M >= 4`** and incur fixed `H_1024` FWHT launch latency (`~0.01–0.02 ms`). Consequently, measured decode latencies reflect current kernel ceilings, **not** Blackwell's native `tcgen05` hardware limit.
- **Training Backward Bottlenecks (`M=4096`):**
  1. Forward logits (`F.linear(hc_bf16, W_bf16)`) remain full BF16 (`13.3 ms / 35.9 ms`) and the `64x64` dual-quantizer reads BF16 logits from HBM twice (Pass 1 stats + Pass 2 dual quantization); fusing forward logits or chunk-level tiling offers remaining headroom.
  2. `2-Stage NVFP4` launches 3 NVFP4 GEMMs (`dH_w0`, `dH_w1`, `dW`) plus an unfused `fp32 -> bf16` cast before the spike epilogue, yet beats 2-GEMM `UE8M0-MXFP8` (`3.93x` vs `2.55x` head-only) because Blackwell `sm_120a` FP4 Tensor Cores deliver `2x` the compute throughput and `0.5x` the operand bandwidth of FP8.
  3. Whole-model E2E speedup (`1.185x` NVFP4 / `1.146x` MXFP8) is **Amdahl-bounded** by the unchanged 28-layer BF16 SDPA trunk (`79.1%` of BF16 step time). Pairing this LM-Head with FP8/FP4 Transformer trunk linear layers (or larger `V / D` vocabularies such as `248K`) shifts a much larger share of step time into the LM-Head and amplifies E2E gains.

---

## 4. Algorithm Details & Independent Audit Trail

### 4.1 Spike-Split Row-Absorbed Operators
- **2-Stage Residual NVFP4 (`csrc/spike_split_nvfp4.cuh`):** Exact FP32 `(y, top1)` spike bypass + confidence-decoupled `Z_i`-cancelling tail ($p_{ij}/s_i = 2048 e^{z_{ij}-m_i}$) in 1-pass `64x64` SMEM dual-layout (`128x4` swizzled `UE4M3`, **software E2M1 stochastic rounding**: software neighbor selection followed by `cvt.rn.satfinite.e2m1x2.f32` packing, not native `cvt.rs`; 32-bit probability threshold grid below magnitude `1` and 22-bit mantissa carry on `[1, 6]`, unbiased in conditional expectation only within the unclipped `[-6, 6]` domain when the fractional probability is representable under uniform `r32`, while sub-`2^-34` normalized magnitudes flush threshold to `0`) + exact `uint64_t x1024` independent dual zero-sum (`rs_R`, `rs_C`, decoded FP64 residual `5.29e-8` / `5.14e-8`) + GPU residual weight decomposition `W ≈ W_0 + W_1` (`p415_nvfp4_t_residual_bf16_kernel`, `10.98x` weight error cut).
- **1-Stage `UE8M0-MXFP8` (`csrc/spike_split_mxfp8_ue8m0.cuh`):** Exact FP32 `(y, top1)` spike bypass + `c_max = 384.0f` 1-pass `64x64` SMEM FP32-staged dual-layout (`cvt.rn.satfinite.e4m3x2.f32`, round-up power-of-two `1x32 UE8M0` scales satisfying $224 d < \text{amax} \le 448 d$ with zero overflow/NaN) + exact FP64 (`double`) independent dual zero-sum (`7.75e-8` / `7.18e-8` decoded FP64 residual) + native cuBLASLt `CUBLASLT_MATMUL_MATRIX_SCALE_VEC32_UE8M0` FP32 `dH`/`dW` output (0 spills across all 6 kernels, `1.45e-8` synthetic GEMM parity vs FP64).

### 4.2 Independent Audit Trail (`gemini-4-neon`, `reasoning_effort=medium`)
- **`v0.4` R0–R3 Audits (`25/25` hashes intact in [`audit/SHA256SUMS.txt`](audit/SHA256SUMS.txt)):** [`r0_signoff.md`](audit/r0_signoff.md), [`r1_blind_decision.md`](audit/r1_blind_decision.md), [`r2_engineering_unblind_decision.md`](audit/r2_engineering_unblind_decision.md), [`r3_release_decision.md`](audit/r3_release_decision.md) — all `PASS`.
- **`v0.5` Audit (`16/16` hashes intact in [`studies/v05_infer_1plus6_and_mxfp8_ue8m0/audit/SHA256SUMS.txt`](studies/v05_infer_1plus6_and_mxfp8_ue8m0/audit/SHA256SUMS.txt)):** [`studies/v05_infer_1plus6_and_mxfp8_ue8m0/audit/v05_audit_decision.md`](studies/v05_infer_1plus6_and_mxfp8_ue8m0/audit/v05_audit_decision.md) — `V05_AUDIT_VERDICT: PASS`.
- **`v0.6` Downstream Audit (`4/4` hashes intact in [`studies/v06_downstream_benchmarks_1plus6/audit/SHA256SUMS.txt`](studies/v06_downstream_benchmarks_1plus6/audit/SHA256SUMS.txt)):** [`studies/v06_downstream_benchmarks_1plus6/audit/v06_audit_decision.md`](studies/v06_downstream_benchmarks_1plus6/audit/v06_audit_decision.md) — independently recomputes all 4 benchmark accuracies, 3-seed `mean ± std`, McNemar exact p-values, and Bootstrap 95% CIs directly from `per_question_correct.npz`.
- **`v0.6` Raw Generation & Single-Seed Repeat Addendum (`5/5` hashes sealed in [`studies/v06_downstream_benchmarks_1plus6/qualitative_outputs/SHA256SUMS.txt`](studies/v06_downstream_benchmarks_1plus6/qualitative_outputs/SHA256SUMS.txt)):** Verified `0 / 9,233` per-question `0/1` correctness-flag diffs against `per_question_correct.npz` (not verbatim text identity across instances) and independent recomputation of bounded surface diagnostics from raw JSONL archives.

---

## 5. Repository Layout & Verification

```text
assets/                                Publication figures generated directly from sealed JSON/JSONL logs
csrc/                                  Standalone Blackwell sm_120a CUDA C++/PTX extensions (NVFP4 + UE8M0-MXFP8)
spike_split_lmhead/                    Architecture-agnostic Python package (ops.py, adapter.py, mxfp8_ops.py)
tests/                                 CPU-runnable pytest smoke & autograd fallback contract tests
pyproject.toml                         Editable package metadata (`pip install -e ".[dev]"`)
scripts/                               Public reproduction, P1 gates, timing, 64M train, 1+6 & v0.6 downstream eval
prereg/, hardware/, ablation/, X/, Y/, audit/   Sealed v0.4 protocol, logs & R0–R3 audits
studies/v031_1stage_pilot_negative/             Archived negative 1-stage NVFP4 8M pilot
studies/v05_infer_1plus6_and_mxfp8_ue8m0/       v0.5 spec, Track 1 (1+6 NLL/KL/flip), Track 2 (UE8M0) & audit
studies/v06_downstream_benchmarks_1plus6/       v0.6 spec, 3-seed MMLU/C-Eval/ARC-C/GSM8K, per-Q npz, raw-text fluency & audit
```

### Verify All `50/50` Sealed Cryptographic Hashes & Run Smoke Tests Locally (No GPU Required)
```bash
pytest -v
sha256sum -c audit/SHA256SUMS.txt
sha256sum -c studies/v05_infer_1plus6_and_mxfp8_ue8m0/audit/SHA256SUMS.txt
sha256sum -c studies/v06_downstream_benchmarks_1plus6/audit/SHA256SUMS.txt
sha256sum -c studies/v06_downstream_benchmarks_1plus6/qualitative_outputs/SHA256SUMS.txt
```

## License

Apache License 2.0 — see [`LICENSE`](LICENSE).
