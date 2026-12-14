#!/usr/bin/env python3
"""
NS-Tau-P415-G4-v0.3-Public-Qwen3 Paired Experiment Adapter, Unforgeable Dispatch Receipts,
Deterministic CPU BatchPlan (uint32), and Full-State Snapshot Engine.

100% public, architecture-agnostic standard PyTorch + HuggingFace Transformers integration:
- Backbone: `Qwen/Qwen3-0.6B-Base` (pinned revision, D=1024, V=151936, L=28, tied embeddings).
- Training precision: FP32 master weights + `torch.amp.autocast("cuda", dtype=torch.bfloat16)`
  for the shared Transformer trunk (identical on Arm A & Arm B), replacing ONLY the LM-Head
  VJP via `compute_universal_lm_head_ce(mode="bf16" | "nvfp4_spike_split", direct_grad_accum=False)`.
- Optimizer: standard PyTorch `AdamW(fused=True)` (identical decay/no-decay groups on both arms).
- Receipts: read-only in-memory proxy around compiled CUDA extension + balanced autograd
  `grad_fn.register_hook` backward-completion proof verified after shared CUDA stream fence
  and before `optimizer.step()`.
- Isolated SR RNG: Arm B derives deterministic 63-bit keys solely from `(seed_pair, sr_counter)`
  so PyTorch CPU/CUDA RNG is completely untouched and snapshots/rollbacks are exact.
"""
from __future__ import annotations

import hashlib
import json
import math
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn

from . import ops as ss_ops

IGNORE_SENTINEL_U32 = 0xFFFFFFFF


class DispatchContractViolation(RuntimeError):
    """Raised immediately on any missing, duplicate, unknown, wrong-role, or fallback receipt."""

    def __init__(self, code: str, message: str, receipt: Optional[dict] = None):
        super().__init__(f"[{code}] {message}")
        self.code = code
        self.receipt = receipt or {}


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        while True:
            buf = f.read(8 * 1024 * 1024)
            if not buf:
                break
            h.update(buf)
    return h.hexdigest()


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def model_weight_fingerprint(model: nn.Module) -> str:
    h = hashlib.sha256()
    for name, p in model.named_parameters():
        arr = p.detach().cpu().contiguous()
        h.update(name.encode("utf-8") + b"\x00")
        h.update(str(tuple(arr.shape)).encode("utf-8") + b"\x00")
        h.update(str(arr.dtype).encode("utf-8") + b"\x00")
        raw = arr.reshape(-1).view(torch.uint8).numpy().tobytes()
        h.update(len(raw).to_bytes(8, "little"))
        h.update(raw)
    return h.hexdigest()


def sample_param_probes(model: nn.Module) -> dict[str, Any]:
    """Deterministic lightweight parameter probes to verify updates and cache alignment."""
    probes: dict[str, Any] = {}
    targets = [
        ("lm_head_row0_8", model.lm_head.weight[0, :8]),
        ("lm_head_last_8", model.lm_head.weight[-1, :8]),
        ("layer0_qproj_0_8", model.model.layers[0].self_attn.q_proj.weight[0, :8]),
        ("layer_last_down_0_8", model.model.layers[-1].mlp.down_proj.weight[0, :8]),
        ("final_norm_0_8", model.model.norm.weight[:8]),
    ]
    for k, t in targets:
        v = t.detach().float().cpu().tolist()
        probes[k] = [round(float(x), 7) for x in v]
    probes["lm_head_l2"] = round(float(model.lm_head.weight.detach().float().norm().item()), 6)
    return probes


def compute_microbatch_digest(
    x_cpu: np.ndarray,
    y_cpu: np.ndarray,
    valid_mask_cpu: np.ndarray,
    *,
    shard_id: int,
    global_order: int,
    shard_offset: int,
    ignore_sentinel: int = IGNORE_SENTINEL_U32,
) -> str:
    """Spec §7 deterministic CPU sample-sequence SHA-256 digest."""
    assert x_cpu.shape == y_cpu.shape == valid_mask_cpu.shape
    mask_u8 = np.ascontiguousarray(valid_mask_cpu, dtype=np.uint8)
    x_u32 = np.ascontiguousarray(x_cpu, dtype="<u4")
    y_raw = np.asarray(y_cpu, dtype=np.int64)
    y_u32 = np.where(mask_u8.astype(bool), y_raw, np.int64(ignore_sentinel)).astype("<u4", copy=False)
    y_u32 = np.ascontiguousarray(y_u32)

    h = hashlib.sha256()
    header = json.dumps(
        {
            "fmt": "spike_split_seq_digest_v1",
            "shape": list(x_cpu.shape),
            "shard_id": int(shard_id),
            "global_order": int(global_order),
            "shard_offset": int(shard_offset),
            "ignore_sentinel_u32": int(ignore_sentinel),
            "valid_tokens": int(mask_u8.sum()),
        },
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    for part in (header, x_u32.tobytes(), y_u32.tobytes(), mask_u8.tobytes()):
        h.update(len(part).to_bytes(8, "little"))
        h.update(part)
    return h.hexdigest()


class DeterministicBatchPlan:
    """Pre-registered CPU batch sampler over a read-only uint32 token stream.
    Produces byte-identical microbatch sequences for Arm A and Arm B."""

    def __init__(
        self,
        shard_path: str | Path,
        *,
        micro_batch: int,
        seq_len: int,
        ga: int,
        total_updates: int,
        seed_pair: int,
        vocab_size: int = 151936,
        shard_id: int = 0,
        start_token_offset: int = 0,
    ):
        self.shard_path = Path(shard_path)
        self.micro_batch = int(micro_batch)
        self.seq_len = int(seq_len)
        self.ga = int(ga)
        self.total_updates = int(total_updates)
        self.seed_pair = int(seed_pair)
        self.vocab_size = int(vocab_size)
        self.shard_id = int(shard_id)
        self.start_token_offset = int(start_token_offset)

        self.mm = np.memmap(self.shard_path, dtype="<u4", mode="r")
        self.tokens_per_micro = self.micro_batch * self.seq_len
        self.tokens_per_update = self.tokens_per_micro * self.ga
        self.total_micros = self.total_updates * self.ga

        max_windows = (len(self.mm) - self.start_token_offset - 1) // self.tokens_per_micro
        if max_windows < self.total_micros:
            raise ValueError(
                f"Train shard too small: need {self.total_micros} windows of {self.tokens_per_micro} tok, have {max_windows}"
            )
        rng = np.random.Generator(np.random.PCG64(int(seed_pair)))
        perm = rng.permutation(max_windows)[: self.total_micros]
        self.offsets: List[int] = [int(self.start_token_offset + int(w) * self.tokens_per_micro) for w in perm]

        plan_payload = {
            "fmt": "spike_split_sampler_plan_u32_v1",
            "shard_id": self.shard_id,
            "seed_pair": self.seed_pair,
            "micro_batch": self.micro_batch,
            "seq_len": self.seq_len,
            "ga": self.ga,
            "total_updates": self.total_updates,
            "vocab_size": self.vocab_size,
            "pool_windows": int(max_windows),
            "offsets": self.offsets,
        }
        self.plan_json_bytes = json.dumps(plan_payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
        self.plan_sha256 = sha256_bytes(self.plan_json_bytes)

    def get_microbatch(
        self, update_idx: int, micro_idx: int
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, int, int, str]:
        g_order = int(update_idx) * self.ga + int(micro_idx)
        if g_order < 0 or g_order >= len(self.offsets):
            raise IndexError(f"Batch plan index out of range: update={update_idx}, micro={micro_idx}")
        off = self.offsets[g_order]
        need = self.tokens_per_micro + 1
        sl = np.asarray(self.mm[off : off + need], dtype=np.int64)
        x = sl[:-1].reshape(self.micro_batch, self.seq_len)
        y = sl[1:].reshape(self.micro_batch, self.seq_len)
        valid = ((y >= 0) & (y < self.vocab_size)).astype(np.uint8)
        digest = compute_microbatch_digest(
            x, y, valid, shard_id=self.shard_id, global_order=g_order, shard_offset=off
        )
        return x, y, valid, g_order, off, digest


def build_locked_lr_schedule(
    total_updates: int = 488,
    *,
    peak_lr: float = 5.0e-5,
    min_lr: float = 1.0e-5,
    warmup_updates: int = 16,
    weight_decay: float = 0.05,
    grad_clip_norm: float = 1.0,
) -> dict[str, Any]:
    """Explicit numeric LR schedule for `weight_restart_fresh_opt` continued pretraining
    of `Qwen/Qwen3-0.6B-Base` (conservative AdamW LR to avoid C0 shock; ZERO hidden ramp)."""
    entries = []
    for u in range(1, total_updates + 1):
        if u <= warmup_updates:
            lr = peak_lr * (float(u) / float(max(1, warmup_updates)))
        else:
            prog = float(u - warmup_updates) / float(max(1, total_updates - warmup_updates))
            cosine = 0.5 * (1.0 + math.cos(math.pi * prog))
            lr = min_lr + (peak_lr - min_lr) * cosine
        entries.append({"update": u, "lr": float(f"{lr:.12e}")})
    obj = {
        "fmt": "spike_split_qwen3_lr_schedule_v1",
        "state_mode": "weight_restart_fresh_opt",
        "optimizer": "torch.optim.AdamW(betas=(0.9,0.95),eps=1e-8,fused=True)",
        "total_updates": total_updates,
        "peak_lr": peak_lr,
        "min_lr": min_lr,
        "warmup_updates": warmup_updates,
        "weight_decay": weight_decay,
        "grad_clip_norm": grad_clip_norm,
        "no_hidden_resume_ramp": True,
        "updates": entries,
    }
    raw = json.dumps(obj, sort_keys=True, separators=(",", ":")).encode("utf-8")
    obj["schedule_sha256"] = sha256_bytes(raw)
    return obj


def derive_sr_seed(seed_pair: int, sr_counter: int) -> int:
    h = hashlib.sha256(f"spike_split_sr:{int(seed_pair)}:{int(sr_counter)}".encode("utf-8")).digest()
    return int.from_bytes(h[:8], "little") & 0x7FFFFFFFFFFFFFFF


class InstrumentedExtProxy:
    """Read-only in-memory wrapper around compiled `spike_split_nvfp4_sm120a_ext`.
    Records EVERY actual C++ `nvfp4_gemm` & `ce_spike_split_dual_nvfp4` launch with zero GPU sync."""

    def __init__(self, real_ext: Any):
        self._real = real_ext
        self._plan_cache: Dict[Tuple[int, int, int], bool] = {}
        self.active_ctx: Optional[dict] = None
        self.in_cache_refresh: bool = False
        self.unexpected_calls: List[dict] = []

    def query_plan_cached(self, M: int, N: int, K: int) -> bool:
        key = (int(M), int(N), int(K))
        v = self._plan_cache.get(key)
        if v is None:
            v = bool(self._real.nvfp4_plan_uses_native_fp32(int(M), int(N), int(K)))
            self._plan_cache[key] = v
        return v

    def __getattr__(self, name: str) -> Any:
        return getattr(self._real, name)

    def ce_spike_split_dual_nvfp4(
        self, lg, yc, zero_sum_renorm, independent_dw_zerosum, use_sr, apply_h16, seed, sr_dev_cnt
    ):
        ctx = self.active_ctx
        if ctx is not None:
            ci = ctx["ce_chunk_counter"]
            ctx["ce_chunk_counter"] = ci + 1
            chunk_n = int(lg.shape[0])
            start = ctx["chunk_cursor"]
            end = start + chunk_n
            ctx["chunk_cursor"] = end
            ctx["cur_chunk"] = (ci, start, end)
            ctx["ce_calls"].append(
                {
                    "chunk_idx": ci,
                    "chunk_start": start,
                    "chunk_end": end,
                    "chunk_tokens": chunk_n,
                    "vocab_size": int(lg.shape[1]),
                    "lg_dtype": str(lg.dtype),
                    "zero_sum_renorm": bool(zero_sum_renorm),
                    "independent_dw_zerosum": bool(independent_dw_zerosum),
                    "use_sr": bool(use_sr),
                    "apply_h16": bool(apply_h16),
                    "sr_dev_cnt_is_none": (sr_dev_cnt is None),
                }
            )
        else:
            self.unexpected_calls.append({"fn": "ce_spike_split_dual_nvfp4", "in_cache_refresh": self.in_cache_refresh})
        return self._real.ce_spike_split_dual_nvfp4(
            lg, yc, zero_sum_renorm, independent_dw_zerosum, use_sr, apply_h16, seed, sr_dev_cnt
        )

    def nvfp4_gemm(self, a_u8, a_sf, b_u8, b_sf, g_scale, alpha_s, out_f32, out, beta_s, dw_scratch):
        out_is_f32 = bool(out_f32)
        beta_f = float(beta_s)
        M = int(a_u8.shape[0])
        N = int(b_u8.shape[0])
        K = int(a_u8.shape[1]) * 2
        ctx = self.active_ctx
        if ctx is not None:
            ci, c_start, c_end = ctx.get("cur_chunk", (-1, -1, -1))
            ck_n = c_end - c_start
            if M == ck_n and N == ctx["D"] and K == ctx["V"] and ctx["dh_epilogue_calls"] == ci:
                if ctx.get("residual_w_stage2", False):
                    if beta_f == 0.0 and out is None:
                        role = "dH_w0"
                    elif beta_f == 1.0 and out is not None:
                        role = "dH_w1"
                    else:
                        role = f"dH_bad_beta{beta_f}"
                else:
                    role = "dH"
            elif M == ctx["V"] and N == ctx["D"] and K == ck_n and ctx["dh_epilogue_calls"] == ci + 1:
                role = "dW"
            else:
                role = f"UNEXPECTED_SHAPE_M{M}_N{N}_K{K}"
        else:
            ci, c_start, c_end = (-1, -1, -1)
            role = "dW" if out_is_f32 else "dH"

        gemm_plan = (
            ("native_fp32" if self.query_plan_cached(M, N, K) else "bf16_scratch_accum_f32")
            if out_is_f32
            else "bf16_output"
        )
        dw_plan = gemm_plan if role == "dW" else None
        dh_plan = gemm_plan if role in ("dH", "dH_w0", "dH_w1") else None

        if ctx is not None:
            ctx["nvfp4_gemm_events"].append(
                {
                    "attempt_id": ctx["attempt_id"],
                    "attempted_update": ctx["attempted_update"],
                    "micro_idx": ctx["micro_idx"],
                    "chunk_idx": ci,
                    "chunk_start": c_start,
                    "chunk_end": c_end,
                    "role": role,
                    "op": "nvfp4_gemm",
                    "M": M,
                    "N": N,
                    "K": K,
                    "out_f32": out_is_f32,
                    "beta": beta_f,
                    "has_out": (out is not None),
                    "has_dw_scratch": (dw_scratch is not None),
                    "gemm_plan": gemm_plan,
                    "dw_plan": dw_plan,
                    "dh_plan": dh_plan,
                }
            )
        else:
            self.unexpected_calls.append({"fn": "nvfp4_gemm", "role": role, "in_cache_refresh": self.in_cache_refresh})

        return self._real.nvfp4_gemm(
            a_u8, a_sf, b_u8, b_sf, g_scale, alpha_s, out_f32, out, beta_s, dw_scratch
        )

    def quant_t_nvfp4(self, x_bf, gx, apply_h16):
        ctx = self.active_ctx
        if ctx is not None:
            ctx["quant_t_calls"] += 1
        elif not self.in_cache_refresh:
            self.unexpected_calls.append({"fn": "quant_t_nvfp4", "in_cache_refresh": False})
        return self._real.quant_t_nvfp4(x_bf, gx, apply_h16)

    def nvfp4_t_residual_bf16(self, W_bf, wt_u8, wt_sf, gw0):
        ctx = self.active_ctx
        if ctx is not None:
            ctx["residual_bf16_calls"] = ctx.get("residual_bf16_calls", 0) + 1
        elif not self.in_cache_refresh:
            self.unexpected_calls.append({"fn": "nvfp4_t_residual_bf16", "in_cache_refresh": False})
        return self._real.nvfp4_t_residual_bf16(W_bf, wt_u8, wt_sf, gw0)

    def head_dh_and_hscale_nvfp4(self, *args, **kwargs):
        ctx = self.active_ctx
        if ctx is not None:
            ctx["dh_epilogue_calls"] += 1
        else:
            self.unexpected_calls.append({"fn": "head_dh_and_hscale_nvfp4", "in_cache_refresh": self.in_cache_refresh})
        return self._real.head_dh_and_hscale_nvfp4(*args, **kwargs)

    def head_dw_spike_add(self, *args, **kwargs):
        ctx = self.active_ctx
        if ctx is not None:
            ctx["dw_spike_add_calls"] += 1
        else:
            self.unexpected_calls.append({"fn": "head_dw_spike_add", "in_cache_refresh": self.in_cache_refresh})
        return self._real.head_dw_spike_add(*args, **kwargs)


def install_ext_proxy() -> InstrumentedExtProxy:
    real = ss_ops.get_spike_split_ext()
    if isinstance(real, InstrumentedExtProxy):
        return real
    proxy = InstrumentedExtProxy(real)
    ss_ops._EXT = proxy
    return proxy


class PairedQwen3HeadAdapter:
    """Head-only intervention controller for standard HuggingFace Qwen3-0.6B-Base.
    Trunk runs identically in BF16 autocast on both arms; only the LM-Head VJP differs."""

    def __init__(
        self,
        model: nn.Module,
        *,
        declared_arm: str,  # "bf16" or "nvfp4_spike_split"
        expected_dw_plan: Optional[str],
        expected_dh_plan: Optional[str] = None,
        chunk_tok: int = 4096,
        seed_pair: int = 20261214,
        zero_sum_renorm: bool = True,
        independent_dw_zerosum: bool = True,
        use_sr: bool = True,
        apply_h16: bool = False,
        residual_w_stage2: bool = True,
        allow_ignore_targets: bool = False,
    ):
        assert declared_arm in ("bf16", "nvfp4_spike_split"), f"Invalid arm: {declared_arm}"
        assert model.model.embed_tokens.weight is model.lm_head.weight, "Qwen3 tied weight identity broken!"
        self.model = model
        self.declared_arm = declared_arm
        self.expected_dw_plan = expected_dw_plan if declared_arm == "nvfp4_spike_split" else None
        self.expected_dh_plan = expected_dh_plan if declared_arm == "nvfp4_spike_split" else None
        self.chunk_tok = int(chunk_tok)
        self.seed_pair = int(seed_pair)
        self.zero_sum_renorm = bool(zero_sum_renorm)
        self.independent_dw_zerosum = bool(independent_dw_zerosum)
        self.use_sr = bool(use_sr)
        self.apply_h16 = bool(apply_h16)
        self.residual_w_stage2 = bool(residual_w_stage2)
        self.allow_ignore_targets = bool(allow_ignore_targets)

        self.proxy = install_ext_proxy()
        self.head_cache = ss_ops.LMHeadWeightCache(
            mode=declared_arm, apply_h16=self.apply_h16, residual_w_stage2=self.residual_w_stage2
        )
        self.cache_version: int = 0
        self.sr_counter: int = 0
        self.pending_receipts: List[dict] = []
        self._attempt_id: str = "init"
        self._attempted_update: int = 0
        self._micro_idx: int = 0
        self._fixed_sr_override: Optional[int] = None
        self.refresh_caches()

    def begin_update(self, attempt_id: str, attempted_update: int) -> None:
        self._attempt_id = str(attempt_id)
        self._attempted_update = int(attempted_update)
        self._micro_idx = 0
        self.pending_receipts = []
        self.proxy.unexpected_calls.clear()

    def set_micro_context(self, micro_idx: int, fixed_sr_override: Optional[int] = None) -> None:
        self._micro_idx = int(micro_idx)
        self._fixed_sr_override = fixed_sr_override

    def refresh_caches(self) -> int:
        self.proxy.in_cache_refresh = True
        try:
            self.head_cache.refresh(self.model.lm_head.weight)
            self.cache_version += 1
        finally:
            self.proxy.in_cache_refresh = False
        return self.cache_version

    def forward_loss(
        self,
        input_ids: torch.Tensor,
        targets: torch.Tensor,
        *,
        sample_digest: Optional[str] = None,
        valid_tokens: Optional[int] = None,
    ) -> torch.Tensor:
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out = self.model.model(input_ids=input_ids, use_cache=False)
            h = out.last_hidden_state
        D = int(h.shape[-1])
        return self.actual_head_dispatch(
            h.reshape(-1, D),
            self.model.lm_head.weight,
            targets.reshape(-1),
            chunk_tok=self.chunk_tok,
            sample_digest=sample_digest,
            valid_tokens=valid_tokens,
        )

    def actual_head_dispatch(
        self,
        h_in: torch.Tensor,
        W: torch.Tensor,
        targets: torch.Tensor,
        *,
        chunk_tok: Optional[int] = None,
        sample_digest: Optional[str] = None,
        valid_tokens: Optional[int] = None,
    ) -> torch.Tensor:
        ck = self.chunk_tok if chunk_tok is None else int(chunk_tok)
        N, D = int(h_in.shape[0]), int(h_in.shape[1])
        V = int(W.shape[0])
        exp_ranges = [(s, min(N, s + ck)) for s in range(0, N, ck)]
        exp_chunks = len(exp_ranges)

        sr_key_used: Optional[int] = None
        sr_counter_before = self.sr_counter
        if self.declared_arm == "nvfp4_spike_split":
            if self._fixed_sr_override is not None:
                sr_key_used = int(self._fixed_sr_override)
            else:
                self.sr_counter += 1
                sr_key_used = derive_sr_seed(self.seed_pair, self.sr_counter)

        ctx = {
            "attempt_id": self._attempt_id,
            "attempted_update": self._attempted_update,
            "micro_idx": self._micro_idx,
            "declared_arm": self.declared_arm,
            "residual_w_stage2": self.residual_w_stage2 if self.declared_arm == "nvfp4_spike_split" else False,
            "N": N,
            "D": D,
            "V": V,
            "chunk_tok": ck,
            "expected_chunks": exp_chunks,
            "expected_ranges": exp_ranges,
            "ce_chunk_counter": 0,
            "chunk_cursor": 0,
            "cur_chunk": (-1, -1, -1),
            "ce_calls": [],
            "nvfp4_gemm_events": [],
            "quant_t_calls": 0,
            "dh_epilogue_calls": 0,
            "dw_spike_add_calls": 0,
            "forward_dtype": "bfloat16",
            "h_in_dtype": str(h_in.dtype),
            "w_dtype": str(W.dtype),
            "cache_version": self.cache_version,
            "sr_counter_before": sr_counter_before,
            "sr_counter_after": self.sr_counter,
            "sr_key_used": sr_key_used,
            "sample_digest": sample_digest,
            "valid_tokens": valid_tokens if valid_tokens is not None else N,
            "bwd_completed": False,
            "dh_delivered": False,
            "dw_delivered": False,
            "grad_fn_name": None,
            "fallback_code": None,
            "dispatch_verified": False,
        }

        self.proxy.active_ctx = ctx
        try:
            loss = ss_ops.compute_universal_lm_head_ce(
                h_in,
                W,
                targets,
                mode=self.declared_arm,
                cache=self.head_cache,
                out_proj_scale=None,
                chunk_tok=ck,
                zero_sum_renorm=self.zero_sum_renorm,
                use_sr=self.use_sr,
                apply_h16=self.apply_h16,
                direct_grad_accum=False,
                loss_scale=1.0,
                independent_dw_zerosum=self.independent_dw_zerosum,
                fixed_sr_seed=sr_key_used,
                ignore_index_mean=self.allow_ignore_targets,
                residual_w_stage2=self.residual_w_stage2,
            )
        finally:
            self.proxy.active_ctx = None

        gfn = loss.grad_fn
        ctx["grad_fn_name"] = gfn.__class__.__name__ if gfn is not None else None

        # Balanced autograd completion hook on BOTH Arm A and Arm B
        if gfn is not None:
            def _on_bwd_complete(grad_inputs, grad_outputs):
                ctx["bwd_completed"] = True
                if isinstance(grad_inputs, tuple) and len(grad_inputs) >= 2:
                    ctx["dh_delivered"] = (grad_inputs[0] is not None)
                    ctx["dw_delivered"] = (grad_inputs[1] is not None)
                return None

            gfn.register_hook(_on_bwd_complete)

        self.pending_receipts.append(ctx)

        if self.declared_arm == "nvfp4_spike_split":
            if ctx["grad_fn_name"] != "_SpikeSplitNVFP4CEFnBackward" or len(ctx["nvfp4_gemm_events"]) == 0:
                ctx["fallback_code"] = (
                    "UNSUPPORTED_SHAPE_OR_DEVICE_BF16_FALLBACK"
                    if ctx["grad_fn_name"] == "_ExactChunkedBF16CEFnBackward"
                    else f"UNEXPECTED_GRAD_FN:{ctx['grad_fn_name']}"
                )
                raise DispatchContractViolation(
                    ctx["fallback_code"],
                    f"Arm B requested nvfp4_spike_split for N={N},D={D},V={V},chunk={ck} "
                    f"but got grad_fn={ctx['grad_fn_name']} nvfp4_hits={len(ctx['nvfp4_gemm_events'])}",
                    receipt=ctx,
                )
        elif self.declared_arm == "bf16":
            if ctx["grad_fn_name"] != "_ExactChunkedBF16CEFnBackward" or len(ctx["nvfp4_gemm_events"]) > 0:
                ctx["fallback_code"] = f"ARM_A_CONTAMINATION:{ctx['grad_fn_name']}:hits={len(ctx['nvfp4_gemm_events'])}"
                raise DispatchContractViolation(
                    ctx["fallback_code"],
                    f"Arm A requested bf16 but got grad_fn={ctx['grad_fn_name']} nvfp4_hits={len(ctx['nvfp4_gemm_events'])}",
                    receipt=ctx,
                )

        return loss

    def verify_and_finalize_update_receipts(self, expected_micros: int) -> List[dict]:
        """Verify 1-to-1 `(attempt, update, micro, chunk, role)` receipts AFTER backward & CUDA fence."""
        if len(self.proxy.unexpected_calls) > 0:
            raise DispatchContractViolation(
                "UNEXPECTED_EXT_CALL",
                f"Unexpected CUDA ext calls outside microbatch context: {self.proxy.unexpected_calls[:4]}",
            )
        if len(self.pending_receipts) != int(expected_micros):
            raise DispatchContractViolation(
                "MICROBATCH_COUNT_MISMATCH",
                f"Expected {expected_micros} microbatch receipts, got {len(self.pending_receipts)}",
            )

        verified_rows: List[dict] = []
        for idx, ctx in enumerate(self.pending_receipts):
            if not (ctx["bwd_completed"] and ctx["dh_delivered"] and ctx["dw_delivered"]):
                ctx["fallback_code"] = "BACKWARD_INCOMPLETE"
                raise DispatchContractViolation(
                    "BACKWARD_INCOMPLETE",
                    f"micro={idx} bwd={ctx['bwd_completed']} dh={ctx['dh_delivered']} dw={ctx['dw_delivered']}",
                    receipt=ctx,
                )

            exp_keys = set()
            if self.declared_arm == "nvfp4_spike_split" and ctx.get("residual_w_stage2", False):
                for ci, (s, e) in enumerate(ctx["expected_ranges"]):
                    exp_keys.add((ctx["attempt_id"], ctx["attempted_update"], ctx["micro_idx"], ci, s, e, "dH_w0"))
                    exp_keys.add((ctx["attempt_id"], ctx["attempted_update"], ctx["micro_idx"], ci, s, e, "dH_w1"))
                    exp_keys.add((ctx["attempt_id"], ctx["attempted_update"], ctx["micro_idx"], ci, s, e, "dW"))
            else:
                for ci, (s, e) in enumerate(ctx["expected_ranges"]):
                    exp_keys.add((ctx["attempt_id"], ctx["attempted_update"], ctx["micro_idx"], ci, s, e, "dH"))
                    exp_keys.add((ctx["attempt_id"], ctx["attempted_update"], ctx["micro_idx"], ci, s, e, "dW"))

            if self.declared_arm == "nvfp4_spike_split":
                if ctx["grad_fn_name"] != "_SpikeSplitNVFP4CEFnBackward":
                    raise DispatchContractViolation("WRONG_GRAD_FN", f"Expected NVFP4 backward, got {ctx['grad_fn_name']}", ctx)
                events = ctx["nvfp4_gemm_events"]
                act_keys = []
                dw_plans_seen = set()
                dh_plans_seen = set()
                for ev in events:
                    act_keys.append(
                        (
                            ev["attempt_id"],
                            ev["attempted_update"],
                            ev["micro_idx"],
                            ev["chunk_idx"],
                            ev["chunk_start"],
                            ev["chunk_end"],
                            ev["role"],
                        )
                    )
                    if ev["role"] == "dW":
                        dw_plans_seen.add(ev["dw_plan"])
                    elif ev["role"] in ("dH", "dH_w0", "dH_w1"):
                        dh_plans_seen.add(ev["dh_plan"])
                if len(act_keys) != len(set(act_keys)):
                    raise DispatchContractViolation("DUPLICATE_CHUNK_ROLE_RECEIPT", f"Duplicate receipts in micro={idx}", ctx)
                if set(act_keys) != exp_keys:
                    missing = sorted(exp_keys - set(act_keys))
                    extra = sorted(set(act_keys) - exp_keys)
                    raise DispatchContractViolation(
                        "CHUNK_ROLE_MISMATCH",
                        f"micro={idx} missing={missing[:3]} extra={extra[:3]}",
                        ctx,
                    )
                if dw_plans_seen != {self.expected_dw_plan}:
                    raise DispatchContractViolation(
                        "DW_PLAN_DRIFT",
                        f"Expected dw_plan={self.expected_dw_plan}, got {sorted(dw_plans_seen)}",
                        ctx,
                    )
                if self.expected_dh_plan is not None and dh_plans_seen != {self.expected_dh_plan}:
                    raise DispatchContractViolation(
                        "DH_PLAN_DRIFT",
                        f"Expected dh_plan={self.expected_dh_plan}, got {sorted(dh_plans_seen)}",
                        ctx,
                    )
                if ctx["dw_spike_add_calls"] != ctx["expected_chunks"]:
                    raise DispatchContractViolation(
                        "DW_SPIKE_ADD_COUNT_MISMATCH",
                        f"Expected {ctx['expected_chunks']} head_dw_spike_add calls, got {ctx['dw_spike_add_calls']}",
                        ctx,
                    )
                if any(not c["sr_dev_cnt_is_none"] for c in ctx["ce_calls"]):
                    raise DispatchContractViolation("SR_DEV_COUNTER_USED", "Arm B must use isolated fixed_sr_seed", ctx)
                actual_dispatch = "nvfp4_spike_split_res2" if ctx.get("residual_w_stage2", False) else "nvfp4_spike_split"
                actual_dw_plan = next(iter(dw_plans_seen))
                actual_dh_plan = next(iter(dh_plans_seen)) if len(dh_plans_seen) == 1 else ",".join(sorted(dh_plans_seen))
                nvfp4_hits = len(events)
                bf16_hits = 0
                receipt_keys_compact = [[k[3], k[4], k[5], k[6]] for k in sorted(act_keys)]
            else:
                if ctx["grad_fn_name"] != "_ExactChunkedBF16CEFnBackward":
                    raise DispatchContractViolation("WRONG_GRAD_FN", f"Expected BF16 backward, got {ctx['grad_fn_name']}", ctx)
                if len(ctx["nvfp4_gemm_events"]) != 0 or len(ctx["ce_calls"]) != 0 or ctx["dw_spike_add_calls"] != 0:
                    raise DispatchContractViolation("ARM_A_LOWPREC_HIT", "Arm A hit NVFP4 kernels!", ctx)
                actual_dispatch = "bf16_exact_chunked"
                actual_dw_plan = "bf16_matmul_fp32_accum"
                actual_dh_plan = "bf16_matmul"
                nvfp4_hits = 0
                bf16_hits = len(exp_keys)
                receipt_keys_compact = [[k[3], k[4], k[5], k[6]] for k in sorted(exp_keys)]

            ctx["dispatch_verified"] = True
            verified_rows.append(
                {
                    "attempt_id": ctx["attempt_id"],
                    "attempted_update": ctx["attempted_update"],
                    "micro_idx": ctx["micro_idx"],
                    "N": ctx["N"],
                    "D": ctx["D"],
                    "V": ctx["V"],
                    "chunk_tok": ctx["chunk_tok"],
                    "valid_tokens": ctx["valid_tokens"],
                    "sample_digest": ctx["sample_digest"],
                    "forward_dtype": ctx["forward_dtype"],
                    "requested_mode": self.declared_arm,
                    "residual_w_stage2": bool(ctx.get("residual_w_stage2", False)),
                    "actual_dispatch": actual_dispatch,
                    "grad_fn_name": ctx["grad_fn_name"],
                    "expected_chunks": ctx["expected_chunks"],
                    "expected_role_hits": len(exp_keys),
                    "actual_nvfp4_hits": nvfp4_hits,
                    "actual_bf16_hits": bf16_hits,
                    "bwd_completed": True,
                    "dh_delivered": True,
                    "dw_delivered": True,
                    "fenced": True,
                    "dw_plan": actual_dw_plan,
                    "dh_plan": actual_dh_plan,
                    "fallback_code": None,
                    "local_sr_counter": ctx["sr_counter_after"] if self.declared_arm == "nvfp4_spike_split" else None,
                    "cache_version": ctx["cache_version"],
                    "receipt_keys": receipt_keys_compact,
                }
            )
        return verified_rows


def build_qwen3_and_adamw(
    model_dir: str | Path,
    *,
    dev: torch.device,
    declared_arm: str,
    expected_dw_plan: Optional[str],
    expected_dh_plan: Optional[str] = None,
    residual_w_stage2: bool = True,
    chunk_tok: int = 4096,
    seed_pair: int = 20261214,
    peak_lr: float = 5.0e-5,
    weight_decay: float = 0.05,
) -> Tuple[nn.Module, torch.optim.AdamW, PairedQwen3HeadAdapter, dict]:
    from transformers import AutoModelForCausalLM

    # Load clean FP32 master weights so AdamW updates never underflow in BF16!
    model = AutoModelForCausalLM.from_pretrained(
        str(model_dir),
        dtype=torch.float32,
        attn_implementation="sdpa",
    ).to(dev)
    assert model.config.tie_word_embeddings, "Expected tied embeddings"
    assert model.model.embed_tokens.weight is model.lm_head.weight, "Tied weight identity broken after load!"

    # Standard AdamW decay / no-decay parameter groups (identical on Arm A & Arm B)
    decay_p, nodecay_p = [], []
    seen: set[int] = set()
    for name, p in model.named_parameters():
        if not p.requires_grad or id(p) in seen:
            continue
        seen.add(id(p))
        if p.ndim < 2 or "norm" in name or "bias" in name or "embed_tokens" in name or "lm_head" in name:
            nodecay_p.append(p)
        else:
            decay_p.append(p)
    opt = torch.optim.AdamW(
        [
            {"params": decay_p, "weight_decay": weight_decay},
            {"params": nodecay_p, "weight_decay": 0.0},
        ],
        lr=peak_lr,
        betas=(0.9, 0.95),
        eps=1e-8,
        fused=True,
    )
    adapter = PairedQwen3HeadAdapter(
        model,
        declared_arm=declared_arm,
        expected_dw_plan=expected_dw_plan,
        expected_dh_plan=expected_dh_plan,
        residual_w_stage2=residual_w_stage2,
        chunk_tok=chunk_tok,
        seed_pair=seed_pair,
    )
    meta = {
        "hidden_size": int(model.config.hidden_size),
        "vocab_size": int(model.config.vocab_size),
        "num_hidden_layers": int(model.config.num_hidden_layers),
        "tie_word_embeddings": True,
        "decay_param_count": len(decay_p),
        "nodecay_param_count": len(nodecay_p),
        "weight_fingerprint_sha256": model_weight_fingerprint(model),
    }
    return model, opt, adapter, meta


def set_adamw_lr(opt: torch.optim.AdamW, lr: float) -> None:
    for g in opt.param_groups:
        g["lr"] = float(lr)


def capture_full_state(
    model: nn.Module,
    opt: torch.optim.AdamW,
    adapter: PairedQwen3HeadAdapter,
    *,
    successful_updates: int,
    committed_valid_tokens: int,
    cursor_update_idx: int,
    extra: Optional[dict] = None,
) -> dict[str, Any]:
    adam_sd = opt.state_dict()
    adam_sd_cpu = {
        "param_groups": [dict(g) for g in adam_sd["param_groups"]],
        "state": {
            k: {sk: (sv.detach().cpu().clone() if torch.is_tensor(sv) else sv) for sk, sv in v.items()}
            for k, v in adam_sd["state"].items()
        },
    }
    return {
        "fmt": "spike_split_qwen3_full_state_v1",
        "model": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
        "optimizer": adam_sd_cpu,
        "rng": {
            "cpu": torch.get_rng_state().clone(),
            "cuda": torch.cuda.get_rng_state().clone() if torch.cuda.is_available() else None,
        },
        "sr_counter": int(adapter.sr_counter),
        "cache_version": int(adapter.cache_version),
        "successful_updates": int(successful_updates),
        "committed_valid_tokens": int(committed_valid_tokens),
        "cursor_update_idx": int(cursor_update_idx),
        "extra": extra or {},
    }


def restore_full_state(
    state: dict[str, Any],
    model: nn.Module,
    opt: torch.optim.AdamW,
    adapter: PairedQwen3HeadAdapter,
    dev: torch.device,
) -> dict[str, int]:
    model.load_state_dict(state["model"], strict=True)
    assert model.model.embed_tokens.weight is model.lm_head.weight, "Tied weight identity broken after restore!"
    opt.load_state_dict(state["optimizer"])
    torch.set_rng_state(state["rng"]["cpu"].clone())
    if torch.cuda.is_available() and state["rng"]["cuda"] is not None:
        torch.cuda.set_rng_state(state["rng"]["cuda"].clone())
    adapter.sr_counter = int(state["sr_counter"])
    adapter.cache_version = int(state["cache_version"])
    adapter.refresh_caches()
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    return {
        "successful_updates": int(state["successful_updates"]),
        "committed_valid_tokens": int(state["committed_valid_tokens"]),
        "cursor_update_idx": int(state["cursor_update_idx"]),
    }


def verify_post_step_invariants(
    model: nn.Module,
    opt: torch.optim.AdamW,
    adapter: PairedQwen3HeadAdapter,
    *,
    expected_cache_version: int,
    full_finiteness: bool = False,
) -> dict[str, Any]:
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    if model.model.embed_tokens.weight is not model.lm_head.weight:
        raise RuntimeError("POST_STEP_FAIL: tied weight identity broken")
    if adapter.cache_version != expected_cache_version:
        raise RuntimeError(f"POST_STEP_FAIL: stale cache version {adapter.cache_version} != {expected_cache_version}")

    w_live_bf = model.lm_head.weight[:4, :16].detach().to(torch.bfloat16)
    w_cache_bf = adapter.head_cache.w_bf[:4, :16]
    if not torch.equal(w_live_bf, w_cache_bf):
        raise RuntimeError("POST_STEP_FAIL: head_cache.w_bf stale vs model.lm_head.weight")
    if adapter.declared_arm == "nvfp4_spike_split" and adapter.residual_w_stage2:
        hc = adapter.head_cache
        if hc.w_nvfp4_t_res is None or hc.w_nvfp4_sf_t_res is None or hc.gw_res is None:
            raise RuntimeError("POST_STEP_FAIL: missing Stage-1 residual NVFP4 weight cache")
        if not bool(torch.isfinite(hc.gw_res).all().item()):
            raise RuntimeError("POST_STEP_FAIL: non-finite gw_res in residual weight cache")

    nonfinite = []
    if full_finiteness:
        for n, p in model.named_parameters():
            if not torch.isfinite(p.detach()).all():
                nonfinite.append(f"param:{n}")
        for k, st in opt.state.items():
            for sk, sv in st.items():
                if torch.is_tensor(sv) and not torch.isfinite(sv).all():
                    nonfinite.append(f"adam_state:{sk}")
    else:
        for n, t in [
            ("lm_head.weight", model.lm_head.weight),
            ("model.norm.weight", model.model.norm.weight),
            ("layers.0.self_attn.q_proj.weight", model.model.layers[0].self_attn.q_proj.weight),
            ("layers.last.mlp.down_proj.weight", model.model.layers[-1].mlp.down_proj.weight),
        ]:
            if not torch.isfinite(t.detach()).all():
                nonfinite.append(n)
    if nonfinite:
        raise RuntimeError(f"POST_STEP_NONFINITE: {nonfinite[:6]}")

    adam_step_count = 0
    if opt.state:
        first_st = next(iter(opt.state.values()))
        if "step" in first_st:
            adam_step_count = int(first_st["step"].item())

    return {
        "cache_version": adapter.cache_version,
        "tied_ok": True,
        "head_cache_aligned": True,
        "full_finiteness_checked": bool(full_finiteness),
        "adam_step_count": adam_step_count,
        "probes": sample_param_probes(model),
    }
