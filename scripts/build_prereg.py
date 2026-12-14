#!/usr/bin/env python3
"""
Builds and locks the zero-null `prereg/` manifest & sealed blind arm mapping for
`NS-Tau-P415-G4-v0.3-Public-Qwen3` AFTER P0/P1 on G4 #1 and BEFORE R0 sign-off!
"""
from __future__ import annotations

import argparse
import hashlib
import json
import secrets
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from spike_split_lmhead import adapter as ad


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pair-id", default="qwen3_06b_pair_002_res2_single_g4_seed20261214")
    ap.add_argument("--seed-pair", type=int, default=20261214)
    ap.add_argument("--cutoff-utc", default="2026-12-15T12:00:00Z")
    ap.add_argument("--private-dir", default=str(REPO_ROOT.parent / "p415_private_owner_only"))
    args = ap.parse_args()

    prereg = REPO_ROOT / "prereg"
    priv = Path(args.private_dir)
    prereg.mkdir(parents=True, exist_ok=True)
    priv.mkdir(parents=True, exist_ok=True)

    probe1 = json.loads((REPO_ROOT / "hardware" / "g4_1_p0_probe.json").read_text(encoding="utf-8"))
    probes = [probe1]
    p2_path = REPO_ROOT / "hardware" / "g4_2_p0_probe.json"
    if p2_path.exists():
        probes.append(json.loads(p2_path.read_text(encoding="utf-8")))

    ds_mani = json.loads((REPO_ROOT / "hardware" / "dataset_manifest.json").read_text(encoding="utf-8"))
    aa_ver = json.loads((REPO_ROOT / "hardware" / "aa_verify.json").read_text(encoding="utf-8"))

    # 1. Protocol SHA
    proto_p = prereg / "protocol.md"
    proto_sha = ad.sha256_file(proto_p)

    # 2. Locked 488-update numeric LR schedule
    sched = ad.build_locked_lr_schedule(
        total_updates=488,
        peak_lr=5.0e-5,
        min_lr=1.0e-5,
        warmup_updates=16,
        weight_decay=0.05,
        grad_clip_norm=1.0,
    )
    sched_p = prereg / "lr_schedule_488.json"
    sched_p.write_text(json.dumps(sched, indent=2) + "\n", encoding="utf-8")
    sched_file_sha = ad.sha256_file(sched_p)

    # 3. Thresholds
    thresholds = {
        "protocol": "NS-Tau-P415-G4-v0.4-Public-Qwen3-Res2",
        "primary_metric": "nats_per_token",
        "domain_weights": {"en_wiki": 0.2, "en_web": 0.2, "code": 0.2, "math": 0.2, "zh": 0.2},
        "milestones_successful_updates": {"0M": 0, "8M": 61, "16M": 122, "32M": 244, "64M": 488},
        "milestones_valid_tokens": {
            "0M": 0,
            "8M": 61 * 131072,
            "16M": 122 * 131072,
            "32M": 244 * 131072,
            "64M": 488 * 131072,
        },
        "p1_operator_gates": {
            "ce_abs_err_formula": "2e-4 * max(1.0, abs(ref))",
            "dH_rel_l2_max_per_regular_batch": 0.05,
            "dH_cos_min_per_regular_batch": 0.995,
            "dW_rel_l2_max_per_regular_batch": 0.05,
            "dW_cos_min_per_regular_batch": 0.995,
            "coherent_dh_bias_ratio_max_per_regular_batch": 0.08,
            "coherent_dh_bias_must_not_exceed_arm_a": True,
            "w_stage2_residual_rel_l2_max": 0.015,
            "u1_full_trunk_grad_norm_rel_diff_max": 0.02,
            "u1_global_596m_grad_cos_min": 0.98,
            "u1_min_significant_layer_cos_ge_0.1pct_max_norm": 0.90,
            "prestage_zerosum_max_rel_residual": 1e-4,
            "negative_dispatch_must_reject": True,
            "aa_save_reload_loss_tol": 5e-4,
            "aa_save_reload_gn_tol": 5e-3,
        },
        "paired_quality_gates_nats_per_token": {
            "endpoint_64m_conditional_closeness_mean_b_minus_a_max": 0.014,
            "endpoint_64m_conditional_closeness_max_domain_b_minus_a": 0.056,
            "quality_stop_two_consecutive_mean_delta_gt": 0.042,
            "quality_stop_single_domain_delta_gt": 0.14,
            "arm_a_vs_c0_sanity_two_consecutive_mean_gt": 0.042,
            "arm_a_vs_c0_sanity_single_domain_gt": 0.14,
        },
        "same_card_timing_gate": {
            "min_blocks_per_card": 5,
            "pattern": "odd=ABBA, even=BAAB",
            "usable_speed_p50_ratio_b_over_a_min": 1.05,
            "usable_speed_min_blocks_gt_1_per_card": 4,
        },
        "hard_stop_rules": [
            "any_nan_or_inf_loss_or_grad_or_param",
            "any_b_training_fallback_or_wrong_dw_plan",
            "any_missing_duplicate_or_wrong_role_dispatch_receipt",
            "any_stale_cache_or_broken_tied_weight",
            "any_arm_data_or_update_or_lr_drift",
        ],
    }
    thr_p = prereg / "thresholds.json"
    thr_p.write_text(json.dumps(thresholds, indent=2) + "\n", encoding="utf-8")
    thr_sha = ad.sha256_file(thr_p)

    # 4. Shards & Hardware manifests
    sm_p = prereg / "shards_manifest.json"
    sm_obj = {
        "train": ds_mani["train"],
        "heldout_domains_order": ["en_wiki", "en_web", "code", "math", "zh"],
        "heldout_domains": ds_mani["heldout_domains"],
        "sampler_plan_sha256": aa_ver["sampler_plan_sha256"],
    }
    sm_p.write_text(json.dumps(sm_obj, indent=2) + "\n", encoding="utf-8")
    sm_sha = ad.sha256_file(sm_p)

    h_ho = hashlib.sha256()
    for dom in ["en_wiki", "en_web", "code", "math", "zh"]:
        h_ho.update(f"{dom}:{ds_mani['heldout_domains'][dom]['sha256']}\n".encode("utf-8"))
    heldout_sha = h_ho.hexdigest()

    hw_obj = {
        "cards": [
            {
                "pseudonym": p.get("device_pseudonym", f"g4_card_{i+1}"),
                "device_name": p["device_name"],
                "device_capability": p["device_capability"],
                "total_memory_bytes": p["total_memory_bytes"],
                "multi_processor_count": p["multi_processor_count"],
                "torch_version": p["torch_version"],
                "torch_cuda_version": p["torch_cuda_version"],
                "cublaslt_version": p["cublaslt_version"],
                "transformers_version": p["transformers_version"],
                "datasets_version": p["datasets_version"],
                "standalone_ext_so_sha256": p["standalone_ext"]["so_sha256"],
                "dw_epilogue_main_4096": p["nvfp4_plans"]["dw_epilogue_main_4096"],
                "dh_epilogue_main_4096": p["nvfp4_plans"].get("dh_epilogue_main_4096", aa_ver.get("expected_dh_plan", "native_fp32")),
            }
            for i, p in enumerate(probes)
        ]
    }
    hw_p = prereg / "hardware_manifest.json"
    hw_p.write_text(json.dumps(hw_obj, indent=2) + "\n", encoding="utf-8")
    hw_sha = ad.sha256_file(hw_p)

    # 5. Sealed blind arm mapping (stored OUTSIDE repo in private_owner_only!)
    map_p = priv / "arm_mapping_sealed_qwen3_v04.json"
    if map_p.exists():
        map_bytes = map_p.read_bytes()
    else:
        flip = secrets.randbits(1)
        map_obj = {
            "protocol": "NS-Tau-P415-G4-v0.4-Public-Qwen3-Res2",
            "pair_id": args.pair_id,
            "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "nonce_hex": secrets.token_hex(32),
            "X": {
                "arm_letter": "A" if flip == 0 else "B",
                "declared_arm": "bf16" if flip == 0 else "nvfp4_spike_split",
                "assigned_card_pseudonym": "g4_card_1",
                "execution_order": 1,
            },
            "Y": {
                "arm_letter": "B" if flip == 0 else "A",
                "declared_arm": "nvfp4_spike_split" if flip == 0 else "bf16",
                "assigned_card_pseudonym": "g4_card_1",
                "execution_order": 2,
            },
        }
        map_bytes = (json.dumps(map_obj, indent=2, sort_keys=True) + "\n").encode("utf-8")
        map_p.write_bytes(map_bytes)
    arm_commit_sha = hashlib.sha256(map_bytes).hexdigest()

    # 6. Hash all repo source files
    src_hashes = {}
    for rel in [
        "csrc/spike_split_nvfp4.cuh",
        "csrc/launch.h",
        "csrc/launch.cu",
        "csrc/bindings.cpp",
        "spike_split_lmhead/__init__.py",
        "spike_split_lmhead/ops.py",
        "spike_split_lmhead/adapter.py",
        "scripts/prepare_public_data.py",
        "scripts/run_p1_gates.py",
        "scripts/run_timing_abba.py",
        "scripts/run_paired_train.py",
        "scripts/run_eval_bf16.py",
        "scripts/verify_synthetic.py",
    ]:
        src_hashes[rel] = ad.sha256_file(REPO_ROOT / rel)

    m_info = probe1["model"]
    dw_epilogue = probe1["nvfp4_plans"]["dw_epilogue_main_4096"]
    dh_epilogue = probe1["nvfp4_plans"].get("dh_epilogue_main_4096", aa_ver.get("expected_dh_plan", "native_fp32"))

    manifest = {
        "protocol": "NS-Tau-P415-G4-v0.4-Public-Qwen3-Res2",
        "supersedes_negative_pilot": "studies/v031_1stage_pilot_negative",
        "pair_id": args.pair_id,
        "state_mode": "weight_restart_fresh_opt",
        "cutoff_utc": args.cutoff_utc,
        "registered_protocol_sha256": proto_sha,
        "arm_mapping_commit_sha256": arm_commit_sha,
        "c0": {
            "public_hf_repo": m_info["repo_id"],
            "public_hf_revision": m_info["revision"],
            "weight_sha256": m_info["weight_fingerprint_sha256"],
            "full_state_sha256": "N/A_weight_restart_fresh_opt_public_base_checkpoint",
            "spec_sha256": m_info["config_sha256"],
        },
        "sources": {
            "source_files_sha256": src_hashes,
            "adapter_sha256": src_hashes["spike_split_lmhead/adapter.py"],
            "evaluator_sha256": src_hashes["scripts/run_eval_bf16.py"],
            "kernel_binary_sha256": probe1["standalone_ext"]["so_sha256"],
        },
        "data": {
            "shards_manifest_sha256": sm_sha,
            "sampler_plan_sha256": aa_ver["sampler_plan_sha256"],
            "heldout_sha256": heldout_sha,
            "tokenizer_sha256": m_info["tokenizer_sha256"],
        },
        "execution": {
            "images": [f"blackwell-g4-torch{probe1['torch_version']}-cu{probe1['torch_cuda_version']}-tf{probe1['transformers_version']}"],
            "hardware_manifest_sha256": hw_sha,
            "N": 16384,
            "D": m_info["hidden_size"],
            "V": m_info["vocab_size"],
            "chunk": 4096,
            "GA": 8,
            "micro_batch": 8,
            "seq_len": 2048,
            "valid_tokens_per_update": 131072,
            "target_updates": 488,
            "target_valid_tokens": 488 * 131072,
            "seed_pair": args.seed_pair,
        },
        "policy": {
            "schedule_sha256": sched_file_sha,
            "schedule_content_sha256": sched["schedule_sha256"],
            "thresholds_sha256": thr_sha,
            "primary_metric": "nats_per_token",
            "dw_epilogue": dw_epilogue,
            "dh_epilogue": dh_epilogue,
            "max_new_valid_tokens": 64000000,
            "max_minutes_per_arm": 60.0,
            "arm_b_fixed_flags": {
                "zero_sum_renorm": True,
                "independent_dw_zerosum": True,
                "use_sr": True,
                "apply_h16": False,
                "residual_w_stage2": True,
                "direct_grad_accum": False,
            },
            "expected_arm_b_roles_per_chunk": ["dH_w0", "dH_w1", "dW"],
            "expected_arm_a_roles_per_chunk": ["dH", "dW"],
        },
        "signoff": {
            "operator": "antigravity-executor",
            "independent_reviewer": "gemini-4-neon (reasoning_effort=medium)",
            "locked_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "r0_status": "PENDING_R0_REVIEW",
        },
    }
    mani_p = prereg / "manifest.json"
    mani_p.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    prereg_files = [
        "prereg/manifest.json",
        "prereg/protocol.md",
        "prereg/thresholds.json",
        "prereg/lr_schedule_488.json",
        "prereg/shards_manifest.json",
        "prereg/hardware_manifest.json",
    ]
    (prereg / "prereg_SHA256SUMS.txt").write_text(
        "\n".join(f"{ad.sha256_file(REPO_ROOT / rel)}  {rel}" for rel in prereg_files) + "\n",
        encoding="utf-8",
    )
    print("[PREREG_LOCKED] manifest_sha=", ad.sha256_file(mani_p), "dw_epilogue=", dw_epilogue, "commit_sha=", arm_commit_sha[:16], flush=True)


if __name__ == "__main__":
    main()
