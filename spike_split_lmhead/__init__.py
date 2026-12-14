"""Standalone Blackwell sm_120a NVFP4 Row-Absorbed Spike-Split LM-Head."""
from .ops import (
    LMHeadWeightCache,
    compute_universal_lm_head_ce,
    get_spike_split_ext,
)

__all__ = [
    "LMHeadWeightCache",
    "compute_universal_lm_head_ce",
    "get_spike_split_ext",
]
