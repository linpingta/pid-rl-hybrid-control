# rl_pid_controller/state_discrete.py
# Discretize 7D continuous state into 5^7 discrete buckets

import numpy as np
from .config import STATE_BOUNDS, NUM_BINS


def discretize(state):
    """
    Convert 7D continuous state to discrete bucket index.

    Args:
        state: 7D list [OSI,履约缺口,当日进度,剩余投放时长,流量价值分位,上轮调价幅度,历史竞得率]

    Returns:
        Integer bucket index in [0, 5^7 - 1]
    """
    bins = []
    for i, val in enumerate(state):
        low, high = STATE_BOUNDS[i]
        # Clamp value to bounds
        val = max(low, min(high, val))
        # Digitize: 0 -> bin 0, high -> bin NUM_BINS-1
        bin_idx = int((val - low) / (high - low) * NUM_BINS)
        bin_idx = max(0, min(NUM_BINS - 1, bin_idx))
        bins.append(bin_idx)

    # Encode as single index: idx = b0 + b1*5 + b2*5² + ... + b6*5⁶
    idx = 0
    for b in bins:
        idx = idx * NUM_BINS + b

    return idx


def state_to_bins(state):
    """
    Return the bin indices (for debugging/display).

    Args:
        state: 7D list

    Returns:
        List of 7 bin indices
    """
    bins = []
    for i, val in enumerate(state):
        low, high = STATE_BOUNDS[i]
        val = max(low, min(high, val))
        bin_idx = int((val - low) / (high - low) * NUM_BINS)
        bin_idx = max(0, min(NUM_BINS - 1, bin_idx))
        bins.append(bin_idx)
    return bins
