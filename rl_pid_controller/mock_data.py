# rl_pid_controller/mock_data.py
# Generate 10000 mock training samples per Section 2.1/2.2/2.3

import json
import random
from .config import (
    ACTIONS, NUM_MOCK_DATA, OSI_SPECIAL_RANGE,
    TRAFFIC_VALUE_RATIO, PRICE_ADJUSTMENT_VALUES,
    STATE_BOUNDS
)
from .reward_calc import calc_reward


def _generate_single_state(prev_state=None):
    """
    Generate a single 7D state per Section 2.1 rules.

    Args:
        prev_state: optional previous state for smooth transition (used for next_state generation)

    Returns:
        7D list or None if generation failed
    """
    try:
        # OSI: 重点覆盖[0.95, 1.05],少量[0.8,0.95)和(1.05,1.2]
        if random.random() < 0.7:
            OSI = random.uniform(OSI_SPECIAL_RANGE[0], OSI_SPECIAL_RANGE[1])
        elif random.random() < 0.5:
            OSI = random.uniform(0.8, OSI_SPECIAL_RANGE[0])
        else:
            OSI = random.uniform(OSI_SPECIAL_RANGE[1], 1.2)

        # 履约缺口: 与当日进度负相关
        day_progress = random.uniform(0.1, 0.9)
        fulfill_gap = random.uniform(0.0, 1.0 - day_progress * 0.5)

        # 当日进度: 均匀分布在[0.1, 0.9]
        # (already set above)

        # 剩余投放时长: 与当日进度负相关
        remaining_min = random.uniform(30.0, 180.0) * (1.0 - day_progress * 0.5)
        remaining_min = max(30.0, min(180.0, remaining_min))

        # 流量价值分位: 按3:4:3比例分布
        rand_val = random.random()
        if rand_val < TRAFFIC_VALUE_RATIO[0]:
            traffic_value = random.uniform(0.0, 0.3)
        elif rand_val < TRAFFIC_VALUE_RATIO[0] + TRAFFIC_VALUE_RATIO[1]:
            traffic_value = random.uniform(0.3, 0.7)
        else:
            traffic_value = random.uniform(0.7, 1.0)

        # 上轮调价幅度: 5个离散值
        price_adj = random.choice(PRICE_ADJUSTMENT_VALUES)

        # 历史竞得率: 均匀分布在[0.4, 0.8]
        win_rate = random.uniform(0.4, 0.8)

        state = [OSI, fulfill_gap, day_progress, remaining_min, traffic_value, price_adj, win_rate]

        # Validate bounds
        for i, (val, (low, high)) in enumerate(zip(state, STATE_BOUNDS)):
            if not (low <= val <= high):
                return None

        return state

    except Exception:
        return None


def _apply_perturbation(state, amplitude=0.05):
    """
    Generate next_state by applying small perturbation to current state (≤5%).

    Args:
        state: 7D list
        amplitude: max perturbation ratio per dimension

    Returns:
        7D list (next_state)
    """
    next_state = []
    for i, val in enumerate(state):
        low, high = STATE_BOUNDS[i]
        range_size = high - low
        perturbation = random.uniform(-amplitude, amplitude) * range_size
        new_val = val + perturbation
        new_val = max(low, min(high, new_val))
        next_state.append(new_val)
    return next_state


def generate_mock_data():
    """
    Generate 10000 mock training samples.

    Returns:
        List of 10000 dicts, each: {"state":7D, "action":K_RL, "reward":float, "next_state":7D}
    """
    data = []
    for _ in range(NUM_MOCK_DATA):
        state = _generate_single_state()
        if state is None:
            continue

        action = random.choice(ACTIONS)
        reward = calc_reward(state, action)
        next_state = _apply_perturbation(state)

        data.append({
            "state": state,
            "action": action,
            "reward": reward,
            "next_state": next_state
        })

        if len(data) >= NUM_MOCK_DATA:
            break

    return data


def save_mock_data(data, filepath="mock_data.json"):
    """
    Save mock data to JSON file.
    """
    with open(filepath, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False)


def load_mock_data(filepath="mock_data.json"):
    """
    Load mock data from JSON file.
    """
    with open(filepath, "r", encoding="utf-8") as f:
        return json.load(f)
