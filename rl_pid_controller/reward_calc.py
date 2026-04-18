# rl_pid_controller/reward_calc.py
# Reward calculation per Section 2.3

import numpy as np
from .config import W_OSI, W_BUDGET, W_PRICE, W_ECPM


def calc_reward(state, action):
    """
    Calculate total reward for given state and action.

    Args:
        state: 7D list [OSI,履约缺口,当日进度,剩余投放时长,流量价值分位,上轮调价幅度,历史竞得率]
        action: K_RL value (0.8~1.2)

    Returns:
        Total reward r, clipped to [-1, 1]
    """
    try:
        OSI, fulfill_gap, day_progress, remaining_min, traffic_value, price_adj, win_rate = state

        # r_OSI: 取值范围[0,1], r_OSI = 1.0 - |OSI - 1.0|
        r_osi = 1.0 - abs(OSI - 1.0)
        r_osi = max(0.0, min(1.0, r_osi))

        # r_budget: 硬约束分项,取值范围[-1,1]
        # 若当日进度 <= 剩余时长/当日总时长(按1440分钟计算),则r_budget=1.0
        # 若进度超出,则 r_budget = -(进度超出比例×10),最低为-1.0
        day_total_min = 1440.0
        expected_progress = remaining_min / day_total_min
        if day_progress <= expected_progress:
            r_budget = 1.0
        else:
            exceed_ratio = (day_progress - expected_progress) / (1.0 - expected_progress)
            r_budget = -(exceed_ratio * 10)
            r_budget = max(-1.0, r_budget)

        # r_price: 约束分项,取值范围[0,1]
        # 若上轮调价幅度的绝对值<=0.1,则r_price=1.0;若绝对值=0.2,则r_price=0.5
        abs_price_adj = abs(price_adj)
        if abs_price_adj <= 0.1:
            r_price = 1.0
        elif abs_price_adj == 0.2:
            r_price = 0.5
        else:
            # linear interpolation between 0.1->1.0 and 0.2->0.5
            r_price = 1.0 - (abs_price_adj - 0.1) / 0.1 * 0.5
            r_price = max(0.0, min(1.0, r_price))

        # r_ecpm: 收益分项,取值范围[0,1], r_ecpm = 历史竞得率 × 流量价值分位
        r_ecpm = win_rate * traffic_value
        r_ecpm = max(0.0, min(1.0, r_ecpm))

        # 总奖励r = 加权和
        r = W_OSI * r_osi + W_BUDGET * r_budget + W_PRICE * r_price + W_ECPM * r_ecpm

        # 裁剪到[-1, 1]
        r = max(-1.0, min(1.0, r))
        return r

    except Exception as e:
        print(f"[reward_calc] Exception: {e}, state={state}, action={action}")
        return -1.0
