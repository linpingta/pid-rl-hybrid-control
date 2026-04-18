# rl_pid_controller/config.py
# Fixed parameters per design doc

# Action space: 5 discrete K_RL values
ACTIONS = [0.8, 0.9, 1.0, 1.1, 1.2]
ACTION_INDEX = {v: i for i, v in enumerate(ACTIONS)}

# Reward weights (fixed, not to be modified)
W_OSI = 0.6
W_BUDGET = 0.2
W_PRICE = 0.1
W_ECPM = 0.1

# Q-Learning hyperparams
ALPHA = 0.1
GAMMA = 0.9

# State space bounds and discretization buckets per dimension
# Each dimension is split into 5 equal-width bins
STATE_BOUNDS = [
    (0.8, 1.2),    # 0: OSI [0.8, 1.2]
    (0.0, 1.0),    # 1: 履约缺口 [0, 1.0]
    (0.0, 1.0),    # 2: 当日进度 [0, 1.0]
    (30.0, 180.0), # 3: 剩余投放时长 [30, 180]
    (0.0, 1.0),    # 4: 流量价值分位 [0, 1.0]
    (-0.2, 0.2),   # 5: 上轮调价幅度 [-0.2, 0.2]
    (0.4, 0.8),    # 6: 历史竞得率 [0.4, 0.8]
]
NUM_BINS = 5  # each dimension → 5 discrete buckets
NUM_DISCRETE_STATES = NUM_BINS ** len(STATE_BOUNDS)  # 5^7 = 78125

# Training params
NUM_MOCK_DATA = 10000
TRAIN_EPOCHS = 10
MAX_EPOCHS = 15
CONVERGENCE_DELTA = 0.001
CONVERGENCE_ROUNDS = 2

# State generation params for mock data
OSI_SPECIAL_RANGE = (0.95, 1.05)  #重点覆盖区间
TRAFFIC_VALUE_RATIO = [0.3, 0.4, 0.3]  # 低:中:高 = 3:4:3
PRICE_ADJUSTMENT_VALUES = [-0.2, -0.1, 0.0, 0.1, 0.2]  # 对应动作空间
