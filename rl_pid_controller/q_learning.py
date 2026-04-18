# rl_pid_controller/q_learning.py
# Q-Learning training per Sections 2.2/2.3/3

import random
import pickle
import copy
from .config import (
    ACTIONS, ACTION_INDEX, ALPHA, GAMMA,
    TRAIN_EPOCHS, MAX_EPOCHS, CONVERGENCE_DELTA, CONVERGENCE_ROUNDS,
    NUM_BINS
)
from .state_discrete import discretize


class Q_Learning:
    def __init__(self):
        """Initialize Q-table as dict: {state_idx: [Q0,Q1,Q2,Q3,Q4]}"""
        self.q_table = {}  # state_idx -> list of 5 Q-values (one per action)
        self.is_trained = False

    def _ensure_state(self, state_idx):
        """Ensure Q-table entry exists for state_idx."""
        if state_idx not in self.q_table:
            self.q_table[state_idx] = [0.0] * len(ACTIONS)

    def train(self, data):
        """
        Train Q-table using mock data.

        Args:
            data: list of dicts {state, action, reward, next_state}

        Returns:
            (converged: bool, epochs_run: int)
        """
        # Discretize all states upfront
        discrete_data = []
        for item in data:
            s_idx = discretize(item["state"])
            next_s_idx = discretize(item["next_state"])
            a_idx = ACTION_INDEX[item["action"]]
            r = item["reward"]
            discrete_data.append((s_idx, next_s_idx, a_idx, r))

        prev_q_table = None
        convergence_count = 0

        for epoch in range(1, MAX_EPOCHS + 1):
            total_q = 0.0
            q_updates = 0
            max_change = 0.0

            # Shuffle data each epoch
            batch = discrete_data[:]
            random.shuffle(batch)

            for s_idx, next_s_idx, a_idx, r in batch:
                self._ensure_state(s_idx)
                self._ensure_state(next_s_idx)

                # Get current Q and max next Q
                current_q = self.q_table[s_idx][a_idx]
                max_next_q = max(self.q_table[next_s_idx])

                # Q-Learning update: Q(s,a) = Q(s,a) + α[r + γ*max Q(s',a') - Q(s,a)]
                new_q = current_q + ALPHA * (r + GAMMA * max_next_q - current_q)

                change = abs(new_q - current_q)
                max_change = max(max_change, change)

                self.q_table[s_idx][a_idx] = new_q
                total_q += new_q
                q_updates += 1

            mean_q = total_q / max(q_updates, 1)

            # Check convergence: max change <= threshold
            if epoch <= TRAIN_EPOCHS:
                print(f"  Epoch {epoch}: mean_Q={mean_q:.6f}, max_change={max_change:.6f}")

            # Check convergence over consecutive rounds
            if prev_q_table is not None:
                max_delta = 0.0
                all_keys = set(self.q_table.keys()) | set(prev_q_table.keys())
                for key in all_keys:
                    curr = self.q_table.get(key, [0.0]*len(ACTIONS))
                    prev = prev_q_table.get(key, [0.0]*len(ACTIONS))
                    for i in range(len(ACTIONS)):
                        max_delta = max(max_delta, abs(curr[i] - prev[i]))
                if max_delta <= CONVERGENCE_DELTA:
                    convergence_count += 1
                else:
                    convergence_count = 0

                if convergence_count >= CONVERGENCE_ROUNDS:
                    print(f"  => Converged after {epoch} epochs (delta={max_delta:.6f} <= {CONVERGENCE_DELTA})")
                    self.is_trained = True
                    return True, epoch

            prev_q_table = copy.deepcopy(self.q_table)

        print(f"  => Training stopped after {MAX_EPOCHS} epochs, did not converge")
        self.is_trained = True
        return False, MAX_EPOCHS

    def predict(self, state):
        """
        Predict optimal K_RL for given state.

        Args:
            state: 7D continuous list

        Returns:
            (K_RL value, Q_value)
        """
        s_idx = discretize(state)
        self._ensure_state(s_idx)
        q_values = self.q_table[s_idx]
        best_idx = max(range(len(q_values)), key=lambda i: q_values[i])
        return ACTIONS[best_idx], q_values[best_idx]

    def save(self, filepath="q_table.pkl"):
        """Save Q-table to pickle file."""
        with open(filepath, "wb") as f:
            pickle.dump(self.q_table, f)

    def load(self, filepath="q_table.pkl"):
        """Load Q-table from pickle file."""
        with open(filepath, "rb") as f:
            self.q_table = pickle.load(f)
        self.is_trained = True
