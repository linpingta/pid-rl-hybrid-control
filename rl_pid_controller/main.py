# rl_pid_controller/main.py
# Full pipeline: generate data -> train -> validate -> infer

import random
from .config import NUM_MOCK_DATA
from .mock_data import generate_mock_data, save_mock_data, load_mock_data
from .q_learning import Q_Learning
from .state_discrete import state_to_bins
from .reward_calc import calc_reward


def validate(q_learning, data, sample_size=100):
    """
    Random sample 100 states, verify model reward > random action average reward.
    """
    sample = random.sample(data, min(sample_size, len(data)))

    model_wins = 0
    total = len(sample)

    for item in sample:
        state = item["state"]
        actual_reward = item["reward"]
        action = item["action"]

        best_action, _ = q_learning.predict(state)

        # Compute reward for best action
        best_reward = calc_reward(state, best_action)

        # Compute average reward for random action
        random_reward = calc_reward(state, action)

        if best_reward > random_reward:
            model_wins += 1

    win_rate = model_wins / total if total > 0 else 0
    print(f"\nValidation: model better than random in {model_wins}/{total} cases ({win_rate*100:.1f}%)")
    return win_rate


def main():
    print("=" * 60)
    print("PID+RL Hybrid Control - RL Training Pipeline")
    print("=" * 60)

    # Step 1: Generate mock data
    print("\n[Step 1] Generating mock data...")
    data = generate_mock_data()
    save_mock_data(data, "mock_data.json")
    print(f"  Generated {len(data)} samples, saved to mock_data.json")

    # Step 2: Initialize Q-Learning
    print("\n[Step 2] Initializing Q-Learning...")
    ql = Q_Learning()
    print(f"  Q-table empty, ready for training")

    # Step 3: Train
    print("\n[Step 3] Training Q-Learning...")
    converged, epochs_run = ql.train(data)
    if converged:
        print(f"Training complete, Q-table converged after {epochs_run} epochs")
    else:
        print(f"Training complete, Q-table did NOT converge after {epochs_run} epochs")

    # Step 4: Validate
    print("\n[Step 4] Validating model...")
    win_rate = validate(ql, data, sample_size=100)

    # Step 5: Inference examples
    print("\n[Step 5] Inference examples (10 random states)...")
    sample_states = random.sample(data, min(10, len(data)))
    print(f"{'State Bins':<50} {'K_RL':<8} {'Q-value':<10}")
    print("-" * 70)
    for item in sample_states:
        state = item["state"]
        bins = state_to_bins(state)
        best_krl, q_val = ql.predict(state)
        bins_str = str(bins)
        print(f"  {bins_str:<48} {best_krl:<8.2f} {q_val:<10.4f}")

    # Step 6: Save Q-table
    print("\n[Step 6] Saving Q-table...")
    ql.save("q_table.pkl")
    print(f"  Q-table saved to q_table.pkl (states: {len(ql.q_table)})")

    print("\n" + "=" * 60)
    print("Pipeline complete")
    print("=" * 60)


if __name__ == "__main__":
    main()
