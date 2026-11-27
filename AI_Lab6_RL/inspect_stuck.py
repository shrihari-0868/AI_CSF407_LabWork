"""Inspect learned two-robot Q-values at the states where greedy rollouts stalled.

With A parked at its goal only B's action matters, so we print max over A's action for each
B action. Upper bound for comparison: from any such state the best achievable return is 9.9.
"""
import os

import torch

from dqn import QNetwork
from two_robot import encode_pair
from warehouse_env import ACTION_NAMES

HERE = os.path.dirname(os.path.abspath(__file__))


def show(tag, state):
    net = QNetwork(50, 25)
    net.load_state_dict(torch.load(os.path.join(HERE, "results", f"dqn_two_{tag}.pt")))
    with torch.no_grad():
        q = net(torch.from_numpy(encode_pair(state)).unsqueeze(0)).squeeze(0).numpy()
    q_B = q.reshape(5, 5).max(axis=0)
    print(f"{tag:>10} {state}:", {ACTION_NAMES[b]: round(float(q_B[b]), 2) for b in range(5)})


if __name__ == "__main__":
    show("seed2_60k", ((2, 4), (1, 0)))   # B one step above its goal: Q*(down) = 9.9
    show("seed7_60k", ((2, 4), (1, 3)))   # where the specified run stalls
    show("seed1_60k", ((2, 4), (1, 3)))   # same state, successful run: Q*(down) ~ 8.20
