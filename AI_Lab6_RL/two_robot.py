"""Part III: one DQN controller for two robots (50 inputs -> 25 joint-action Q-values).

Reuses the DQN learning code from dqn.py unchanged; only the input/output sizes and the
environment change. No path planner or collision filter is used: the greedy policy is
evaluated on exactly the joint actions it chooses.

Usage: python two_robot.py [seed] [total_steps]
"""
import json
import os
import sys

import numpy as np
import torch

from dqn import greedy_net_action, one_hot, train_dqn
from warehouse_env import (ACTION_NAMES, GOAL_A, GOAL_B, N_CELLS, N_JOINT_ACTIONS,
                           TwoRobotEnv, decode_joint, rollout)
import plotting

HERE = os.path.dirname(os.path.abspath(__file__))


def encode_pair(state):
    """Concatenate two length-25 one-hot vectors -> 50 inputs (A first, then B)."""
    p_A, p_B = state
    return np.concatenate([one_hot(p_A), one_hot(p_B)])


def print_joint_table(res):
    lines = [f"{'t':>3} | {'A pos':>7} | {'B pos':>7} | {'A action':>8} | {'B action':>8} | reward"]
    for t, (pA, pB) in enumerate(res["path"]):
        if t == 0:
            lines.append(f"{t:>3} | {str(pA):>7} | {str(pB):>7} | {'-':>8} | {'-':>8} |")
        else:
            aA, aB = decode_joint(res["actions"][t - 1])
            lines.append(f"{t:>3} | {str(pA):>7} | {str(pB):>7} | {ACTION_NAMES[aA]:>8} | "
                         f"{ACTION_NAMES[aB]:>8} | {res['rewards'][t - 1]:+.1f}")
    return "\n".join(lines)


def summarize(res):
    return {k: res[k] for k in ("success", "collision", "timeout", "steps", "invalid_moves", "return")}


def run(seed=7, total_steps=60_000):
    tag = f"seed{seed}_{total_steps // 1000}k"
    print(f"Training two-robot DQN ({total_steps} steps, seed {seed})")
    net, log = train_dqn(TwoRobotEnv(), encode_pair, 2 * N_CELLS, N_JOINT_ACTIONS,
                         total_steps=total_steps, seed=seed)
    torch.save(net.state_dict(), os.path.join(HERE, "results", f"dqn_two_{tag}.pt"))
    plotting.training_curves(log, f"DQN, two robots (seed {seed}, {total_steps:,} env steps)",
                             os.path.join(HERE, "figures", f"dqn_two_training_{tag}.png"),
                             window=100, x_label="episode")

    policy = lambda s: greedy_net_action(net, encode_pair(s))
    out = {"seed": seed, "total_steps": total_steps, "episodes": len(log["returns"]),
           "optimizer_updates": log["n_updates"],
           "train_success_last100": float(np.mean(log["success"][-100:])),
           "train_collision_last100": float(np.mean(log["collision"][-100:])),
           "train_timeout_last100": float(np.mean(log["timeout"][-100:])),
           "first_success_episode": int(np.argmax(log["success"])) if any(log["success"]) else None}

    for name, start in (("default", None), ("A00_B44", ((0, 0), (4, 4)))):
        res = rollout(TwoRobotEnv(), policy, start)
        table = print_joint_table(res)
        print(f"\nGreedy joint rollout [{name}] -> {summarize(res)}\n{table}")
        out[f"greedy_{name}"] = summarize(res)
        out[f"greedy_{name}_table"] = table
        pA = [p[0] for p in res["path"]]
        pB = [p[1] for p in res["path"]]
        plotting.grid_trajectory([pA, pB], ["A", "B"],
                                 f"Two-robot greedy rollout [{name}], seed {seed}",
                                 os.path.join(HERE, "figures", f"dqn_two_route_{name}_{tag}.png"),
                                 goals=[GOAL_A, GOAL_B])
        plotting.joint_trajectory_frames(res["path"], f"Joint steps [{name}], seed {seed}",
                                         os.path.join(HERE, "figures", f"dqn_two_frames_{name}_{tag}.png"))
    with open(os.path.join(HERE, "results", f"dqn_two_results_{tag}.json"), "w") as f:
        json.dump(out, f, indent=2, default=str)
    return out


if __name__ == "__main__":
    seed = int(sys.argv[1]) if len(sys.argv) > 1 else 7
    steps = int(sys.argv[2]) if len(sys.argv) > 2 else 60_000
    run(seed, steps)
