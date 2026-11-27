"""Part II: DQN (PyTorch) for the single-robot warehouse.

The learning code (QNetwork, ReplayBuffer, td_targets, dqn_loss, train_dqn) is generic
in the input size and number of actions so that Part III reuses it unchanged.
"""
import copy
import json
import os
import random

import numpy as np
import torch
import torch.nn as nn

from warehouse_env import (GAMMA, N_ACTIONS, N_CELLS, START, WarehouseEnv,
                           cell_index, rollout)
import plotting

HERE = os.path.dirname(os.path.abspath(__file__))


# ---------------------------------------------------------------- state input
def one_hot(pos):
    """Length-25 one-hot vector with a 1 at 5r + c."""
    v = np.zeros(N_CELLS, dtype=np.float32)
    v[cell_index(pos)] = 1.0
    return v


# -------------------------------------------------------------------- network
class QNetwork(nn.Module):
    """in_dim -> 64 ReLU -> 64 ReLU -> n_actions LINEAR outputs (Q-values, no softmax)."""

    def __init__(self, in_dim=N_CELLS, n_actions=N_ACTIONS, hidden=64):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(in_dim, hidden), nn.ReLU(),
                                 nn.Linear(hidden, hidden), nn.ReLU(),
                                 nn.Linear(hidden, n_actions))

    def forward(self, x):
        return self.net(x)


# -------------------------------------------------------------- replay buffer
class ReplayBuffer:
    """Circular buffer of (s, a, r, s', d) where d = 1 ONLY for true termination."""

    def __init__(self, capacity, obs_dim):
        self.capacity = capacity
        self.s = np.zeros((capacity, obs_dim), dtype=np.float32)
        self.a = np.zeros(capacity, dtype=np.int64)
        self.r = np.zeros(capacity, dtype=np.float32)
        self.s2 = np.zeros((capacity, obs_dim), dtype=np.float32)
        self.d = np.zeros(capacity, dtype=np.float32)
        self.ptr, self.size = 0, 0

    def add(self, s, a, r, s2, terminated):
        i = self.ptr
        self.s[i], self.a[i], self.r[i], self.s2[i], self.d[i] = s, a, r, s2, float(terminated)
        self.ptr = (self.ptr + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, batch_size, rng):
        idx = rng.integers(0, self.size, size=batch_size)          # uniform random batch
        return (torch.from_numpy(self.s[idx]), torch.from_numpy(self.a[idx]),
                torch.from_numpy(self.r[idx]), torch.from_numpy(self.s2[idx]),
                torch.from_numpy(self.d[idx]))

    def __len__(self):
        return self.size


# ------------------------------------------------------------- TD target/loss
def td_targets(target_net, r, s2, d, gamma=GAMMA):
    """y_i = r_i + gamma (1 - d_i) max_a' Q_target(s'_i, a'). Detached (no_grad)."""
    with torch.no_grad():
        next_max = target_net(s2).max(dim=1).values
        return r + gamma * (1.0 - d) * next_max


def dqn_loss(online, target_net, batch, gamma=GAMMA):
    s, a, r, s2, d = batch
    q_all = online(s)                                         # (B, n_actions)
    q_sa = q_all.gather(1, a.unsqueeze(1)).squeeze(1)         # <-- recorded action selected HERE
    y = td_targets(target_net, r, s2, d, gamma)
    loss = ((q_sa - y) ** 2).mean()                           # mean squared TD error
    return loss, q_sa, y


# ------------------------------------------------------------------- training
def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def greedy_net_action(net, x):
    with torch.no_grad():
        return int(net(torch.from_numpy(x).unsqueeze(0)).argmax(dim=1).item())  # fixed tie-break


def train_dqn(env, encode, in_dim, n_actions, total_steps=12_000, seed=7,
              buffer_capacity=20_000, batch_size=64, learning_starts=500, train_freq=4,
              target_update=250, lr=1e-3, gamma=GAMMA, eps_start=1.0, eps_end=0.05,
              eps_fraction=0.8, verbose=True):
    seed_everything(seed)
    rng = np.random.default_rng(seed)
    online = QNetwork(in_dim, n_actions)
    target = copy.deepcopy(online)                            # target initialised from online
    target.load_state_dict(online.state_dict())
    for p in target.parameters():
        p.requires_grad_(False)
    opt = torch.optim.Adam(online.parameters(), lr=lr)
    buf = ReplayBuffer(buffer_capacity, in_dim)

    log = {k: [] for k in ("returns", "success", "collision", "epsilon", "invalid",
                           "timeout", "length", "end_step")}
    losses, n_updates = [], 0
    decay_steps = eps_fraction * total_steps

    s = env.reset()
    G, invalid, ep_len, collided = 0.0, 0, 0, False
    for t in range(total_steps):
        eps = eps_start + min(t / decay_steps, 1.0) * (eps_end - eps_start)
        x = encode(s)
        if rng.random() < eps:
            a = int(rng.integers(n_actions))
        else:
            a = greedy_net_action(online, x)
        s2, r, terminated, truncated, info = env.step(a)
        # store the true next state (before reset); truncation is NOT stored as done
        buf.add(x, a, r, encode(s2), terminated)
        G += r
        invalid += info["invalid_moves"]
        ep_len += 1
        collided = collided or info["collision"]
        s = s2

        if terminated or truncated:
            log["returns"].append(G)
            log["success"].append(int(terminated and not collided))
            log["collision"].append(int(collided))
            log["epsilon"].append(eps)
            log["invalid"].append(invalid)
            log["timeout"].append(int(truncated))
            log["length"].append(ep_len)
            log["end_step"].append(t + 1)
            s = env.reset()
            G, invalid, ep_len, collided = 0.0, 0, 0, False

        if len(buf) >= learning_starts and (t + 1) % train_freq == 0:
            loss, _, _ = dqn_loss(online, target, buf.sample(batch_size, rng), gamma)
            opt.zero_grad()
            loss.backward()
            opt.step()                                        # optimizer step
            n_updates += 1
            losses.append(loss.item())
            if n_updates % target_update == 0:                # target-network sync
                target.load_state_dict(online.state_dict())

        if verbose and (t + 1) % max(total_steps // 10, 1) == 0:
            recent = log["success"][-50:]
            print(f"  step {t + 1:>6}  eps={eps:.3f}  episodes={len(log['returns'])}  "
                  f"success(last50)={np.mean(recent) if recent else 0:.2f}  "
                  f"loss(last100)={np.mean(losses[-100:]) if losses else float('nan'):.4f}")
    log["losses"] = losses
    log["n_updates"] = n_updates
    return online, log


# ----------------------------------------------------------------------- main
if __name__ == "__main__":
    from qlearning import describe_run

    print("Training single-robot DQN (12,000 steps, seed 7)")
    net, log = train_dqn(WarehouseEnv(), one_hot, N_CELLS, N_ACTIONS, total_steps=12_000, seed=7)
    torch.save(net.state_dict(), os.path.join(HERE, "results", "dqn_single.pt"))
    plotting.training_curves(log, "DQN, one robot (seed 7, 12,000 env steps)",
                             os.path.join(HERE, "figures", "dqn_single_training.png"),
                             window=50, x_label="episode")

    policy = lambda s: greedy_net_action(net, one_hot(s))
    g = rollout(WarehouseEnv(), policy)
    print("Greedy DQN from (2,0):", describe_run(g))
    g00 = rollout(WarehouseEnv(), policy, start=(0, 0))
    print("Greedy DQN from (0,0):", describe_run(g00))
    plotting.grid_trajectory([g["path"]], ["robot"], "Greedy DQN route from S=(2,0)",
                             os.path.join(HERE, "figures", "dqn_single_route.png"))
    plotting.grid_trajectory([g00["path"]], ["robot"], "Greedy DQN route from (0,0)",
                             os.path.join(HERE, "figures", "dqn_single_route_00.png"))

    with torch.no_grad():
        q_start = net(torch.from_numpy(one_hot(START)).unsqueeze(0)).squeeze(0).numpy()
    res = {"seed": 7, "total_steps": 12_000, "episodes": len(log["returns"]),
           "optimizer_updates": log["n_updates"],
           "train_success_last50": float(np.mean(log["success"][-50:])),
           "first_success_episode": int(np.argmax(log["success"])),
           "greedy_default": {k: g[k] for k in ("success", "timeout", "steps", "invalid_moves", "return")},
           "greedy_default_path": g["path"],
           "greedy_00": {k: g00[k] for k in ("success", "timeout", "steps", "invalid_moves", "return")},
           "greedy_00_path": g00["path"],
           "Q_at_start": q_start.round(3).tolist()}
    with open(os.path.join(HERE, "results", "dqn_single_results.json"), "w") as f:
        json.dump(res, f, indent=2, default=str)
