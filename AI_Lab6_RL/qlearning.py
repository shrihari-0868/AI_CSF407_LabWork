"""Part I: tabular Q-learning for the single-robot warehouse (NumPy only)."""
import json
import os

import numpy as np

from warehouse_env import (ACTION_NAMES, GAMMA, N_ACTIONS, N_CELLS, START,
                           WarehouseEnv, cell_index, rollout)
import plotting

HERE = os.path.dirname(os.path.abspath(__file__))


# ------------------------------------------------------------ action selection
def epsilon_greedy(Q, s_idx, eps, rng):
    """Training policy: uniform random with prob eps, else greedy with RANDOM tie-breaking."""
    if rng.random() < eps:
        return int(rng.integers(N_ACTIONS))
    q = Q[s_idx]
    best = np.flatnonzero(q == q.max())
    return int(rng.choice(best))


def greedy_action(Q, s_idx):
    """Evaluation policy: eps = 0, FIXED tie-break (lowest action code)."""
    return int(np.argmax(Q[s_idx]))


# ----------------------------------------------------------------- TD update
def td_target(r, max_next_q, terminated, gamma=GAMMA):
    """y = r on true termination, r + gamma * max_a' Q(s', a') otherwise (incl. truncation)."""
    return r if terminated else r + gamma * max_next_q


def q_update(Q, s, a, r, s_next, terminated, alpha, gamma=GAMMA):
    """One Q-learning update of the entry for the action taken. Returns (target, new Q(s,a))."""
    y = td_target(r, Q[s_next].max(), terminated, gamma)
    Q[s, a] += alpha * (y - Q[s, a])
    return y, Q[s, a]


def linear_epsilon(episode, eps_start=1.0, eps_end=0.05, decay_episodes=1200):
    frac = min(episode / decay_episodes, 1.0)
    return eps_start + frac * (eps_end - eps_start)


# ------------------------------------------------------------------- training
def train_q_learning(n_episodes=1500, alpha=0.2, gamma=GAMMA, seed=7,
                     eps_start=1.0, eps_end=0.05, decay_episodes=1200, explore=True):
    rng = np.random.default_rng(seed)
    env = WarehouseEnv()
    Q = np.zeros((N_CELLS, N_ACTIONS))           # 25 x 5; obstacle rows stay unused
    log = {k: [] for k in ("returns", "success", "epsilon", "invalid", "timeout", "length")}
    for ep in range(n_episodes):
        eps = linear_epsilon(ep, eps_start, eps_end, decay_episodes) if explore else 0.0
        s = env.reset()
        G, invalid = 0.0, 0
        while True:
            a = epsilon_greedy(Q, cell_index(s), eps, rng)
            s2, r, terminated, truncated, info = env.step(a)
            # s2 is the next state returned by step, i.e. BEFORE any reset
            q_update(Q, cell_index(s), a, r, cell_index(s2), terminated, alpha, gamma)
            G += r
            invalid += info["invalid_moves"]
            s = s2
            if terminated or truncated:
                break
        log["returns"].append(G)
        log["success"].append(int(terminated))
        log["epsilon"].append(eps)
        log["invalid"].append(invalid)
        log["timeout"].append(int(truncated))
        log["length"].append(env.t)
    return Q, log


# ----------------------------------------------------------------- evaluation
def greedy_eval(Q, start=START):
    """eps = 0, fixed tie-break, Q is never modified."""
    return rollout(WarehouseEnv(), lambda s: greedy_action(Q, cell_index(s)), start)


def random_policy_eval(n_episodes=100, seed=7):
    rng = np.random.default_rng(seed)
    env = WarehouseEnv()
    runs = [rollout(env, lambda s: int(rng.integers(N_ACTIONS))) for _ in range(n_episodes)]
    succ = [r for r in runs if r["success"]]
    return {
        "episodes": n_episodes,
        "success_frac": len(succ) / n_episodes,
        "timeout_frac": sum(r["timeout"] for r in runs) / n_episodes,
        "mean_steps_successful": float(np.mean([r["steps"] for r in succ])) if succ else None,
        "mean_invalid_moves": float(np.mean([r["invalid_moves"] for r in runs])),
    }


def test_transition(pos, action, t=0):
    """Test mode: set the robot's position, take ONE action, inspect the outcome."""
    env = WarehouseEnv()
    env.set_position(pos, t)
    s2, r, term, trunc, info = env.step(action)
    return {"from": pos, "action": ACTION_NAMES[action], "to": s2, "reward": r,
            "terminated": term, "truncated": trunc, "invalid": bool(info["invalid_moves"])}


def describe_run(res):
    return (f"success={res['success']} timeout={res['timeout']} steps={res['steps']} "
            f"invalid={res['invalid_moves']} return={res['return']:.2f}\n  path: "
            + " -> ".join(str(p) for p in res["path"]))


# ----------------------------------------------------------------------- main
if __name__ == "__main__":
    out = {}
    Q, log = train_q_learning()
    np.save(os.path.join(HERE, "results", "q_table.npy"), Q)
    plotting.training_curves(log, "Tabular Q-learning (seed 7, 1500 episodes)",
                             os.path.join(HERE, "figures", "q_training.png"), window=50,
                             x_label="episode")

    g = greedy_eval(Q)
    print("Greedy Q-policy from (2,0):", describe_run(g))
    plotting.grid_trajectory([g["path"]], ["robot"], "Greedy Q-table route from S=(2,0)",
                             os.path.join(HERE, "figures", "q_greedy_route.png"))
    g00 = greedy_eval(Q, start=(0, 0))
    print("Greedy Q-policy from (0,0):", describe_run(g00))
    plotting.grid_trajectory([g00["path"]], ["robot"], "Greedy Q-table route from (0,0)",
                             os.path.join(HERE, "figures", "q_greedy_route_00.png"))

    rnd = random_policy_eval(100, seed=7)
    print("Random policy (100 episodes):", rnd)

    last = slice(-100, None)
    out["q_learning"] = {
        "seed": 7, "episodes": 1500, "alpha": 0.2, "gamma": GAMMA,
        "train_success_last100": float(np.mean(log["success"][last])),
        "train_return_last100": float(np.mean(log["returns"][last])),
        "first_success_episode": int(np.argmax(log["success"])),
        "greedy_default": {k: g[k] for k in ("success", "timeout", "steps", "invalid_moves", "return")},
        "greedy_default_path": g["path"],
        "greedy_default_actions": [ACTION_NAMES[a] for a in g["actions"]],
        "greedy_00": {k: g00[k] for k in ("success", "timeout", "steps", "invalid_moves", "return")},
        "greedy_00_path": g00["path"],
        "greedy_Q_at_start": Q[cell_index(START)].round(3).tolist(),
    }
    out["random_policy"] = rnd

    # optional investigation: no exploration (eps = 0, random tie-breaking only)
    out["no_exploration"] = {}
    for seed in (7, 11):
        Qn, logn = train_q_learning(seed=seed, explore=False)
        gn = greedy_eval(Qn)
        Qe, loge = train_q_learning(seed=seed, explore=True)
        ge = greedy_eval(Qe)
        out["no_exploration"][seed] = {
            "eps0_train_success_rate": float(np.mean(logn["success"])),
            "eps0_first_success_episode": int(np.argmax(logn["success"])) if any(logn["success"]) else None,
            "eps0_greedy": {k: gn[k] for k in ("success", "steps", "invalid_moves")},
            "eps0_greedy_from_00": {k: greedy_eval(Qn, (0, 0))[k] for k in ("success", "steps", "invalid_moves")},
            "epsgreedy_greedy_from_00": {k: greedy_eval(Qe, (0, 0))[k] for k in ("success", "steps", "invalid_moves")},
            "epsgreedy_train_success_rate": float(np.mean(loge["success"])),
            "epsgreedy_greedy": {k: ge[k] for k in ("success", "steps", "invalid_moves")},
            "eps0_states_visited": int((np.abs(Qn).sum(1) > 0).sum()),
            "epsgreedy_states_visited": int((np.abs(Qe).sum(1) > 0).sum()),
        }
        print(f"seed {seed}: eps=0 ->", out["no_exploration"][seed])
        if seed == 7:
            plotting.training_curves(logn, "Q-learning with NO exploration (eps=0, seed 7)",
                                     os.path.join(HERE, "figures", "q_training_no_explore.png"),
                                     window=50, x_label="episode")

    with open(os.path.join(HERE, "results", "q_results.json"), "w") as f:
        json.dump(out, f, indent=2, default=str)
