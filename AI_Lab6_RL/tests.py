"""All pre-training tests (Tasks 4, 6 and 7). Run: python tests.py

Each test states the hand-computed expectation, prints what the program produced, and
asserts that they agree. Exit code 1 if any test fails.
"""
import math
import sys

import numpy as np
import torch

from warehouse_env import (DOWN, LEFT, RIGHT, UP, WAIT, TwoRobotEnv, WarehouseEnv,
                           cell_index, rollout)
from qlearning import q_update, td_target, test_transition
from dqn import QNetwork, dqn_loss

FAILURES = []


def check(name, cond, detail=""):
    print(f"  [{'PASS' if cond else 'FAIL'}] {name}" + (f"  ({detail})" if detail else ""))
    if not cond:
        FAILURES.append(name)


def close(a, b, tol=1e-6):
    return abs(a - b) < tol


# ======================================================== Task 4: environment
def test_single_env():
    print("\nTask 4 - single-robot environment (position set explicitly, one action):")
    cases = [((0, 0), UP, (0, 0), -1.0, False),
             ((1, 1), RIGHT, (1, 1), -1.0, False),
             ((2, 1), RIGHT, (2, 2), -0.1, False),
             ((2, 1), WAIT, (2, 1), -0.1, False),
             ((2, 3), RIGHT, (2, 4), 10.0, True)]
    for pos, a, exp_pos, exp_r, exp_term in cases:
        o = test_transition(pos, a)
        ok = o["to"] == exp_pos and close(o["reward"], exp_r) and o["terminated"] == exp_term \
            and not o["truncated"]
        check(f"{pos} {o['action']:>5} -> {o['to']}, r={o['reward']:+.1f}, "
              f"term={o['terminated']}, trunc={o['truncated']}", ok,
              f"expected {exp_pos}, r={exp_r:+.1f}, term={exp_term}")

    # 40-step truncation: a policy that always waits never reaches the goal
    res = rollout(WarehouseEnv(), lambda s: WAIT)
    check("always-wait rollout stops after 40 steps with truncation (not termination)",
          res["steps"] == 40 and res["timeout"] and not res["success"],
          f"steps={res['steps']} timeout={res['timeout']} success={res['success']}")
    # step 39 -> 40 with test-mode counter: truncation flag appears exactly at t = 40
    env = WarehouseEnv()
    env.set_position((0, 0), t=39)
    _, _, term, trunc, _ = env.step(WAIT)
    check("step counter 39 -> 40 reports truncated=True, terminated=False", trunc and not term)
    # reaching the goal on the 40th step is termination, not truncation
    env.set_position((2, 3), t=39)
    _, r, term, trunc, _ = env.step(RIGHT)
    check("goal reached on step 40 -> terminated=True, truncated=False", term and not trunc)


# ======================================================== Task 4: TD update
def test_q_update():
    print("\nTask 4 - synthetic Q-learning updates (alpha=0.2, gamma=0.95):")
    alpha, gamma = 0.2, 0.95
    cases = [("non-terminal r=1, max Q(s',.)=2", 1.0, False, 2.9, 0.9),
             ("terminal     r=5 (next value ignored)", 5.0, True, 5.0, 1.32),
             ("truncated    r=1, max Q(s',.)=2 (bootstraps)", 1.0, False, 2.9, 0.9)]
    for name, r, terminated, exp_y, exp_q in cases:
        Q = np.zeros((25, 5))
        s, a, s2 = 0, 3, 1
        Q[s, a] = 0.4
        Q[s2] = [2.0, 0.5, -1.0, 1.0, 0.0]            # max_a' Q(s', a') = 2
        # NOTE: the truncation flag is deliberately NOT an argument of q_update;
        # only `terminated` can switch off bootstrapping.
        y, q_new = q_update(Q, s, a, r, s2, terminated, alpha, gamma)
        check(f"{name}: target={y:.4f}, new Q={q_new:.4f}",
              close(y, exp_y) and close(q_new, exp_q), f"expected {exp_y}, {exp_q}")
        check(f"{name}: no other Q entry changed",
              np.count_nonzero(Q[s]) == 1 and Q[s2].max() == 2.0)


# ========================================================= Task 6: DQN loss
def _constant_net(in_dim, out_values):
    """QNetwork whose output does not depend on the input: last layer W=0, b=out_values."""
    net = QNetwork(in_dim, len(out_values))
    with torch.no_grad():
        net.net[-1].weight.zero_()
        net.net[-1].bias.copy_(torch.tensor(out_values))
    return net


def test_dqn_loss():
    print("\nTask 6 - DQN loss on a batch with hand-computable targets (gamma=0.95):")
    online = _constant_net(25, [0.0, 0.4, 1.0, -0.5, 0.2])   # Q_theta(s, .) for every s
    target = _constant_net(25, [2.0, 1.0, 0.0, -3.0, 1.5])   # max_a' Q_target(s', .) = 2
    for p in target.parameters():
        p.requires_grad_(False)
    B = 3
    s = torch.zeros(B, 25); s[:, 0] = 1
    s2 = torch.zeros(B, 25); s2[:, 1] = 1
    a = torch.tensor([1, 2, 3])                     # recorded actions -> Q = 0.4, 1.0, -0.5
    r = torch.tensor([1.0, 5.0, 1.0])
    d = torch.tensor([0.0, 1.0, 0.0])               # row 0 non-terminal, row 1 TERMINAL,
                                                    # row 2 truncated -> stored with d = 0
    loss, q_sa, y = dqn_loss(online, target, (s, a, r, s2, d), gamma=0.95)
    exp_y = [2.9, 5.0, 2.9]
    exp_q = [0.4, 1.0, -0.5]
    exp_loss = ((0.4 - 2.9) ** 2 + (1.0 - 5.0) ** 2 + (-0.5 - 2.9) ** 2) / 3   # 11.27
    check(f"targets = {[round(v, 4) for v in y.tolist()]}",
          all(close(u, v, 1e-5) for u, v in zip(y.tolist(), exp_y)), f"expected {exp_y}")
    check(f"Q_theta(s, a_recorded) = {[round(v, 4) for v in q_sa.tolist()]}",
          all(close(u, v, 1e-5) for u, v in zip(q_sa.tolist(), exp_q)),
          "gather() picks the recorded action, not the argmax (which would be 1.0)")
    check(f"loss = {loss.item():.4f}", close(loss.item(), exp_loss, 1e-4), f"expected {exp_loss:.4f}")
    check("targets carry no gradient (computed under torch.no_grad)", not y.requires_grad)

    loss.backward()
    check("no gradient reaches the target network",
          all(p.grad is None for p in target.parameters()))
    g = online.net[-1].bias.grad
    exp_g = [0.0, 2 / 3 * (0.4 - 2.9), 2 / 3 * (1.0 - 5.0), 2 / 3 * (-0.5 - 2.9), 0.0]
    check(f"online output-bias gradient = {[round(v, 4) for v in g.tolist()]}",
          all(close(u, v, 1e-5) for u, v in zip(g.tolist(), exp_g)),
          "non-zero only for the recorded actions 1, 2, 3")

    # Changing the terminal row's next-state value must not change its target
    target2 = _constant_net(25, [100.0, 0, 0, 0, 0])
    _, _, y2 = dqn_loss(online, target2, (s, a, r, s2, d), gamma=0.95)
    check("terminal target ignores next-state value (still 5.0 when max Q' = 100)",
          close(y2[1].item(), 5.0) and close(y2[0].item(), 1 + 0.95 * 100, 1e-3))

    net = QNetwork(25, 5)
    check("network shape 25 -> 64 -> 64 -> 5, linear output",
          [m.__class__.__name__ for m in net.net] == ["Linear", "ReLU", "Linear", "ReLU", "Linear"]
          and net(torch.zeros(1, 25)).shape == (1, 5))


# ===================================================== Task 7: two robots
def test_two_robot():
    print("\nTask 7 - two-robot simultaneous movement and collisions:")
    env = TwoRobotEnv()
    cases = [
        # old A, old B, aA, aB, expected positions, reward, terminated, kind
        ((2, 1), (2, 3), RIGHT, LEFT, ((2, 1), (2, 3)), -10.0, True, "same-cell collision at door (2,2)"),
        ((2, 1), (2, 2), RIGHT, LEFT, ((2, 1), (2, 2)), -10.0, True, "swap collision"),
        ((2, 1), (2, 2), RIGHT, RIGHT, ((2, 2), (2, 3)), -0.1, False, "A follows B into vacated cell (allowed)"),
        ((2, 1), (2, 2), UP, WAIT, ((1, 1), (2, 2)), -0.1, False, "A moves up, B waits in the door"),
        ((2, 1), (2, 2), RIGHT, WAIT, ((2, 1), (2, 2)), -10.0, True, "A enters waiting B's cell -> collision"),
        ((2, 1), (2, 2), RIGHT, UP, ((2, 1), (2, 2)), -10.0, True, "A enters cell of B that bumped obstacle"),
        ((0, 0), (4, 4), UP, DOWN, ((0, 0), (4, 4)), -2.1, False, "two invalid moves: -0.1 - 2"),
    ]
    for pA, pB, aA, aB, exp_pos, exp_r, exp_term, kind in cases:
        env.set_positions(pA, pB)
        s2, r, term, trunc, info = env.step_joint(aA, aB)
        ok = s2 == exp_pos and close(r, exp_r) and term == exp_term
        check(f"{kind}: {pA},{pB} -> {s2}, r={r:+.1f}, term={term}", ok,
              f"expected {exp_pos}, r={exp_r:+.1f}, term={exp_term}")

    # robot already at its goal
    env.set_positions((2, 3), (2, 1))
    s2, r, term, _, info = env.step_joint(RIGHT, WAIT)
    check(f"A arrives at (2,4): r={r:+.1f} (expect -0.1 + 5 = +4.9), k={info['arrivals']}",
          s2[0] == (2, 4) and close(r, 4.9) and not term)
    s2, r, term, _, info = env.step_joint(LEFT, WAIT)
    check(f"A at goal asked to move left stays at {s2[0]}, r={r:+.1f} (no repeated +5)",
          s2[0] == (2, 4) and close(r, -0.1) and info["arrivals"] == 0)
    s2, r, term, _, info = env.step_joint(RIGHT, WAIT)
    check(f"A at goal asked to move off-grid: not counted invalid, r={r:+.1f}",
          close(r, -0.1) and info["invalid_moves"] == 0)
    s2, r, term, _, info = env.step_joint(WAIT, LEFT)
    check(f"B arrives (both home): r={r:+.1f} (expect -0.1 + 5 + 5 = +9.9), terminated={term}",
          close(r, 9.9) and term and s2 == ((2, 4), (2, 0)))
    # B moving into A's goal cell where A is parked -> collision
    env.set_positions((2, 4), (1, 4))
    s2, r, term, _, info = env.step_joint(WAIT, DOWN)
    check("B moves into parked A's cell -> collision -10", close(r, -10.0) and term and info["collision"])
    # truncation
    res = rollout(TwoRobotEnv(), lambda s: 5 * WAIT + WAIT)
    check("both robots wait forever: no collision, truncated after 40 joint steps, NOT success",
          res["steps"] == 40 and res["timeout"] and not res["collision"] and not res["success"])


if __name__ == "__main__":
    test_single_env()
    test_q_update()
    test_dqn_loss()
    test_two_robot()
    print(f"\n{'ALL TESTS PASSED' if not FAILURES else f'{len(FAILURES)} FAILURE(S): {FAILURES}'}")
    sys.exit(1 if FAILURES else 0)
