"""Warehouse grid environments for the CS F407 RL / Deep RL laboratory.

Single robot  : WarehouseEnv   (state = (r, c), 5 actions)
Two robots    : TwoRobotEnv    (state = (pA, pB), 25 joint actions j = 5*aA + aB)

Both environments follow the same interface:
    s = env.reset(start)                       -> state
    s2, r, terminated, truncated, info = env.step(action)
`terminated` is TRUE task termination (goal / both goals / collision).
`truncated` is the 40-step collection cutoff (NOT a task outcome).
"""

# --------------------------------------------------------------------------- map
N = 5                                              # 5 x 5 grid, rows grow downwards
OBSTACLES = frozenset({(0, 2), (1, 2), (3, 2), (4, 2)})
START = (2, 0)
GOAL = (2, 4)
MAX_STEPS = 40
GAMMA = 0.95

# action codes 0..4, in the order required by the lab
ACTION_NAMES = ["up", "down", "left", "right", "wait"]
ACTION_DELTAS = {0: (-1, 0), 1: (1, 0), 2: (0, -1), 3: (0, 1), 4: (0, 0)}
UP, DOWN, LEFT, RIGHT, WAIT = range(5)
N_ACTIONS = 5
N_CELLS = N * N

# single-robot rewards (mutually exclusive)
R_GOAL, R_INVALID, R_STEP = 10.0, -1.0, -0.1

# two-robot settings
START_A, GOAL_A = (2, 0), (2, 4)
START_B, GOAL_B = (2, 4), (2, 0)
R_COLLISION = -10.0
N_JOINT_ACTIONS = N_ACTIONS ** 2                   # 25


def cell_index(pos):
    """Q-table row / one-hot index of cell (r, c): 5r + c."""
    return N * pos[0] + pos[1]


def is_free(pos):
    r, c = pos
    return 0 <= r < N and 0 <= c < N and pos not in OBSTACLES


def propose_move(pos, action):
    """Deterministic single-robot movement rule.

    Returns (new_pos, invalid). A move into an obstacle or off the grid leaves the
    robot in place and is flagged invalid. Wait is always a valid action.
    """
    if action == WAIT:
        return pos, False
    dr, dc = ACTION_DELTAS[action]
    target = (pos[0] + dr, pos[1] + dc)
    if is_free(target):
        return target, False
    return pos, True


# ===================================================================== one robot
class WarehouseEnv:
    def __init__(self, start=START, goal=GOAL, max_steps=MAX_STEPS):
        self.start, self.goal, self.max_steps = start, goal, max_steps
        self.pos, self.t = start, 0

    def reset(self, start=None):
        self.pos = self.start if start is None else tuple(start)
        assert is_free(self.pos), f"start {self.pos} is not a free cell"
        self.t = 0
        return self.pos

    def set_position(self, pos, t=0):
        """Test mode: place the robot anywhere (and optionally set the step counter)."""
        self.reset(pos)
        self.t = t
        return self.pos

    def step(self, action):
        new_pos, invalid = propose_move(self.pos, action)
        self.t += 1
        terminated = new_pos == self.goal
        if terminated:
            reward = R_GOAL
        elif invalid:
            reward = R_INVALID
        else:
            reward = R_STEP
        self.pos = new_pos
        truncated = (not terminated) and self.t >= self.max_steps
        info = {"invalid_moves": int(invalid), "collision": False}
        return new_pos, reward, terminated, truncated, info


# ==================================================================== two robots
def encode_joint(a_A, a_B):
    return N_ACTIONS * a_A + a_B


def decode_joint(j):
    return divmod(int(j), N_ACTIONS)


class TwoRobotEnv:
    """One controller observes (pA, pB) and chooses (aA, aB) simultaneously."""

    def __init__(self, starts=(START_A, START_B), goals=(GOAL_A, GOAL_B),
                 max_steps=MAX_STEPS):
        self.starts, self.goals, self.max_steps = tuple(starts), tuple(goals), max_steps
        self.pos, self.t = list(self.starts), 0

    def reset(self, start=None):
        starts = self.starts if start is None else tuple(map(tuple, start))
        assert all(is_free(p) for p in starts) and starts[0] != starts[1]
        self.pos, self.t = list(starts), 0
        return tuple(self.pos)

    def set_positions(self, p_A, p_B, t=0):
        """Test mode: place both robots anywhere."""
        s = self.reset((p_A, p_B))
        self.t = t
        return s

    def step(self, j):
        return self.step_joint(*decode_joint(j))

    def step_joint(self, a_A, a_B):
        old = tuple(self.pos)
        proposed, invalid = [], [False, False]
        for i, a in enumerate((a_A, a_B)):
            if old[i] == self.goals[i]:            # already delivered: stays put
                proposed.append(old[i])
                continue
            p, inv = propose_move(old[i], a)
            proposed.append(p)
            invalid[i] = inv
        b = sum(invalid)                           # only robots not at their goals
        self.t += 1

        same_cell = proposed[0] == proposed[1]
        swap = proposed[0] == old[1] and proposed[1] == old[0]
        collision = same_cell or swap

        if collision:                              # overrides every other term
            reward, terminated, new, k = R_COLLISION, True, old, 0
        else:
            new = tuple(proposed)
            k = sum(1 for i in range(2) if old[i] != self.goals[i] and new[i] == self.goals[i])
            both = int(all(new[i] == self.goals[i] for i in range(2)))
            reward = -0.1 - b + 5 * k + 5 * both
            terminated = bool(both)

        self.pos = list(new)
        truncated = (not terminated) and self.t >= self.max_steps
        info = {"collision": collision, "same_cell": same_cell, "swap": swap,
                "invalid_moves": b, "invalid": tuple(invalid), "arrivals": k,
                "proposed": tuple(proposed)}
        return tuple(new), reward, terminated, truncated, info


# ===================================================================== rollouts
def rollout(env, policy, start=None):
    """Run one episode with `policy(state) -> action`; no learning happens here."""
    s = env.reset(start)
    path, actions, rewards = [s], [], []
    invalid = 0
    collision = terminated = truncated = False
    while True:
        a = policy(s)
        s2, r, terminated, truncated, info = env.step(a)
        actions.append(int(a))
        rewards.append(r)
        path.append(s2)
        invalid += info["invalid_moves"]
        collision = collision or info["collision"]
        s = s2
        if terminated or truncated:
            break
    return {"path": path, "actions": actions, "rewards": rewards,
            "return": float(sum(rewards)), "steps": len(actions),
            "success": bool(terminated and not collision), "collision": bool(collision),
            "timeout": bool(truncated), "invalid_moves": int(invalid)}
