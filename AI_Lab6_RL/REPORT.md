# CS F407 Lab Report: Reinforcement Learning and Deep RL

Name: Shrihari Karthik &nbsp;&nbsp;&nbsp; ID: 2023B4A70868G

**Setup.** Python 3.13.14, NumPy 2.4.3, Matplotlib 3.11.1, PyTorch 2.13.0 (CPU). Every run uses a fixed seed for NumPy, PyTorch and `random`. The code is split into these files:

- `warehouse_env.py`: the environments
- `qlearning.py`: Part I
- `dqn.py`: Part II
- `two_robot.py`: Part III
- `tests.py`: all tests
- `inspect_stuck.py`: Q-value check for the failed two-robot runs
- `plotting.py`: figures

Commands: `python tests.py`, `python qlearning.py`, `python dqn.py`, `python two_robot.py <seed> <steps>`.

## Part I: Q-learning

### Task 1: MDP

| Component | Specification |
|---|---|
| State | Robot position (r, c), 0 ≤ r, c ≤ 4, not an obstacle (21 free cells) |
| Actions | 0 Up, 1 Down, 2 Left, 3 Right, 4 Wait |
| Transition | Deterministic. Move one cell. If the target is an obstacle or off the grid, stay in place. Wait stays in place. |
| Reward | +10 for reaching the goal, −1 for an invalid move, −0.1 for any other action (including Wait) |
| Initial state | (2, 0) |
| Terminal | Reaching (2, 4). The 40-step limit is truncation, not termination. γ = 0.95. |

(a) Only the robot's position is needed. The step count is not part of the state, because the 40-step limit is only a cutoff for collecting data.

(b) The map, goal and rewards never change. So the next position and the reward depend only on the current position and the action.

(c) Yes. Each (s, a) leads to exactly one next state.

(d) Right four times: (2,0) → (2,1) → (2,2) → (2,3) → (2,4). That is 4 steps with return 9.7. No route can be shorter, since the Manhattan distance is 4.

(e) No. A search algorithm uses the known transition model to plan a path. Q-learning never sees the model: it estimates Q(s, a) from the rewards it experiences, and it ends up with values for all the states it visited, not just one path.

### Task 2: Design

- **Grid and position.** The position is a tuple (r, c) and the obstacles are a set. `propose_move()` returns the new cell and an invalid flag.
- **Reset and step.** `reset(start)` sets the position and the step counter t = 0. `step(a)` returns `(s', r, terminated, truncated, info)`, where `terminated` means the goal was reached and `truncated` means t = 40 without reaching it. For testing, `set_position()` places the robot directly.
- **Q-table.** A 25 × 5 array; cell (r, c) is row 5r + c.
- **Exploration.** ε-greedy: a random action with probability ε, otherwise the best action, with ties broken at random.
- **Target.** y = r if terminated, otherwise r + γ max Q(s′). The update function only receives the terminated flag, so truncated steps always bootstrap. s′ is the state returned by `step`, i.e. before any reset.
- **Evaluation.** ε = 0, ties go to the lowest action number, and Q is not updated.
- **Logged.** Per episode: return, success, ε, invalid moves, timeout and length. Also the greedy path.

### Task 3: Prompt

I used the example prompt from the handout and added my MDP table and design. I also asked for two extra things:

1. `q_update` should take only a terminated flag, so truncation cannot stop bootstrapping by mistake.
2. A general `rollout(env, policy, start)` function, so the same evaluation code could be reused for two robots.

The changes I made to the generated code are listed in Task 8.

### Task 4: Tests

All tests in `tests.py` passed. The full output is in `results/test_output.txt`.

| Position | Action | Expected | Program output |
|---|---|---|---|
| (0,0) | up | stay, −1, not done | (0,0), −1.0, not done |
| (1,1) | right | stay, −1, not done | (1,1), −1.0, not done |
| (2,1) | right | (2,2), −0.1 | (2,2), −0.1 |
| (2,1) | wait | (2,1), −0.1 | (2,1), −0.1 |
| (2,3) | right | (2,4), +10, terminate | (2,4), +10.0, terminated |

Two more checks passed:

- A robot that always waits stops after 40 steps with `truncated = True` and `terminated = False`.
- Reaching the goal exactly on step 40 counts as termination.

Q-update test, with Q(s,a) = 0.4, α = 0.2 and γ = 0.95:

| Case | Target (by hand) | New Q(s,a) (by hand) | Program |
|---|---|---|---|
| Non-terminal, r = 1, max Q(s′) = 2 | 1 + 0.95·2 = 2.9 | 0.4 + 0.2·2.5 = 0.9 | 2.9, 0.9 |
| Terminal, r = 5 | 5 | 0.4 + 0.2·4.6 = 1.32 | 5.0, 1.32 |
| Truncated, r = 1, max Q(s′) = 2 | 2.9 | 0.9 | 2.9, 0.9 |

Only the terminal case ignores the next-state value.

Where each concept is in the code (Tasks 4 and 6):

| Concept | Location |
|---|---|
| State and action representation | `warehouse_env.py`: constants, `cell_index`, `propose_move` |
| Reward and termination | `WarehouseEnv.step` |
| ε-greedy | `qlearning.epsilon_greedy`, `linear_epsilon` |
| TD target and Q update | `qlearning.td_target`, `qlearning.q_update` |
| Training and evaluation | `qlearning.train_q_learning`, `qlearning.greedy_eval` |
| Replay buffer and sampling | `dqn.ReplayBuffer.add` and `sample` |
| DQN target and loss | `dqn.td_targets` (under `torch.no_grad()`), `dqn.dqn_loss` (`gather` picks the recorded action) |
| Optimizer step and target sync | `dqn.train_dqn`: `opt.step()` every 4 steps; `target.load_state_dict(...)` every 250 updates |

### Task 5: Training and evaluation

The settings were α = 0.2, γ = 0.95, seed 7 and 1,500 episodes. ε decreased linearly from 1 to 0.05 over the first 1,200 episodes. The plots use a 50-episode moving average.

![Q-learning training](figures/q_training.png)

The goal was first reached in episode 29. Over the last 100 episodes, every episode succeeded and the mean return was 9.65.

The greedy policy goes right 4 times: 4 steps, no invalid moves. This is the same as the shortest route from Task 1. The learned values at the start are Q(S, ·) = [7.285, 7.285, 6.874, 8.288, 7.774], which match the exact values. For example, Q\*(S, right) = −0.1 − 0.095 − 0.09025 + 0.95³·10 = 8.2885.

| Measure | Random policy (100 episodes) | Greedy Q-policy |
|---|---|---|
| Goal reached | 18% | yes |
| Steps to goal | 26.9 on average (successful runs only) | 4 |
| Timeouts | 82% | no |
| Invalid moves | 9.86 per episode on average | 0 |

(a) The training return comes from the ε-greedy policy, not the greedy one. Even at ε = 0.05, a 4-step episode has about a 19% chance of at least one random action, which may hit a wall or take a detour.

(b) No. The training return comes from the exploring policy, is averaged over past episodes, and only covers the default start. The greedy policy has to be tested on its own.

(c) α is the step size: how far Q(s, a) moves toward the target. ε is the probability of taking a random action, so it decides what data is collected.

**Optional: no exploration (ε = 0).** With seeds 7 and 11, training without exploration still reached the goal from episode 2. Because the table starts at zero and step rewards are negative, any action that is tried drops below zero, so untried actions look better and get tried next. However, it only updated 14–15 of the 20 states, and its greedy policy fails from (0,0): it gets stuck waiting at (1,1). The ε-greedy table solves (0,0) in 6 steps.

## Part II: DQN

### Task 6

**What stays the same:** the environment, rewards, γ, the 40-step truncation, and greedy evaluation.

**What changes:** the Q-table is replaced by a 25-64-64-5 network (ReLU, linear outputs) on a one-hot input, trained with Adam (learning rate 0.001) on the mean squared TD error. Other settings:

- Replay buffer of 20,000 transitions, batches of 64.
- Learning starts after 500 steps, with one update every 4 steps.
- The target network is copied from the online network every 250 updates.
- 12,000 steps in total; ε goes from 1 to 0.05 over the first 9,600 steps.

**Loss test.** I set the last layer of both networks to zero weights and a fixed bias, so their outputs are known: online Q(s, ·) = [0, 0.4, 1.0, −0.5, 0.2], and the target network's maximum is 2. The recorded actions were 1, 2 and 3.

| Row | Case | Expected target | Program target | Q(s, a) used |
|---|---|---|---|---|
| 1 | non-terminal, r = 1 | 2.9 | 2.9 | 0.4 |
| 2 | terminal, r = 5 | 5 | 5.0 | 1.0 |
| 3 | truncated, r = 1 | 2.9 | 2.9 | −0.5 |

The expected loss is ((0.4−2.9)² + (1−5)² + (−0.5−2.9)²)/3 = 11.27, and the program also gave 11.27.

The gradient checks also passed:

- The targets have no gradient, and the target network received no gradients.
- The gradient on the online output was non-zero only for actions 1–3. So the loss uses Q(s, a) for the recorded action, not the maximum.

**Results.** 1,266 episodes and 2,876 updates. Every episode in the last 50 succeeded.

The greedy route is the same as the Q-table's (right ×4, 4 steps). The network's Q(S, ·) = [7.33, 6.97, 6.68, 8.30, 7.67], against exact values [7.29, 7.29, 6.87, 8.29, 7.77]. The best action is estimated well; the others are less accurate because they are rarely tried. The two methods had different training budgets, so this does not show which one is more sample-efficient.

![DQN training](figures/dqn_single_training.png)

## Part III: Two robots

### Task 7: Design

(a) Whether a move is safe depends on where B is, and the controller also chooses B's move. So A's position alone is not a Markov state.

(b) I concatenate one-hot(pA) and one-hot(pB) to get 50 inputs. No extra feature is needed to say whether a robot has arrived, because a robot at its goal never moves again.

(c) 5 × 5 = 25 joint actions, encoded as j = 5·aA + aB.

(d) One collision-free route (7 steps):

| t | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 |
|---|---|---|---|---|---|---|---|---|
| A | (2,0) | (2,1) | (2,2) | (2,3) | (2,4) | (2,4) | (2,4) | (2,4) |
| B | (2,4) | (1,4) | (1,3) | (1,3) | (2,3) | (2,2) | (2,1) | (2,0) |

(e) The door (2,2) only connects to (2,1) and (2,3), so the robots cannot pass each other there. B starts on A's goal, so B has to step aside to (1,3), (1,4), (3,3) or (3,4) and wait while A comes through. Alternatively, A can wait at (1,0), (1,1), (3,0) or (3,1) while B goes first.

**Movement rules.** Both moves are computed from the same old state. Wall and obstacle moves become stays, and a robot already at its goal stays put. A collision is either both robots proposing the same cell, or the two robots swapping cells. A collision gives −10 and ends the episode. Otherwise the reward is −0.1 − b + 5k + 5I.

| Old A, B | A | B | My prediction | Program |
|---|---|---|---|---|
| (2,1), (2,3) | right | left | both enter (2,2): same-cell collision, −10 | same |
| (2,1), (2,2) | right | left | swap collision, −10 | same |
| (2,1), (2,2) | right | right | A follows B into (2,2), B to (2,3), −0.1 | same |
| (2,1), (2,2) | up | wait | A to (1,1), B stays, −0.1 | same |

These checks also passed:

- Entering a waiting robot's cell is a collision.
- A robot at its goal stays there and does not get +5 again.
- A arriving gives +4.9; B arriving after it gives +9.9 and ends the episode.
- If both robots wait forever, the episode times out at 40 steps and is not counted as a success.

### Results

I used the Task 6 settings with 50 inputs and 25 outputs, and no planner or action filter.

| Run | Training success / collision / timeout (last 100 episodes) | Greedy from default start | Greedy, A (0,0), B (4,4) |
|---|---|---|---|
| seed 7, 60k (given) | 0.10 / 0.09 / 0.81 | timeout (A arrives, B waits at (1,3)) | timeout |
| seed 1, 60k | 0.86 / 0.03 / 0.11 | success, 10 steps | success, 12 steps |
| seed 2, 60k | 0.07 / 0.07 / 0.86 | timeout (B goes back and forth next to its goal) | timeout |
| seed 3, 60k | 0.05 / 0.13 / 0.82 | timeout (A waits at (4,0)) | timeout |
| seed 7, 150k | 0.98 / 0.02 / 0.00 | success, 8 steps | timeout |

The given run (seed 7, 60k) failed. Its success rate went up to about 45% and then dropped as collisions dropped (see below). The policy learned that waiting is safe: once one robot has arrived, a stalled episode scores +1.0, while a collision scores −10.

I checked the Q-values at the stuck states with `inspect_stuck.py`:

- **Seed 2, A home and B at (1,0).** "B down" finishes the task with +9.9, so 9.9 is the highest possible value there. The network gives "down" 8.63, but rates "right" at 11.35.
- **Seed 7, at its stuck state.** All values are around 10–11.
- **Seed 1 (successful), same state as seed 7.** The values are about 8.6, close to the true value.

So the failures come from overestimated Q-values in states that are rarely visited. This is not a bug in the environment or the loss: all the tests pass. Training seed 7 for longer (150k steps) fixed it.

![Two-robot training, seed 7, 60k](figures/dqn_two_training_seed7_60k.png)

Greedy rollout for seed 7, 150k steps:

```
 t   A       B       A action  B action  reward
 0   (2,0)   (2,4)
 1   (2,1)   (2,3)   right     left      -0.1
 2   (2,0)   (2,2)   left      left      -0.1
 3   (1,0)   (2,1)   up        left      -0.1
 4   (1,1)   (2,0)   right     left      +4.9
 5   (2,1)   (2,0)   down      up        -0.1
 6   (2,2)   (2,0)   right     up        -0.1
 7   (2,3)   (2,0)   right     up        -0.1
 8   (2,4)   (2,0)   right     down      +9.9
```

![Joint steps, seed 7, 150k](figures/dqn_two_frames_default_seed7_150k.png)

(a) It depends on the run. For seed 7 (150k), B went through the door first. For seed 1, A went first.

(b) For seed 7, A moved back to (2,0) and then to (1,0) and (1,1) while B passed, then came back through the door. For seed 1, B moved up to (1,4) and (0,4) while A passed. Both routes are a little longer than the 7-step route in (d).

(c) No. The seed 7 run with 60k steps never collides but still times out, because B never reaches its goal.

(d) There would be 5³ = 125 outputs and 75 inputs. The number of outputs grows as 5ⁿ with n robots.

## Task 8: Evaluation and reflection

| Measure | Q-table, one robot | DQN, one robot | DQN, two robots (given) | DQN, two robots (longer) |
|---|---|---|---|---|
| Budget and seed | 1,500 episodes (18,687 steps), seed 7 | 12,000 steps, seed 7 | 60,000 steps, seed 7 | 150,000 steps, seed 7 |
| Result | success | success | timeout | success |
| Steps | 4 | 4 | n/a | 8 |
| Invalid moves | 0 | 0 | 0 | 0 |

**Other starts, without retraining:**

- **One robot from (0,0).** Both the Q-table and the DQN reach the goal in 6 steps, which is the Manhattan distance. This works because ε-greedy training visited every free cell.
- **Two robots, A at (0,0) and B at (4,4).** Only seed 1 succeeds (12 steps). The seed 7 policies stall, because this start is far from the states they saw in training.
- Each result is one deterministic rollout, so repeating it would not give independent trials.
- I do not compare the one-robot and two-robot returns, because their rewards are defined differently.

**Reflection on using the LLM**

1. Before asking for code, I specified:
   - the MDP;
   - the state indexing and one-hot inputs;
   - all rewards;
   - termination vs. truncation;
   - tie-breaking;
   - the hyperparameters;
   - the joint-action encoding;
   - the collision rules;
   - that no planner or action filter be used.
2. I did not find any changed rewards, stopping rules or algorithm details; the tests check all of these. I made two interpretation choices myself:
   - An off-grid move by a robot already at its goal is not counted as invalid.
   - DQN starts learning once the buffer holds 500 transitions.
3. All the tests passed. They were written to catch common mistakes:
   - treating truncation as done;
   - using max Q instead of Q(s, a);
   - gradients reaching the target network;
   - repeated arrival rewards;
   - missing swap collisions.

   The real problems showed up in evaluation instead: the ε = 0 table failed from (0,0), and the given two-robot run stalled.

4. Yes. The replay buffer and target network are used as requested, and the loss test confirms that the target network gets no gradient.
5. I can explain all of these without the LLM:
   - `step` / `step_joint`
   - `epsilon_greedy`
   - `q_update`
   - `ReplayBuffer`
   - `td_targets`
   - `dqn_loss`
   - the training loop in `train_dqn`
6. What I changed, and how I checked it:
   - I simplified the test-mode `set_position` function; the environment tests pass.
   - I added the from-(0,0) check for the ε = 0 table, which showed it fails.
   - After the given two-robot run failed, I kept it and tried seeds 1–3 and a longer run. Seed 1 and seed 7 at 150k work.
   - I wrote `inspect_stuck.py`, which showed the overestimated Q-values.

**Optional: RLHF**

1. People would compare pairs of trajectories and say which one they prefer, for example one with fewer close calls or less waiting.
2. A reward model would predict a reward for each step, trained so that preferred trajectories get a higher total (Bradley–Terry model).
3. The DQN agent would then be trained on that learned reward instead of, or as well as, the hand-written one.

Editing the −10 collision penalty does not train a reward model. It is still a number I chose by hand. In RLHF, the reward function is learned from people's preferences.
