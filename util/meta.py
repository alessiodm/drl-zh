"""The plumbing of the meta-learning notebook.

Its first half plays two-armed bandits: a batch of bandits (`Bandits`), the bandit rules made by
hand that the notebook does not write, and their evaluation on fixed new bandits. Its second half
moves a point toward a goal it cannot see: the episodes (`rollout`), the goals, and the test of a
start on new goals. The figures of both halves are at the end.

Nothing here reads a variable of the notebook: what the notebook writes (a rule, the network, the
trial, the policy, the inner step) is passed in as an argument.
"""

import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.distributions import Beta

# A trial: 100 pulls of one bandit.
N_PULLS = 100
# Every evaluation of the first half uses the same 10,000 new bandits (for a given seed).
N_BANDITS = 10_000
EVAL_SEED = 1001

# The point with a hidden goal: 20 steps, each moves the point by at most 0.1 on each axis.
HORIZON = 20
MAX_ACTION = 0.1
# Goals are uniform in the square [-GOAL_RANGE, GOAL_RANGE]^2; the point starts at the origin.
GOAL_RANGE = 0.5
N_SUPPORT = 20  # The episodes of an inner step, at the test as in training.


# ------------------------------
# The first half: bandits
# ------------------------------


class Bandits:
    """A batch of two-armed bandits: arm i of bandit b pays 1 with probability `rates[b, i]`, else 0.

    The family: the two rates are uniform in [0, 1] and independent; with `linked=True` the rate of
    the second arm is one minus the rate of the first. `rates`, if given, sets the rates directly
    (shape (n, 2)). With a `seed`, the bandits have their own random generator, for their rates and
    for every pull: the same seed gives the same bandits, and the same luck to the same pulls.
    Without, they use torch's global generator (in training: new bandits every time).
    """

    def __init__(self, n: int = 1, linked: bool = False, seed: int = None, rates=None):
        self.generator = None if seed is None else torch.Generator().manual_seed(seed)
        if rates is not None:
            self.rates = torch.as_tensor(rates, dtype=torch.float32).reshape(-1, 2)
        elif linked:
            first = torch.rand(n, 1, generator=self.generator)
            self.rates = torch.cat([first, 1 - first], dim=1)
        else:
            self.rates = torch.rand(n, 2, generator=self.generator)

    def __len__(self):
        return len(self.rates)

    def pull(self, arms: torch.Tensor) -> torch.Tensor:
        """Pulls one arm of every bandit (`arms`: 0 or 1, shape (n,)); returns the rewards, 0 or 1."""
        rate = self.rates[torch.arange(len(self)), arms]
        return (torch.rand(len(self), generator=self.generator) < rate).float()

    def regret(self, arms: torch.Tensor) -> torch.Tensor:
        """The expected regret of every pull: the best rate of the bandit minus the rate of the arm
        pulled. `arms` has shape (..., n), one column per bandit; the result has the same shape."""
        return self.rates.max(dim=1).values - self.rates[torch.arange(len(self)), arms]


def play_rule(rule, bandits: Bandits, n_pulls: int = N_PULLS) -> torch.Tensor:
    """Plays a bandit rule on every bandit of `bandits`; returns the arms pulled, shape (n_pulls, n).

    `rule(wins, losses, t)` returns the arm to pull of every bandit (0 or 1, shape (n,)), from the
    counts of the wins and of the losses of each arm so far (shape (n, 2), starting at 0) and from
    the number `t` of pulls so far.
    """
    n = len(bandits)
    wins, losses = torch.zeros(n, 2), torch.zeros(n, 2)
    arms = []
    for t in range(n_pulls):
        arm = rule(wins, losses, t)
        reward = bandits.pull(arm)
        wins[torch.arange(n), arm] += reward
        losses[torch.arange(n), arm] += 1 - reward
        arms.append(arm)
    return torch.stack(arms)


def _either_arm(n: int) -> torch.Tensor:
    return torch.randint(0, 2, (n,))


def random_rule(wins, losses, t):
    """Pulls an arm at random."""
    return _either_arm(len(wins))


def greedy_rule(wins, losses, t):
    """Pulls the arm with the best average so far, counting one win and one loss before the first
    pull: an arm never pulled counts as 0.5, and a first loss puts it at 1/3, not at 0. Ties are
    broken at random."""
    average = (wins + 1) / (wins + losses + 2)
    tie = average[:, 0] == average[:, 1]
    return torch.where(tie, _either_arm(len(wins)), average.argmax(dim=1))


def epsilon_greedy_rule(epsilon: float):
    """ε-greedy (as in 02_RL): with probability `epsilon` an arm at random, otherwise greedy."""

    def rule(wins, losses, t):
        explore = torch.rand(len(wins)) < epsilon
        return torch.where(explore, _either_arm(len(wins)), greedy_rule(wins, losses, t))

    return rule


def ucb1_rule(c: float = 1.0):
    """UCB1 (Auer, Cesa-Bianchi and Fischer, 2002): each arm once, then the arm with the largest
    average + c * sqrt(2 ln t / n_i), where n_i is how often arm i was pulled. Auer's UCB1 has c = 1.
    """

    def rule(wins, losses, t):
        if t < 2:
            return torch.full((len(wins),), t, dtype=torch.long)
        pulls = wins + losses
        bonus = c * torch.sqrt(2 * np.log(t) / pulls)
        return (wins / pulls + bonus).argmax(dim=1)

    return rule


def linked_greedy_rule(wins, losses, t):
    """Greedy on the linked belief: for linked arms (rate of arm 2 = 1 - rate of arm 1), a win of arm
    1 and a loss of arm 2 are the same evidence that arm 1 is the better one. It pulls the arm that
    the evidence favors (at random if it is even).

    With linked arms every pull teaches as much, whichever arm is pulled: there is nothing to gain
    by exploring, and this rule is the best possible on this family (its regret is the lowest).
    """
    evidence = wins[:, 0] + losses[:, 1] - wins[:, 1] - losses[:, 0]
    return torch.where(evidence == 0, _either_arm(len(wins)), (evidence < 0).long())


def _mean_cumulative_regret(bandits: Bandits, arms: torch.Tensor) -> np.ndarray:
    """The mean over the bandits of the regret accumulated after each pull: shape (n_pulls,)."""
    return bandits.regret(arms).cumsum(dim=0).mean(dim=1).numpy()


def compare_rules(rules: dict, linked: bool = False, seed: int = EVAL_SEED) -> dict:
    """Plays every rule of `rules` (name -> rule) on the same 10,000 new bandits of the family, and
    prints the mean regret after 100 pulls. Returns name -> the mean regret after each pull."""
    results = {}
    for name, rule in rules.items():
        bandits = Bandits(N_BANDITS, linked, seed=seed)
        with torch.random.fork_rng(devices=[]):  # The rule's own coin flips: the same every time.
            torch.manual_seed(seed)
            arms = play_rule(rule, bandits)
        results[name] = _mean_cumulative_regret(bandits, arms)
        print(f"{name:<45} regret {results[name][-1]:5.2f}")
    return results


@torch.no_grad()
def evaluate_network(
    agent, play_trial, linked: bool = False, erase_memory: bool = False, seed: int = EVAL_SEED
) -> np.ndarray:
    """The test of a trained network: one trial on each of the same 10,000 new bandits as
    `compare_rules`, with frozen weights. `play_trial(agent, bandits, erase_memory=...)` is the
    trial of the notebook: its fourth output is the arms pulled. Prints the mean regret after 100
    pulls; returns the mean regret after each pull."""
    bandits = Bandits(N_BANDITS, linked, seed=seed)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        arms = play_trial(agent, bandits, erase_memory=erase_memory)[3]
    curve = _mean_cumulative_regret(bandits, arms)
    name = "network" + (", memory erased" if erase_memory else "")
    print(f"{name:<45} regret {curve[-1]:5.2f}")
    return curve


# ------------------------------
# The second half: a point with a hidden goal
# ------------------------------


def sample_goals(n: int, seed: int = None) -> torch.Tensor:
    """`n` goals, uniform in the square: shape (n, 2). With a `seed`, always the same goals."""
    generator = None if seed is None else torch.Generator().manual_seed(seed)
    return (2 * torch.rand(n, 2, generator=generator) - 1) * GOAL_RANGE


@torch.no_grad()
def rollout(policy, params: dict, goal: torch.Tensor, n_episodes: int, deterministic=False):
    """Plays `n_episodes` episodes at once, for one goal (shape (2,)).

    `policy(params, states)` is the policy of the notebook: a distribution over the actions of the
    states (shape (n_episodes, 2)). Every episode starts at the origin and lasts 20 steps; a step
    adds the action to the position, clipped to [-0.1, 0.1] on each axis, and its reward is minus
    the squared distance from the new position to the goal. `deterministic=True` plays the mean
    action instead of a sample.

    Returns (states, actions, rewards), of shapes (n_episodes, 20, 2), (n_episodes, 20, 2) and
    (n_episodes, 20): `actions[e, t]` is the action sampled in `states[e, t]` (before clipping).
    """
    state = torch.zeros(n_episodes, 2)
    states, actions, rewards = [], [], []
    for _ in range(HORIZON):
        distribution = policy(params, state)
        action = distribution.mean if deterministic else distribution.sample()
        next_state = state + action.clamp(-MAX_ACTION, MAX_ACTION)
        states.append(state)
        actions.append(action)
        rewards.append(-((next_state - goal) ** 2).sum(dim=-1))
        state = next_state
    return torch.stack(states, 1), torch.stack(actions, 1), torch.stack(rewards, 1)


def standing_still_return(goals: torch.Tensor) -> torch.Tensor:
    """The return of a point that stays at the origin: 20 times minus its squared distance to the
    goal. One per goal."""
    return -HORIZON * (goals**2).sum(dim=-1)


def oracle_return(goals: torch.Tensor) -> torch.Tensor:
    """The return of a point that sees the goal and walks straight to it, as fast as it can. One
    per goal."""
    position, total = torch.zeros_like(goals), torch.zeros(len(goals))
    for _ in range(HORIZON):
        position = position + (goals - position).clamp(-MAX_ACTION, MAX_ACTION)
        total -= ((position - goals) ** 2).sum(dim=-1)
    return total


def _path(policy, params: dict, goal: torch.Tensor):
    """The path of the mean action, from the origin (21 positions), and its return."""
    states, actions, rewards = rollout(policy, params, goal, 1, deterministic=True)
    last = states[0, -1] + actions[0, -1].clamp(-MAX_ACTION, MAX_ACTION)
    return torch.cat([states[0], last[None]]).numpy(), rewards.sum().item()


def _test_start(policy, inner_step, start: dict, alpha: float, goals: torch.Tensor, seed: int):
    """For every goal: the path of the start's mean action, then ONE inner step from the start on
    20 episodes of the goal, then the path of the adapted mean action. Returns a list of pairs
    (before, after), each a pair (path, return)."""
    tests = []
    with torch.random.fork_rng(devices=[]):  # The support episodes: the same every time.
        torch.manual_seed(seed)
        for goal in goals:
            params = {name: p.detach().requires_grad_() for name, p in start.items()}
            before = _path(policy, params, goal)
            support = rollout(policy, params, goal, N_SUPPORT)
            adapted = inner_step(params, support, alpha)
            tests.append((before, _path(policy, adapted, goal)))
    return tests


def evaluate_start(
    policy, inner_step, start: dict, alpha: float, goals: torch.Tensor, seed: int = EVAL_SEED
):
    """The test of a start on new goals. For every goal: the return of the start's mean action
    ("before"), then one inner step from the start, `inner_step(params, episodes, alpha)` as in the
    notebook, on 20 episodes of the goal, and the return of the adapted mean action ("after").

    Returns two arrays, before and after: one return per goal.
    """
    results = [(b[1], a[1]) for b, a in _test_start(policy, inner_step, start, alpha, goals, seed)]
    before, after = np.array(results).T
    return before, after


def compare_starts(policy, inner_step, starts: dict, alpha: float, goals: torch.Tensor):
    """Tests every start of `starts` (name -> parameters) on `goals` with the same step size
    `alpha`, and prints the mean return before and after one inner step, next to the two
    references: standing still and walking straight to the goal."""
    print(f"{'start':<38}{'before':>8}{'after one step':>16}")
    for name, start in starts.items():
        before, after = evaluate_start(policy, inner_step, start, alpha, goals)
        print(f"{name:<38}{before.mean():8.2f}{after.mean():16.2f}")
    print(f"{'(standing still)':<38}{standing_still_return(goals).mean():8.2f}")
    print(f"{'(walking straight to the goal)':<38}{oracle_return(goals).mean():8.2f}")


# ------------------------------
# Plotting utilities below
# ------------------------------


def plot_beliefs(rule, rates=(0.3, 0.7), after=(0, 5, 20, 100), seed: int = 0):
    """Plays `rule` on ONE bandit with the given rates, and plots the belief about the rate of each
    arm, Beta(wins + 1, losses + 1), after some of the pulls (`after`), with the true rates."""
    bandits = Bandits(rates=rates, seed=seed)
    wins, losses = torch.zeros(1, 2), torch.zeros(1, 2)
    counts = {0: (wins.clone(), losses.clone())}
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        for t in range(max(after)):
            arm = rule(wins, losses, t)
            reward = bandits.pull(arm)
            wins[0, arm] += reward
            losses[0, arm] += 1 - reward
            counts[t + 1] = (wins.clone(), losses.clone())
    x = torch.linspace(0.001, 0.999, 300)
    colors = ("tab:orange", "tab:blue")
    _, axes = plt.subplots(1, len(after), figsize=(4 * len(after), 3), sharey=True)
    for ax, t in zip(axes, after):
        w, l = counts[t]
        for i in range(2):
            density = Beta(w[0, i] + 1, l[0, i] + 1).log_prob(x).exp()
            n = int(w[0, i] + l[0, i])
            label = f"arm {i + 1}: {n} pulls, {int(w[0, i])} wins"
            ax.plot(x, density, color=colors[i], label=label)
            ax.axvline(rates[i], color=colors[i], linestyle=":", linewidth=1)
        ax.set_title(f"After {t} pulls", fontsize=10)
        ax.set_xlabel("rate")
        ax.legend(fontsize=8, loc="upper left")
    axes[0].set_ylabel("belief (density)")
    plt.tight_layout()
    plt.show()


def _styles(names) -> list:
    """The style of each curve: the networks thick (blue; red with the memory erased), Thompson
    sampling in black, the other rules in muted colors, in their order."""
    colors = ["gray", "tab:green", "tab:olive", "tab:purple", "tab:pink", "tab:brown", "tab:cyan"]
    dashes = [":", "--", "-.", (0, (5, 1, 1, 1)), (0, (3, 1)), (0, (1, 1)), (0, (6, 2))]
    styles, i = [], 0
    for name in names:
        if name.startswith("network"):
            color = "tab:red" if "erased" in name else "tab:blue"
            styles.append(dict(color=color, linewidth=2.5))
        elif name.startswith("Thompson"):
            styles.append(
                dict(color="black", linestyle=":" if "link" in name else "--", linewidth=1.8)
            )
        else:
            styles.append(dict(color=colors[i % 7], linestyle=dashes[i % 7], linewidth=1.5))
            i += 1
    return styles


def plot_regret(results: dict, title: str = ""):
    """Plots the mean regret accumulated after each pull, for every entry of `results` (name ->
    curve, as returned by `compare_rules` and `evaluate_network`): the lower, the better."""
    plt.figure(figsize=(9, 5))
    pulls = np.arange(1, N_PULLS + 1)
    for (name, curve), style in zip(results.items(), _styles(results)):
        plt.plot(pulls, curve, label=f"{name} ({curve[-1]:.2f})", **style)
    plt.ylim(0, 10)
    plt.xlabel("pull")
    plt.ylabel("mean regret so far")
    plt.title(title, fontsize=11)
    plt.legend(fontsize=8, loc="upper left")
    plt.grid(alpha=0.3)
    plt.show()


def plot_training(regrets: list, results: dict, window: int = 50):
    """Plots the mean regret of the trials of every update of a training (running average over
    `window` updates), with the regret of each rule of `results` as a horizontal line."""
    plt.figure(figsize=(9, 4.5))
    smooth = np.convolve(regrets, np.ones(window) / window, mode="valid")
    plt.plot(np.arange(window, len(regrets) + 1), smooth, color="tab:blue", label="network")
    for (name, curve), style in zip(results.items(), _styles(results)):
        style["linewidth"] = 1.0
        plt.axhline(curve[-1], label=f"{name} ({curve[-1]:.2f})", **style)
    plt.ylim(0, None)
    plt.xlabel("update")
    plt.ylabel("mean regret of a trial")
    plt.legend(fontsize=8, loc="upper right")
    plt.grid(alpha=0.3)
    plt.show()


@torch.no_grad()
def plot_trials(agent, play_trial, rates=((0.8, 0.2), (0.55, 0.45)), seed: int = 0):
    """Watches the network play one trial on a bandit with the given rates, for each pair of
    `rates`: the probability that it pulls arm 2 before each pull, the arm pulled and its reward.
    `play_trial(agent, bandits)` is the trial of the notebook (outputs: log-probabilities of the
    arms pulled, values, rewards, arms)."""
    _, axes = plt.subplots(len(rates), 1, figsize=(10, 2.4 * len(rates)), sharex=True)
    pulls = np.arange(1, N_PULLS + 1)
    for ax, pair in zip(np.atleast_1d(axes), rates):
        bandits = Bandits(rates=pair, seed=seed)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            logps, _, rewards, arms = play_trial(agent, bandits)
        p, arm, reward = logps[:, 0].exp(), arms[:, 0], rewards[:, 0]
        p_arm2 = torch.where(arm == 1, p, 1 - p).numpy()
        ax.plot(pulls, p_arm2, color="tab:blue", label="P(pull arm 2)")
        for won, color, marker in ((1, "tab:green", "o"), (0, "tab:red", "x")):
            mask = (reward == won).numpy()
            ax.scatter(
                pulls[mask],
                arm.numpy()[mask],
                s=14,
                color=color,
                marker=marker,
                label=f"reward {won}",
            )
        regret = bandits.regret(arms).sum().item()
        ax.set_title(
            f"arm 1 pays {pair[0]}, arm 2 pays {pair[1]}: regret {regret:.1f}", fontsize=10
        )
        ax.set_yticks([0, 0.5, 1], ["arm 1", "0.5", "arm 2"])
        ax.set_ylim(-0.1, 1.1)
        ax.legend(fontsize=8, loc="center right")
    ax.set_xlabel("pull")
    plt.tight_layout()
    plt.show()


def plot_trajectories(policy, inner_step, starts: dict, alpha: float, goals: torch.Tensor):
    """For every start of `starts` (one row each) and every goal (one column each): the path of the
    start's mean action (gray), and the path after one inner step on 20 episodes of the goal
    (blue). The goal is a red cross, the origin a black square."""
    rows, cols = len(starts), len(goals)
    _, axes = plt.subplots(rows, cols, figsize=(3 * cols, 3 * rows), squeeze=False)
    for row, (name, start) in zip(axes, starts.items()):
        tests = _test_start(policy, inner_step, start, alpha, goals, EVAL_SEED)
        for ax, goal, (before, after) in zip(row, goals, tests):
            ax.plot(*before[0].T, ".-", color="gray", markersize=3, linewidth=1, label="before")
            ax.plot(
                *after[0].T,
                ".-",
                color="tab:blue",
                markersize=3,
                linewidth=1.2,
                label="after one step",
            )
            ax.plot(*goal, "x", color="tab:red", markersize=10, markeredgewidth=2)
            ax.plot(0, 0, "s", color="black", markersize=5)
            ax.set_title(f"{before[1]:.2f} → {after[1]:.2f}", fontsize=9)
            ax.set_xlim(-0.8, 0.8)
            ax.set_ylim(-0.8, 0.8)
            ax.set_aspect("equal")
            ax.set_xticks([])
            ax.set_yticks([])
        row[0].set_ylabel(name, fontsize=10)
    axes[0, 0].legend(fontsize=7, loc="lower left")
    plt.tight_layout()
    plt.show()
