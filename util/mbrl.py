"""Plumbing of the model-based RL notebook: how wrong the learned model gets, and the curves.

The notebook learns a model of the dynamics of HalfCheetah and uses it to train SAC (MBPO). This
module holds what the notebook only calls: the error of the model against the length of a rollout
(`model_errors` and `plot_model_errors`), and learning curves against the real steps (`load_curves`
and `plot_curves`).
"""

import json

import matplotlib.pyplot as plt
import numpy as np
import torch

# The rollout lengths shown in the tables, and the longest rollout we follow.
LENGTHS = (1, 2, 5, 10, 20, 50)
MAX_LENGTH = LENGTHS[-1]
# Categorical colors, in a fixed order (a validated palette: distinct for color-blind readers too).
COLORS = ("#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647")
GRAY = "#8c8c8c"


@torch.no_grad()
def model_errors(model, env, agent=None, n_steps=1_500, n_starts=4_000, seed=0) -> dict:
    """How far the predictions of `model` drift from new real sequences, step after step.

    `model` is the notebook's ensemble: `model.step(states, actions)` predicts the next states with
    a random member per sample, and `model.models` are the members, each called as
    `member(states, actions)` and returning `(next_states, deltas)`.

    `env` is the vectorized environment with `NormalizeObservation`: we collect `n_steps` new vector
    steps in it, with the actions of `agent` (random actions if `agent` is None), with the
    normalization frozen, so that the states are in the units the model learned. Then, from
    `n_starts` states followed by `MAX_LENGTH` steps of the same episode, the model is rolled
    forward with the real actions and its own predictions.

    Returns, for every rollout length from 1 to `MAX_LENGTH`, the root-mean-square error of the
    predicted state, over the starts and the 17 numbers of the state. The states are normalized,
    so the unit is one standard deviation of each number. Three predictions:
      - "a random member per step": what MBPO does (`model.step`);
      - "one member followed alone": each member on its own, averaged over the members;
      - "nothing moves": the start state itself, the error of a model that predicts no change.
    """
    updating = env.update_running_mean
    env.update_running_mean = False
    states, _ = env.reset()
    S, A, S2, real = [], [], [], []
    resetting = np.zeros(env.num_envs, dtype=bool)
    for _ in range(n_steps):
        actions = env.action_space.sample() if agent is None else agent.act(states)
        next_states, _, terminateds, truncateds, _ = env.step(actions)
        S.append(states)
        A.append(actions)
        S2.append(next_states)
        real.append(~resetting)  # The step after an episode ends only resets the environment.
        resetting = terminateds | truncateds
        states = next_states
    env.update_running_mean = updating
    S, A, S2 = (torch.tensor(np.array(x), dtype=torch.float32) for x in (S, A, S2))  # (T, envs, .)
    real = torch.tensor(np.array(real))

    # A start (t, e) is good if the MAX_LENGTH steps from it are real steps of one episode.
    n_times = len(S) - MAX_LENGTH
    good = torch.ones(n_times, S.shape[1], dtype=torch.bool)
    for j in range(MAX_LENGTH):
        good &= real[j : j + n_times]
    starts = good.nonzero()
    generator = torch.Generator().manual_seed(seed)
    starts = starts[torch.randperm(len(starts), generator=generator)[:n_starts]]
    t0, e = starts[:, 0], starts[:, 1]

    random_member = S[t0, e]
    alone = [S[t0, e] for _ in model.models]
    errors = {"a random member per step": [], "one member followed alone": [], "nothing moves": []}
    rmse = lambda prediction, target: ((prediction - target) ** 2).mean().sqrt().item()
    for j in range(MAX_LENGTH):
        actions, target = A[t0 + j, e], S2[t0 + j, e]
        random_member = model.step(random_member, actions)
        alone = [member(state, actions)[0] for member, state in zip(model.models, alone)]
        errors["a random member per step"].append(rmse(random_member, target))
        errors["one member followed alone"].append(np.mean([rmse(s, target) for s in alone]))
        errors["nothing moves"].append(rmse(S[t0, e], target))
    return errors


def plot_model_errors(panels: dict):
    """Plots the results of `model_errors` side by side: `panels` maps a title to one of them.

    Also prints the errors at the rollout lengths of `LENGTHS`.
    """
    styles = {
        "a random member per step": dict(color=COLORS[0], lw=2),
        "one member followed alone": dict(color=COLORS[1], lw=2, ls="--"),
        "nothing moves": dict(color=GRAY, lw=2, ls=":"),
    }
    top = 1.15 * max(max(errors["nothing moves"]) for errors in panels.values())
    lengths = np.arange(1, MAX_LENGTH + 1)
    _, axes = plt.subplots(1, len(panels), figsize=(6 * len(panels), 3.8), squeeze=False)
    for ax, (title, errors) in zip(axes[0], panels.items()):
        for name, values in errors.items():
            ax.plot(lengths, values, label=name, **styles[name])
            if values[-1] > top:  # A curve that leaves the plot: say where it ends.
                ax.annotate(
                    f"{values[-1]:.1f} at {MAX_LENGTH}",
                    (MAX_LENGTH, top),
                    xytext=(-4, -12),
                    textcoords="offset points",
                    ha="right",
                    fontsize=8,
                    color="#444444",
                )
        ax.set_xscale("log")
        ax.set_xticks(LENGTHS, [str(n) for n in LENGTHS])
        ax.set_ylim(0, top)
        ax.set_xlabel("rollout length (steps)")
        ax.set_ylabel("error of the state (standard deviations)")
        ax.set_title(title, fontsize=10)
        ax.grid(color="#e6e6e6", lw=0.8)
        ax.legend(fontsize=8, frameon=False)
    plt.tight_layout()
    plt.show()

    for title, errors in panels.items():
        print(f"{title}. Error at rollout length " + ", ".join(str(n) for n in LENGTHS) + ":")
        for name, values in errors.items():
            print(f"  {name:28}" + "".join(f"{values[n - 1]:8.2f}" for n in LENGTHS))


def load_curves(path: str) -> dict:
    """Loads the learning curves saved by the notebook's authors (see the file's `about`).

    Returns a dictionary: arm (a label) -> seed -> list of (real steps, return) pairs, one per
    finished episode, as `MBPO` returns its scores.
    """
    with open(path) as file:
        saved = json.load(file)
    return {
        arm: {
            seed: list(zip(run["real_steps"], run["returns"]))
            for seed, run in content["runs"].items()
        }
        for arm, content in saved["arms"].items()
    }


def _waves(run) -> tuple[np.ndarray, np.ndarray]:
    """The mean return of the episodes that end at the same real step (one wave of the parallel
    environments), against that real step."""
    steps = np.array([s for s, _ in run])
    returns = np.array([r for _, r in run], dtype=float)
    ends = np.unique(steps)
    return ends, np.array([returns[steps == end].mean() for end in ends])


def plot_curves(curves: dict, your_run=None):
    """Plots learning curves against the real steps: a thin line per seed, a thick one for the mean.

    `curves` is what `load_curves` returns: arm -> seed -> list of (real steps, return) pairs. Every
    point is the mean return of the episodes that end at that real step. Runs may have different
    lengths (a run that reaches its solved score ends early): the thick line is the mean over all
    the seeds of an arm, so it ends where the shortest of them ends. `your_run`, if given, is one
    more such list (the scores of `MBPO`), drawn in black. Also prints, for every arm, the points
    of its thick line.
    """
    assert len(curves) <= len(COLORS), f"at most {len(COLORS)} arms"
    _, ax = plt.subplots(figsize=(9, 5))
    means = {}
    for color, (arm, runs) in zip(COLORS, curves.items()):
        waves = [_waves(run) for run in runs.values()]
        for ends, returns in waves:
            ax.plot(ends, returns, color=color, lw=1, alpha=0.4)
        common = sorted(set.intersection(*[set(ends) for ends, _ in waves]))
        mean = [np.mean([returns[list(ends).index(x)] for ends, returns in waves]) for x in common]
        runs_label = f"mean of {len(waves)} runs" if len(waves) > 1 else "one run"
        ax.plot(common, mean, color=color, lw=2.5, label=f"{arm} ({runs_label})")
        means[arm] = dict(zip(common, mean))
    if your_run is not None:
        ends, returns = _waves(your_run)
        ax.plot(ends, returns, color="black", lw=1.5, ls="--", marker="o", ms=4, label="your run")
    ax.xaxis.set_major_formatter(lambda x, _: f"{x:,.0f}")
    ax.set_xlim(left=0)
    ax.set_xlabel("real steps (the random steps included)")
    ax.set_ylabel("mean return of the episodes")
    ax.grid(color="#e6e6e6", lw=0.8)
    ax.legend(fontsize=9, frameon=False)
    plt.tight_layout()
    plt.show()

    print("Mean return over the seeds (real steps: return):")
    for arm, mean in means.items():
        points = [f"{x:,}: {y:.0f}" for x, y in mean.items()]
        print(f"  {arm}")
        for i in range(0, len(points), 5):
            print("    " + "; ".join(points[i : i + 5]))
