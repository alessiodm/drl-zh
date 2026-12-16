"""A tiny 2D world for the generative policies notebook.

A point starts at the bottom of the plane and must reach a goal at the top, with a round pillar in
the way. Two scripted demonstrators show how: one always passes the pillar on its left, the other
on its right.

This module holds the plumbing of the notebook, so that the notebook itself can focus on the
policies: the world (`PointWorld`), the demonstrators (`collect_demos`), and the plotting functions.
"""

import numpy as np
import torch

import matplotlib.pyplot as plt

# The start: every point starts at (x, -1), with x uniform in [-START_SPREAD, START_SPREAD].
START = np.array([0.0, -1.0])
START_SPREAD = 0.05
# The goal: a disc at the top.
GOAL = np.array([0.0, 1.0])
GOAL_RADIUS = 0.1
# The pillar: a disc at the origin.
PILLAR_RADIUS = 0.3
# One step moves a point by STEP_SIZE * action, and actions have at most norm 1.
STEP_SIZE = 0.08
# Time limit of an episode.
MAX_STEPS = 60


class PointWorld:
    """N points moving at once: every array has one row per point.

    The state of a point is its position (x, y). An action is a 2D velocity: its norm is clipped
    to 1, and one step moves the point by `STEP_SIZE * action`. An episode ends when the point
    reaches the goal (success), when it touches the pillar (collision), or after `MAX_STEPS` steps.
    Points whose episode has ended stay where they are.

    The world remembers what happened (`positions`, `actions`, `success`, `collided`), so that after
    a rollout we can ask it for statistics and plot the paths.
    """

    def __init__(self, n: int = 500, seed: int = 0):
        self.n = n
        self.rng = np.random.default_rng(seed)
        self.reset()

    def reset(self) -> np.ndarray:
        """Puts all the points back at the start, and returns their states: shape (N, 2)."""
        x = self.rng.uniform(-START_SPREAD, START_SPREAD, self.n)
        self.state = np.stack([x, np.full(self.n, START[1])], axis=1)
        self.success = np.zeros(self.n, dtype=bool)
        self.collided = np.zeros(self.n, dtype=bool)
        self.steps = np.zeros(self.n, dtype=int)  # How many steps each point has taken.
        self.positions = [self.state.copy()]  # One entry per step: (N, 2).
        self.actions = []  # One entry per step: (N, 2).
        return self.state.copy()

    @property
    def done(self) -> np.ndarray:
        """Which episodes have ended (not counting the time limit): shape (N,)."""
        return self.success | self.collided

    def step(self, action: np.ndarray) -> np.ndarray:
        """Moves every point whose episode is still running, and returns the new states."""
        action = np.asarray(action, dtype=np.float64)
        action = action / np.maximum(np.linalg.norm(action, axis=1, keepdims=True), 1.0)
        running = ~self.done
        self.state[running] += STEP_SIZE * action[running]
        self.collided |= running & (np.linalg.norm(self.state, axis=1) < PILLAR_RADIUS)
        at_goal = np.linalg.norm(self.state - GOAL, axis=1) < GOAL_RADIUS
        self.success |= running & ~self.collided & at_goal
        self.steps += running
        self.actions.append(np.where(running[:, None], action, 0.0))
        self.positions.append(self.state.copy())
        return self.state.copy()

    # ----- Statistics, to be asked after a rollout. -----

    def success_rate(self) -> float:
        """Share of the episodes that reached the goal."""
        return float(self.success.mean())

    def left_rate(self) -> float:
        """Share of the episodes that passed the pillar on its left."""
        paths = np.stack(self.positions, axis=1)  # (N, T + 1, 2)
        above = paths[:, :, 1] >= 0.0  # Has the point passed the height of the pillar's center?
        first = above.argmax(axis=1)
        x_when_passing = paths[np.arange(self.n), first, 0]
        return float((above.any(axis=1) & (x_when_passing < 0) & ~self.collided).mean())

    def mean_steps(self) -> float:
        """Average number of steps of the episodes that reached the goal."""
        return float(self.steps[self.success].mean())

    def changes_of_mind(self) -> float:
        """Average number of times per episode that the point switches side below the pillar.

        Below the pillar a point that will pass on the left moves to the left, one that will pass
        on the right moves to the right: we count how often the action changes between the two.
        """
        paths = np.stack(self.positions, axis=1)[:, :-1]  # (N, T, 2)
        actions = np.stack(self.actions, axis=1)  # (N, T, 2)
        changes = np.zeros(self.n)
        for i in range(self.n):
            sideways = actions[i, paths[i, :, 1] < -PILLAR_RADIUS, 0]
            side = np.sign(sideways[np.abs(sideways) > 0.15])
            changes[i] = np.sum(side[1:] != side[:-1])
        return float(changes.mean())


# ------------------------------
# The demonstrators
# ------------------------------


def collect_demos(n_episodes: int = 300, seed: int = 0, wide_right: bool = False) -> list:
    """Collects demonstrations from the two scripted demonstrators.

    Each demonstrator steers the point toward a spot beside the pillar (on its own side: half of
    the demonstrations pass left, half right), then toward the goal. Every demonstration has its
    own spot, and a bit of noise on every action: no two demonstrations are the same.

    With `wide_right=True` the demonstrator that passes on the right stays further away from the
    pillar: its way to the goal is longer.

    Returns a list of episodes. Each episode is a tuple `(states, actions)` of arrays of shape
    (T, 2), where T is the length of the episode: `actions[t]` is what was done in `states[t]`.
    """
    n = 2 * n_episodes  # A few demonstrations fail (noise!) and are dropped: collect some spare.
    world = PointWorld(n, seed=seed)
    rng, state = world.rng, world.state.copy()
    side = np.where(rng.random(n) < 0.5, -1.0, 1.0)  # -1: passes left, +1: passes right.
    distance = np.where((side > 0) & wide_right, 1.0, 0.6)
    spot = np.stack([side * distance, np.zeros(n)], axis=1) + rng.uniform(-0.1, 0.1, (n, 2))
    passed = np.zeros(n, dtype=bool)
    for _ in range(MAX_STEPS):
        # Once it is as high as its spot, the point heads to the goal.
        passed |= state[:, 1] >= spot[:, 1]
        direction = np.where(passed[:, None], GOAL[None, :], spot) - state
        action = direction / np.maximum(np.linalg.norm(direction, axis=1, keepdims=True), 1e-8)
        action += 0.1 * rng.normal(size=(n, 2))
        state = world.step(action)

    positions = np.stack(world.positions, axis=1)  # (N, MAX_STEPS + 1, 2)
    actions = np.stack(world.actions, axis=1)  # (N, MAX_STEPS, 2)
    demos = []
    for i in np.flatnonzero(world.success)[:n_episodes]:
        length = world.steps[i]
        demos.append(
            (positions[i, :length].astype(np.float32), actions[i, :length].astype(np.float32))
        )
    assert len(demos) == n_episodes, "Not enough successful demonstrations."
    return demos


# ------------------------------
# Plotting utilities below
# ------------------------------


def _draw_world(ax, zoom: bool = False):
    """Draws the pillar and the goal on a matplotlib axis."""
    ax.add_patch(plt.Circle((0, 0), PILLAR_RADIUS, color="dimgray"))
    ax.add_patch(plt.Circle(GOAL, GOAL_RADIUS, color="limegreen", alpha=0.6))
    ax.set_xlim((-0.75, 0.75) if zoom else (-1.25, 1.25))  # Zoom: the area in front of the pillar.
    ax.set_ylim((-1.1, -0.2) if zoom else (-1.15, 1.15))
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])


def plot_demos(demos: list, title: str = "Demonstrations"):
    """Plots the demonstrations: those that pass left in one color, the others in another."""
    _, ax = plt.subplots(figsize=(4, 4))
    _draw_world(ax)
    for states, _ in demos[:100]:
        color = "tab:orange" if states[len(states) // 2, 0] < 0 else "tab:purple"
        ax.plot(states[:, 0], states[:, 1], color=color, linewidth=0.7, alpha=0.4)
    ax.set_title(title, fontsize=10)
    plt.show()


def plot_rollouts(worlds: dict):
    """Plots the paths of some rollouts side by side: `worlds` maps a title to a `PointWorld`.

    Episodes that ended in the pillar are drawn in red.
    """
    _, axes = plt.subplots(1, len(worlds), figsize=(4 * len(worlds), 4), squeeze=False)
    for ax, (title, world) in zip(axes[0], worlds.items()):
        _draw_world(ax)
        paths = np.stack(world.positions, axis=1)
        for i in range(min(world.n, 60)):
            color = "tab:red" if world.collided[i] else "tab:blue"
            ax.plot(paths[i, :, 0], paths[i, :, 1], color=color, linewidth=0.7, alpha=0.4)
        ax.set_title(f"{title}: {world.success_rate():.0%} reach the goal", fontsize=10)
    plt.show()


@torch.no_grad()
def _flow_path(net, state: torch.Tensor, dim: int, n: int, steps: int = 10) -> np.ndarray:
    """Follows the velocity `net(x, t, state)` from noise, and returns all the points on the way.

    Shape of the result: (steps + 1, n, dim). The first entry is the noise, the last the samples.
    """
    states = state.repeat(n, 1)
    x = torch.randn(n, dim, generator=torch.Generator().manual_seed(0))
    path = [x.clone()]
    for i in range(steps):
        t = torch.full((n, 1), i / steps)
        x = x + net(x, t, states) / steps
        path.append(x.clone())
    return torch.stack(path).numpy()


@torch.no_grad()
def plot_velocity_field(net, states: torch.Tensor, actions: torch.Tensor, answer=None):
    """Plots what a flow policy for ONE action has learned, for a point at the start.

    `net(x, t, state)` is the velocity network: `x` are noisy actions (B, 2), `t` times (B, 1) and
    `state` states (B, 2). `states` and `actions` are the demonstrations, to show the actions that
    were demonstrated near the start. `answer`, if given, is the action of a regression policy.

    Three panels show the velocity field in the plane of the actions at times 0, 0.5 and 0.9, with
    some samples on their way from noise to an action. The last panel shows their whole journey.
    """
    start = torch.tensor(START, dtype=torch.float32)[None, :]
    near = (states - start).norm(dim=1) < 0.1  # The demonstrated actions near the start.
    demonstrated = actions[near].numpy()
    path = _flow_path(net, start, dim=2, n=60)

    limit = 2.2
    grid = np.stack(np.meshgrid(np.linspace(-limit, limit, 15), np.linspace(-limit, limit, 15)), -1)
    grid = torch.tensor(grid.reshape(-1, 2), dtype=torch.float32)
    _, axes = plt.subplots(1, 4, figsize=(16, 4))
    for ax, t in zip(axes, (0.0, 0.5, 0.9)):
        velocity = net(grid, torch.full((len(grid), 1), t), start.repeat(len(grid), 1)).numpy()
        ax.quiver(grid[:, 0], grid[:, 1], velocity[:, 0], velocity[:, 1], color="gray")
        samples = path[int(round(t * 10))]
        ax.scatter(
            samples[:, 0], samples[:, 1], s=12, color="tab:blue", label=f"samples at t = {t}"
        )
        ax.set_title(f"Velocity field at t = {t}", fontsize=10)
    ax = axes[3]
    for i in range(path.shape[1]):
        ax.plot(path[:, i, 0], path[:, i, 1], color="tab:blue", linewidth=0.6, alpha=0.5)
    ax.scatter(path[-1, :, 0], path[-1, :, 1], s=12, color="tab:blue", label="samples at t = 1")
    if answer is not None:
        answer = np.asarray(answer).reshape(-1)
        ax.plot(answer[0], answer[1], "rx", markersize=12, markeredgewidth=3, label="regression")
    ax.set_title("From noise to an action", fontsize=10)
    for ax in axes:
        ax.scatter(
            demonstrated[:, 0],
            demonstrated[:, 1],
            s=8,
            color="tab:green",
            alpha=0.4,
            label="demonstrated",
        )
        ax.set_xlim(-limit, limit)
        ax.set_ylim(-limit, limit)
        ax.set_aspect("equal")
        ax.legend(fontsize=7, loc="lower center")
    plt.show()


@torch.no_grad()
def plot_chunks_from_noise(net, horizon: int, answer=None):
    """Plots chunks of a flow policy on their way from noise, for a point at the start.

    `net(x, t, state)` is the velocity network of a policy that answers with a chunk of `horizon`
    actions: `x` has shape (B, 2 * horizon). A chunk is a short path, so we can draw it in the
    world: four panels show 40 of them at times 0, 0.3, 0.6 and 1. `answer`, if given, is the chunk
    of a regression policy: a last panel then shows it, next to what ONE step from noise gives.
    """
    start = torch.tensor(START, dtype=torch.float32)[None, :]
    path = _flow_path(net, start, dim=2 * horizon, n=40)

    def draw(ax, chunks, **kwargs):
        steps = chunks.reshape(len(chunks), -1, 2)
        steps = steps / np.maximum(np.linalg.norm(steps, axis=-1, keepdims=True), 1.0)
        points = START + np.cumsum(STEP_SIZE * steps, axis=1)
        for p in points:
            ax.plot(np.append(START[0], p[:, 0]), np.append(START[1], p[:, 1]), **kwargs)

    panels = 4 if answer is None else 5
    _, axes = plt.subplots(1, panels, figsize=(4 * panels, 2.6))
    for ax, i in zip(axes[:4], (0, 3, 6, 10)):
        _draw_world(ax, zoom=True)
        draw(ax, path[i], color="tab:blue", linewidth=0.8, alpha=0.6)
        ax.set_title(f"40 chunks at t = {i / 10}", fontsize=10)
    if answer is not None:
        ax = axes[4]
        _draw_world(ax, zoom=True)
        one_step = (
            path[0] + net(torch.tensor(path[0]), torch.zeros(40, 1), start.repeat(40, 1)).numpy()
        )
        draw(ax, one_step, color="tab:blue", linewidth=0.8, alpha=0.4)
        draw(ax, np.asarray(answer).reshape(1, -1), color="tab:red", linewidth=2.5)
        ax.set_title("One step from noise (blue), regression (red)", fontsize=10)
    plt.show()


def plot_advantages(demos: list, advantages: torch.Tensor):
    """Plots where the advantage is: every state of the demonstrations, colored by its advantage.

    `advantages` has one row per state, in the order of the demonstrations. The demonstrations that
    pass left are drawn in one panel, those that pass right in another.
    """
    states = np.concatenate([s for s, _ in demos])
    left = np.concatenate([np.full(len(s), s[len(s) // 2, 0] < 0) for s, _ in demos])
    advantages = np.asarray(advantages).reshape(-1)
    fig, axes = plt.subplots(1, 2, figsize=(9, 4))
    for ax, mask, side in ((axes[0], left, "left"), (axes[1], ~left, "right")):
        _draw_world(ax)
        points = ax.scatter(
            states[mask, 0],
            states[mask, 1],
            c=advantages[mask],
            s=4,
            cmap="coolwarm",
            vmin=-0.5,
            vmax=0.5,
        )
        ax.set_title(f"Advantage of the chunks that pass {side}", fontsize=10)
    fig.colorbar(points, ax=axes)
    plt.show()
