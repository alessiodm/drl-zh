"""The plumbing of the Dreamer notebook (16_DR3AM), on the `Pendulum-v1` environment.

The notebook builds the world model, imagination and the actor-critic. This module holds what is
around them: the environment, the buffer of real steps, an agent that acts in the real environment
with the model's state, the evaluation, and the plotting functions.

The notebook's objects are used through a few names only. The world model has `observe(batch,
state)`, `recurrent(h, z, action)`, `prior(h)`, `decoder` and `reward_head`; the actor maps the
features [h, z] to a Normal distribution, whose sample is squashed by tanh to give the action.
"""

import gymnasium as gym
import matplotlib.pyplot as plt
import numpy as np
import torch

from util.gymnastics import gym_simulation

ENV_NAME = "Pendulum-v1"
# An observation is (cos(angle), sin(angle), angular velocity), with angle 0 upright; an action is
# one number in [-1, 1], the torque divided by 2.
OBS_DIM, ACT_DIM = 3, 1
OBS_NAMES = ["cos(angle): height of the tip", "sin(angle): sideways", "angular velocity"]


def _rescale(env: gym.Env) -> gym.Env:
    """The actions of `Pendulum-v1`, rescaled from [-2, 2] to [-1, 1]."""
    return gym.wrappers.RescaleAction(env, np.float32(-1.0), np.float32(1.0))


def make_env() -> gym.Env:
    """`Pendulum-v1`, with the actions rescaled from [-2, 2] to [-1, 1]."""
    return _rescale(gym.make(ENV_NAME))


class StepBuffer:
    """Every real step, in the order it happened.

    Step t holds the observation o_t, the action that LED to it, the reward that came with it, and
    `first`: 1 if o_t started an episode (then action and reward are zero), 0 otherwise. It holds up
    to `capacity` steps: the notebook's trainings need about 10,000.
    """

    def __init__(self, capacity: int = 20_000, seed: int = 0):
        self.data = {
            "obs": np.zeros((capacity, OBS_DIM), np.float32),
            "action": np.zeros((capacity, ACT_DIM), np.float32),
            "reward": np.zeros(capacity, np.float32),
            "first": np.zeros(capacity, np.float32),
        }
        self.size, self.rng = 0, np.random.default_rng(seed)

    def add(self, obs, action, reward, first: bool):
        for key, value in zip(self.data, (obs, action, reward, float(first))):
            self.data[key][self.size] = value
        self.size += 1

    def sample(self, batch_size: int, length: int) -> dict:
        """`batch_size` windows of `length` consecutive steps, as tensors [batch_size, length, ...].

        A window may cross from one episode into the next: `first` says where.
        """
        start = self.rng.integers(0, self.size - length + 1, size=batch_size)
        index = start[:, None] + np.arange(length)[None]
        batch = {key: torch.as_tensor(value[index]) for key, value in self.data.items()}
        batch["first"][:, 0] = 1.0  # A window knows nothing of what came before it.
        return batch


def add_random_steps(buffer: StepBuffer, env: gym.Env, steps: int):
    """Adds `steps` steps of random actions to the buffer, starting a new episode at every end."""
    done = True
    for _ in range(steps):
        if done:
            obs, _ = env.reset()
            buffer.add(obs, np.zeros(ACT_DIM), 0.0, first=True)
        action = env.action_space.sample()
        obs, reward, terminated, truncated, _ = env.step(action)
        buffer.add(obs, action, reward, first=False)
        done = terminated or truncated


class DreamerAgent:
    """Acts in the real environment.

    At every step it shows the observation to the world model (`observe`, one step at a time) to
    bring the state (h, z) up to date, and asks the actor for an action in that state. With
    `explore=True`, z and the action are samples; otherwise they are the means of the posterior and
    of the policy.
    """

    def __init__(self, world_model, actor):
        self.world_model, self.actor = world_model, actor
        self.reset()

    def reset(self):
        """A new episode: the model's state is forgotten."""
        self.state, self.action, self.first = None, torch.zeros(1, 1, ACT_DIM), 1.0

    @torch.no_grad()
    def act(self, obs, explore: bool = False) -> np.ndarray:
        """Shows the observation `obs` to the model, and returns the action (a numpy array)."""
        step = {
            "obs": torch.as_tensor(obs, dtype=torch.float32).view(1, 1, OBS_DIM),
            "action": self.action,
            "first": torch.full((1, 1), self.first),
        }
        h, z, _, posterior = self.world_model.observe(step, self.state)
        z = z[:, -1] if explore else posterior.mean[:, -1]
        self.state, self.first = (h[:, -1], z), 0.0
        policy = self.actor(torch.cat(self.state, -1))
        action = torch.tanh(policy.sample() if explore else policy.mean)
        self.action = action[:, None]
        return action[0].numpy()


@torch.no_grad()
def _dream(world_model, h, z, actions=None, actor=None, steps=None):
    """From the state (h, z), the model runs on its own guesses (the mean of the prior).

    The actions are given (`actions`, one row per step), or chosen by the actor (its mean action)
    for `steps` steps. Returns the features [h, z] of the imagined states, one row per step.
    """
    feats = []
    for t in range(len(actions) if actions is not None else steps):
        action = (
            actions[t] if actions is not None else torch.tanh(actor(torch.cat([h, z], -1)).mean)
        )
        h = world_model.recurrent(h, z, action)
        z = world_model.prior(h).mean
        feats.append(torch.cat([h, z], -1))
    return torch.stack(feats)


@torch.no_grad()
def evaluate(agent: DreamerAgent, episodes: int = 10, seed: int = 10_000):
    """Plays `episodes` episodes with the agent's mean actions (seeds `seed`, `seed + 1`, ...).

    Returns two lists: the real return of each episode, and the return the agent imagined from the
    same start, with its model and its actor and no other observation, for as many steps.
    """
    env, real, imagined = make_env(), [], []
    for k in range(episodes):
        obs, _ = env.reset(seed=seed + k)
        agent.reset()
        total, steps, done = 0.0, 0, False
        while not done:
            action = agent.act(obs)
            if steps == 0:  # The state after the first observation: where the dream starts.
                start = agent.state
            obs, reward, terminated, truncated, _ = env.step(action)
            total, steps, done = total + float(reward), steps + 1, terminated or truncated
        feats = _dream(agent.world_model, *start, actor=agent.actor, steps=steps)
        real.append(total)
        imagined.append(float(agent.world_model.reward_head(feats).sum()))
    env.close()
    return real, imagined


@torch.no_grad()
def _dream_against_reality(world_model, agent, seed, context, horizon):
    """One real episode, with random actions (`agent=None`) or the agent's mean actions.

    The model sees its first `context` observations, then imagines the next `horizon` from the
    actions alone. Returns the real observations and the imagined ones, decoded.
    """
    env = make_env()
    obs, _ = env.reset(seed=seed)
    env.action_space.seed(seed)
    if agent is not None:
        agent.reset()
    observations, actions = [obs], []
    for _ in range(context + horizon - 1):
        action = env.action_space.sample() if agent is None else agent.act(obs)
        obs, _, _, _, _ = env.step(action)
        observations.append(obs)
        actions.append(np.asarray(action, dtype=np.float32))
    env.close()
    observations = torch.as_tensor(np.array(observations), dtype=torch.float32)
    actions = torch.as_tensor(np.array(actions))
    batch = {
        "obs": observations[None, :context],
        "action": torch.cat([torch.zeros(1, ACT_DIM), actions[: context - 1]])[None],
        "first": torch.eye(1, context),
    }
    h, z, _, _ = world_model.observe(batch)
    feats = _dream(world_model, h[:, -1], z[:, -1], actions=actions[context - 1 :, None])
    return observations.numpy(), world_model.decoder(feats)[:, 0].numpy()


def _angle_error(real, imagined):
    """The angle between the real pendulum and the imagined one, in degrees, for each step."""
    real_angle = np.arctan2(real[:, 1], real[:, 0])
    imagined_angle = np.arctan2(imagined[:, 1], imagined[:, 0])
    return np.degrees(np.abs(np.angle(np.exp(1j * (real_angle - imagined_angle)))))


def plot_dreams(world_model, agent: DreamerAgent = None, context: int = 5, horizon: int = 45):
    """Plots what the model imagines against what really happens, from the same actions.

    In every row the model is shown the first `context` observations of a real episode (gray),
    then it imagines the next `horizon` from the actions alone. The first row plays random actions;
    the second plays random actions too, or the agent's mean actions if an `agent` is given.

    It also prints the error of the imagined angle, 1, 5, 15 and 45 steps ahead, averaged over 20
    new episodes (with random actions, and with the agent's if given).
    """
    rows = [("random actions", None, 70_000)]
    rows.append(
        ("random actions", None, 70_001) if agent is None else ("the policy", agent, 70_002)
    )
    _, axes = plt.subplots(len(rows), OBS_DIM, figsize=(12, 2.4 * len(rows)), squeeze=False)
    for row, (label, actor, seed) in enumerate(rows):
        real, imagined = _dream_against_reality(world_model, actor, seed, context, horizon)
        steps = np.arange(len(real))
        for col in range(OBS_DIM):
            ax = axes[row][col]
            ax.axvspan(-0.5, context - 0.5, color="0.9")
            ax.plot(steps, real[:, col], color="black", linewidth=1.5, label="real")
            ax.plot(steps[context:], imagined[:, col], "--", color="tab:orange", label="imagined")
            if row == 0:
                ax.set_title(OBS_NAMES[col], fontsize=10)
            if row == len(rows) - 1:
                ax.set_xlabel("step")
        axes[row][0].set_ylabel(label)
    axes[0][0].legend(fontsize=8, loc="lower left")
    plt.suptitle(f"{context} real observations (gray), then the model imagines {horizon} steps")
    plt.tight_layout()
    plt.show()

    for label, actor in [("random actions", None)] + ([("the policy", agent)] if agent else []):
        errors = []
        for k in range(20):
            real, imagined = _dream_against_reality(
                world_model, actor, 80_000 + k, context, horizon
            )
            errors.append(_angle_error(real[context:], imagined))
        error = np.mean(errors, axis=0)
        ahead = ", ".join(f"{n} ahead {error[n - 1]:.0f}°" for n in (1, 5, 15, 45))
        print(f"Error of the imagined angle, {label}, 20 episodes, steps {ahead}")


def plot_returns(histories: dict):
    """Plots the evaluations of one or more trainings: `histories` maps a name to a list of
    {"step", "real", "imagined"}, as `train` returns it. Solid: the real return of the evaluation
    episodes; dashed: the return the agent imagined from the same starts."""
    plt.figure(figsize=(8, 4))
    for (name, history), color in zip(histories.items(), ["tab:blue", "tab:red", "tab:green"]):
        steps = [h["step"] for h in history]
        plt.plot(steps, [h["real"] for h in history], "o-", color=color, label=f"{name}: real")
        plt.plot(
            steps, [h["imagined"] for h in history], "--", color=color, label=f"{name}: imagined"
        )
    plt.xlabel("real steps")
    plt.ylabel("return of an episode (200 steps)")
    plt.legend(fontsize=8)
    plt.show()


def show_episode(agent: DreamerAgent):
    """Plays one episode with the agent's mean actions, and shows its video."""
    agent.reset()
    return gym_simulation(ENV_NAME, agent, wrappers=[_rescale])
