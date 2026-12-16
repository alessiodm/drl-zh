import gymnasium as gym
import imageio
import matplotlib.pyplot as plt
import numpy as np
import os
import pandas as pd
import random
import tempfile
import time
import torch
import moviepy
import warnings

from IPython.display import Image
from gymnasium.wrappers import RecordVideo

from pettingzoo.utils.env import AgentID, AECEnv
import pygame

from typing import Any, Callable, List, Optional, Tuple

# The device to use for PyTorch. Just defined here for convenience.
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
# The default random seed used in the lectures.
DEFAULT_RANDOM_SEED = 10


def init_random(env: gym.Env = None, seed=DEFAULT_RANDOM_SEED):
    """Initializes all the random generators used by frameworks to a default value.

    If `env` is specified, it sets also the env random generator and return the env itself. That is
    just a convenient setup for the notebooks, even if arguably not the best structured code setup.
    It seeds Python's `random`, NumPy, PyTorch (CPU and CUDA), the first reset of `env` and its
    action space (one per agent in PettingZoo); a `DataLoader` or sampler with its own generator
    needs its own seed.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.deterministic = True
    torch.manual_seed(seed)
    if env is not None:
        env.reset(seed=seed)
        if hasattr(env, "possible_agents"):  # PettingZoo: one action space per agent.
            for i, agent in enumerate(env.possible_agents):
                env.action_space(agent).seed(seed + i)
        else:
            env.action_space.seed(seed)
    return env


def epsilon_gen(eps_start=1.0, eps_decay=0.99999, eps_min=0.05):
    """Generator function for Ɛ and its decay (e.g., exploration via Ɛ-greedy policy)."""
    eps = eps_start
    while True:
        yield eps
        eps = max(eps * eps_decay, eps_min)


def show_gym_video_recording(name_prefix: str = "rl-video", folder: str = None):
    """Shows the recorded video of episode 0 of a gym environment."""
    if folder is None:
        folder = tempfile.gettempdir()
    video_file = os.path.join(folder, f"{name_prefix}-episode-0.mp4")
    video_clip = moviepy.VideoFileClip(video_file)
    gif_file = os.path.join(folder, f"{name_prefix}.gif")
    video_clip.write_gif(gif_file, fps=15, logger=None)
    video_clip.close()
    with open(gif_file, "rb") as f:
        return Image(f.read())


def plot_scores(scores, rolling_window=25, ylabel="Score", xlabel="Episode #"):
    """Plots training scores and their running average."""
    avgs = pd.Series(scores).rolling(rolling_window).mean()
    x = np.arange(len(scores))
    plt.figure("Scores")
    plt.plot(x, scores, label="Scores")
    plt.plot(x, avgs, "r", label="Running average")
    plt.ylabel(ylabel)
    plt.xlabel(xlabel)
    return plt.show()


def plot_qvalues(game):
    """Plots the highest Q value at each step of a game, given as a list of (highest Q value,
    reward) pairs, with a vertical line where a point is scored (green) or lost (red)."""
    max_q_values, rewards = zip(*game)
    plt.figure("Q values", figsize=(10, 3))
    plt.plot(max_q_values)
    for t in np.flatnonzero(rewards):
        plt.axvline(t, color="green" if rewards[t] > 0 else "red", alpha=0.5, linewidth=1)
    plt.plot([], [], color="green", label="Point scored")  # legend entries for the vertical lines
    plt.plot([], [], color="red", label="Point lost")
    plt.legend(loc="lower center", ncol=2)
    plt.ylabel("Highest Q value")
    plt.xlabel("Time step")
    return plt.show()


def plot_score_logs(logs: dict, solved_score=None):
    """Plots the average scores logged by several trainings, given as {label: [(step, score)]}."""
    plt.figure("Score logs", figsize=(10, 3))
    for label, log in logs.items():
        steps, scores = zip(*log)
        plt.plot(steps, scores, label=label)
    if solved_score is not None:
        plt.axhline(solved_score, color="black", linestyle=":", linewidth=1, label="Solved score")
    plt.legend()
    plt.ylabel("Average score")
    plt.xlabel("Global step")
    return plt.show()


def gym_simulation(
    env: str | gym.Env,
    agent=None,
    max_t=1_000,
    env_kwargs={},
    seed=DEFAULT_RANDOM_SEED,
    wrappers=None,
):
    """Runs a simulation of an agent in an initialized gym environment and plays the video.

    It calls `init_random` with `seed`, so it also re-seeds Python's `random`, NumPy and PyTorch:
    the code that runs after it continues from these seeds.
    """
    if isinstance(env, str):
        sim_env = gym.make(env, render_mode="rgb_array_list", **env_kwargs)
    else:
        assert (
            env.render_mode == "rgb_array_list"
        ), "The environment render_mode must be 'rgb_array_list'"
        if len(env_kwargs) > 0:
            warnings.warn("Custom env_kwargs are ignored b/c a fully-constructed env was passed.")
        sim_env = env
    if wrappers is not None:
        for wrapper in wrappers:
            sim_env = wrapper(sim_env)
    sim_env = init_random(sim_env, seed)
    with tempfile.TemporaryDirectory() as temp_dir:
        folder = os.path.join(temp_dir, "video")  # Not created yet: RecordVideo warns otherwise.
        sim_env = RecordVideo(sim_env, folder, lambda i: i == 0)
        state, _ = sim_env.reset(seed=seed)
        for _ in range(max_t):
            action = agent.act(state) if agent is not None else sim_env.action_space.sample()
            next_state, _, terminated, truncated, _ = sim_env.step(action)
            if terminated or truncated:
                break
            state = next_state
        sim_env.close()
        return show_gym_video_recording(folder=folder)


def plot_pendulum_actor_critic(actor, critic, seed=DEFAULT_RANDOM_SEED, n=121):
    """Plots a Pendulum-v1 critic's value of its actor's action and the actor's torque, over angle
    and angular velocity, with the noise-free episode from the start that `gym_simulation` uses."""
    theta, theta_dot = np.meshgrid(np.linspace(-np.pi, np.pi, n), np.linspace(-8, 8, n))
    states = np.stack([np.cos(theta), np.sin(theta), theta_dot], axis=-1).reshape(-1, 3)
    env, path = gym.make("Pendulum-v1"), []
    obs, _ = env.reset(seed=seed)
    with torch.no_grad():
        states = torch.tensor(states, dtype=torch.float32, device=DEVICE)
        values = critic(states, actor(states)).reshape(n, n).cpu().numpy()
        actions = actor(states).reshape(n, n).cpu().numpy()
        for _ in range(200):
            path.append((np.arctan2(obs[1], obs[0]), obs[2]))
            obs, *_ = env.step(actor(torch.tensor(obs, device=DEVICE)).cpu().numpy())
    env.close()
    path, extent = np.array(path), (-np.pi, np.pi, -8, 8)
    _, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    titles = ["Critic: $Q(s, \\mu(s))$", "Actor: torque $\\mu(s)$"]
    for ax, image, title, cmap in zip(axes, [values, actions], titles, ["viridis", "coolwarm"]):
        im = ax.imshow(image, origin="lower", extent=extent, aspect="auto", cmap=cmap)
        plt.colorbar(im, ax=ax)
        ax.plot(path[:, 0], path[:, 1], "w.", markersize=3)
        ax.plot(*path[0], "wo", markersize=7)
        ax.set(title=title, xlabel="angle (0 = upright)", ylabel="angular velocity")
    plt.tight_layout()
    return plt.show()


def pettingzoo_simulation(
    pettingzoo_env, agent=None, max_t=150, seed=DEFAULT_RANDOM_SEED, wrappers=None, **env_kwargs
):
    """Runs a simulation of an agent in a pettingzoo environment and plays the video."""
    sim_env = pettingzoo_env.env(render_mode="rgb_array", **env_kwargs)
    if wrappers is not None:
        for wrapper in wrappers:
            sim_env = wrapper(sim_env)
    sim_env = init_random(sim_env, seed)
    t = 0
    frames = []
    global_t = max_t * len(sim_env.agents)
    for agent_id in sim_env.agent_iter():
        obs, _, termination, truncation, _ = sim_env.last()
        if termination or truncation:
            action = None
        elif agent is not None:
            action = agent.eval_act(agent_id, obs)
        else:
            action = sim_env.action_space(agent_id).sample()
        sim_env.step(action)
        frame = sim_env.render()
        frames.append(frame)
        t += 1
        if t > global_t:
            break
    sim_env.close()
    with tempfile.TemporaryDirectory() as folder:
        imageio.mimsave(os.path.join(folder, "rl-video-episode-0.mp4"), frames, fps=15)
        return show_gym_video_recording(folder=folder)


# Simple types for PettingZoo play methods.
PzooState = Any
PzooAction = int
PolicyCallback = Callable[[PzooState], PzooAction]


def _pettingzoo_game_loop(
    env: AECEnv,
    player: AgentID,
    get_action_fn: Callable[[int, int], int],
    policy_callback: PolicyCallback,
):
    try:
        if player not in env.possible_agents:
            print(f"*** Invalid player. Available players: {env.possible_agents} ***")
            return
        for agent in env.agent_iter():
            ob, _, term, trunc, _ = env.last()
            ob["player"] = agent
            if term or trunc:
                action = None
                break
            else:
                mask = ob["action_mask"]
                if agent == player:
                    waiting = True
                    while waiting:
                        for event in pygame.event.get():
                            if event.type == pygame.QUIT:
                                return  # Closing the window ends the game.
                            elif event.type == pygame.MOUSEBUTTONDOWN:
                                mouse_x, mouse_y = pygame.mouse.get_pos()
                                action = get_action_fn(mouse_x, mouse_y)
                                if not mask[action]:
                                    continue
                                waiting = False
                        pygame.time.wait(10)  # Do not keep a CPU core busy while waiting.
                else:
                    if policy_callback is None:
                        mask = ob["action_mask"]
                        action = env.action_space(agent).sample(mask)
                    else:
                        # this is where you would insert your policy
                        action = policy_callback(ob)
                env.step(action)
    finally:
        time.sleep(2)
        env.close()
        pygame.quit()


def pettingzoo_tictactoe_play(player: AgentID, policy_callback: PolicyCallback = None, seed=None):
    """Play an interactive play of Tic-Tac-Toe, against a trained policy (if specified)."""
    from pettingzoo.classic import tictactoe_v3

    env: AECEnv = tictactoe_v3.env(render_mode="human")
    env.reset(seed=seed)

    # https://pettingzoo.farama.org/environments/classic/tictactoe/#action-space
    def get_action(x, y):
        width, height = pygame.display.get_surface().get_size()
        if x < width / 3:  # A column
            if y < height / 3:  # 3rd row
                return 0
            elif y > height / 3 * 2:  # 1st row
                return 2
            else:  # 2nd row
                return 1
        elif x > width / 3 * 2:  # C column
            if y < height / 3:  # 3rd row
                return 6
            elif y > height / 3 * 2:  # 1st row
                return 8
            else:  # 2nd row
                return 7
        else:  # B column
            if y < height / 3:  # 3rd row
                return 3
            elif y > height / 3 * 2:  # 1st row
                return 5
            else:  # 2nd row
                return 4

    _pettingzoo_game_loop(env, player, get_action, policy_callback)


def pettingzoo_connect4_play(player: AgentID, policy_callback: PolicyCallback = None, seed=None):
    """Play an interactive play of Connect4, against a trained policy (if specified)."""
    from pettingzoo.classic import connect_four_v3

    env: AECEnv = connect_four_v3.env(render_mode="human")
    env.reset(seed=seed)

    # https://pettingzoo.farama.org/environments/classic/connect_four/#action-space
    def get_action(x, y):
        width, _ = pygame.display.get_surface().get_size()
        col_size = width / 7
        return int(x / col_size)

    _pettingzoo_game_loop(env, player, get_action, policy_callback)


def check_grid_run(board: np.ndarray, player: int, n: int = 3) -> bool:
    """Check n-in-a-row patterns in a board for 'player'.
    Method used to check Tic-Tac-Toe and Connect4 winning scenarios."""
    rows, cols = board.shape

    # Define directions for checking: (row_delta, col_delta)
    directions = [
        (0, 1),  # Horizontal
        (1, 0),  # Vertical
        (1, 1),  # Diagonal (down-right)
        (1, -1),  # Diagonal (down-left)
    ]

    # Iterate through every cell on the board
    for r in range(rows):
        for c in range(cols):
            # If the current cell doesn't belong to the player, no line can start here
            if board[r, c] != player:
                continue

            # Check in all four directions from this cell
            for dr, dc in directions:
                count = 0
                for i in range(n):
                    curr_r, curr_c = r + i * dr, c + i * dc

                    # Check boundaries and if the piece belongs to the player
                    if (
                        0 <= curr_r < rows
                        and 0 <= curr_c < cols
                        and board[curr_r, curr_c] == player
                    ):
                        count += 1
                    else:
                        # Line broken or out of bounds
                        break

                if count == n:
                    return True  # Win found!

    return False  # No win found after checking all possibilities


class RLHF:
    """Convenient class of constants for the RLHF notebook."""

    PROMPTS = [
        # Generic starters
        "Once upon a time",
        "The story starts",
        "There once was",
        "It all started when",
        "Nobody knew why the",
        "The smallest creature decided to",
        "In a cozy little home lived",
        "The secret path led to",
        "One day, looking up at the sky,",
        "Down by the old fence,",
        "The smallest door in the house led to",
        # Forest / woodland
        "Deep in the shady forest,",
        "A rustle in the leaves meant",
        "The tallest tree in the wood was home to",
        "Following the mossy trail,",
        # Ocean / water
        "Far below the ocean waves lived",
        "A shiny fish swam quickly past",
        "On the sandy seabed,",
        "The tide pool was full of",
        "Floating gently on the water",
        # Savanna / grassland / desert
        "Across the savanna,",
        "Under the hot sun, searching for",
        "The lion stretched out near",
        "Hiding in the tall grass",
    ]

    # List of words associated with animals (lowercase)
    ANIMAL_WORDS = [
        "fox",
        "owl",
        "mule",
        "butterfly",
        "bug",
        "reindeer",
        "animal",
        "bird",
        "bee",
        "rabbit",
        "bunny",
        "lion",
        "mouse",
        "cat",
        "dog",
        "bear",
        "horse",
        "squirrel",
        "mice",
        "monkey",
        "tiger",
        "wolf",
        "frog",
        "rhinoceros",
        "giraffe",
        "elephant",
        "fish",
        "shark",
        "turtle",
        "crab",
        "dolphin",
        "coral",
        "snail",
        "whale",
        "duck",
        "octopus",
        "puppy",
        "penguin",
        "cheetah",
        "cub",
        "kitten",
        "chick",
        "lizard",
        "spider",
        "caterpillar",
        "worm",
    ]

    # List of words associated with humans/non-animals (lowercase)
    HUMAN_WORDS = [
        "girl",
        "boy",
        "man",
        "men",
        "woman",
        "women",
        "child",
        "children",
        "dad",
        "daddy",
        "mom",
        "mommy",
        "lady",
        "uncle",
        "aunt",
        "santa",
        "explorer",
        "she",
        "he",
        "his",
        "her",
        "person",
        "people",
        "king",
        "queen",
        "prince",
        "princess",
        "teacher",
        "doctor",
        "friend",
        "family",
        "benny",
        "bella",
        "daisy",
        "sarah",
        "susie",
        "sally",
        "sophie",
        "lily",
        "lucy",
        "mary",
        "sue",
        "mia",
        "lola",
        "molly",
        "jane",
        "jack",
        "timmy",
        "max",
        "tim",
        "sam",
        "billy",
    ]


# --------------------------------
# MiniGrid GoToObject for DTVLA
# -------------------------------


def _get_env_id(env: gym.Env) -> Optional[str]:
    spec = getattr(env, "spec", None)
    if spec is not None and getattr(spec, "id", None):
        return spec.id
    unwrapped = getattr(env, "unwrapped", None)
    spec = getattr(unwrapped, "spec", None) if unwrapped is not None else None
    if spec is not None and getattr(spec, "id", None):
        return spec.id
    return None


def _require_minigrid_goto_object_env(env: gym.Env) -> None:
    required_id = "MiniGrid-GoToObject-8x8-N2-v0"
    env_id = _get_env_id(env)
    if env_id != required_id:
        got = env_id or "unknown"
        raise ValueError(
            f"plan_minigrid_goto_object only supports '{required_id}', got '{got}'. "
            "Otherwise termination conditions and other configurations might be wrong."
        )


def _goto_object_position(env: gym.Env, mission: str) -> Optional[Tuple[int, int]]:
    """The cell of the object that a GoToObject mission names (e.g., 'go to the red key')."""
    color, obj_type = mission.lower().split()[-2:]
    grid = env.unwrapped.grid
    for x in range(grid.width):
        for y in range(grid.height):
            obj = grid.get(x, y)
            if obj is not None and obj.type == obj_type and obj.color == color:
                return (x, y)
    return None


def plan_minigrid_goto_object(env: gym.Env) -> List[int]:
    """Plans the shortest list of actions that brings the agent next to the object of its mission.

    The plan ends with `done`, the action that collects the reward next to the right object. It is
    a breadth-first search over the positions and the directions of the agent, so that turning
    counts as much as stepping forward; walls and objects are in the way. The search looks at the
    full grid: the planner knows where everything is, the agent does not.
    """
    _require_minigrid_goto_object_env(env)
    unwrapped = env.unwrapped
    grid, actions = unwrapped.grid, unwrapped.actions
    target = _goto_object_position(env, unwrapped.mission)
    if target is None:
        return []

    def next_to_target(x, y):
        return abs(x - target[0]) + abs(y - target[1]) == 1

    start = (int(unwrapped.agent_pos[0]), int(unwrapped.agent_pos[1]), int(unwrapped.agent_dir))
    steps = [(1, 0), (0, 1), (-1, 0), (0, -1)]  # MiniGrid directions: right, down, left, up.
    came_from = {start: None}
    queue = [start]
    while queue:
        pose = queue.pop(0)
        x, y, direction = pose
        if next_to_target(x, y):
            plan = [int(actions.done)]
            while came_from[pose] is not None:
                pose, action = came_from[pose]
                plan.append(action)
            return plan[::-1]
        moves = [
            ((x, y, (direction - 1) % 4), int(actions.left)),
            ((x, y, (direction + 1) % 4), int(actions.right)),
        ]
        ahead = (x + steps[direction][0], y + steps[direction][1])
        if 0 <= ahead[0] < grid.width and 0 <= ahead[1] < grid.height and grid.get(*ahead) is None:
            moves.append(((ahead[0], ahead[1], direction), int(actions.forward)))
        for next_pose, action in moves:
            if next_pose not in came_from:
                came_from[next_pose] = (pose, action)
                queue.append(next_pose)
    return []


def minigrid_other_mission(env: gym.Env) -> str:
    """The mission that names the other object of a GoToObject room (not the target)."""
    unwrapped = env.unwrapped
    for x in range(unwrapped.grid.width):
        for y in range(unwrapped.grid.height):
            obj = unwrapped.grid.get(x, y)
            if obj is not None and obj.type in ("key", "ball", "box"):
                if (obj.color, obj.type) != (unwrapped.target_color, unwrapped.targetType):
                    return f"go to the {obj.color} {obj.type}"
    raise ValueError("There is no other object in this room.")


def minigrid_next_to(env: gym.Env, mission: str) -> bool:
    """Whether the agent stands next to the object that `mission` names."""
    target = _goto_object_position(env, mission)
    if target is None:
        return False
    x, y = env.unwrapped.agent_pos
    return abs(int(x) - target[0]) + abs(int(y) - target[1]) == 1


class MiniGridFrames(gym.Wrapper):
    """Keeps a picture of the room for every step of the current episode, in `self.frames`."""

    def reset(self, **kwargs):
        result = self.env.reset(**kwargs)
        self.frames = [self.env.unwrapped.get_frame(tile_size=24)]
        return result

    def step(self, action):
        result = self.env.step(action)
        self.frames.append(self.env.unwrapped.get_frame(tile_size=24))
        return result


def plot_minigrid_views(env: gym.Env, obs: dict):
    """Shows the room from above and, next to it, what the agent sees: its 7x7 view."""
    unwrapped = env.unwrapped
    fig, axes = plt.subplots(1, 2, figsize=(7, 3.6))
    axes[0].imshow(unwrapped.get_frame(tile_size=32))
    axes[0].set_title("The room (the lighter area is in view)", fontsize=10)
    axes[1].imshow(unwrapped.get_frame(tile_size=32, agent_pov=True, highlight=False))
    axes[1].set_title("The agent's view (the agent is at the bottom)", fontsize=10)
    for ax in axes:
        ax.axis("off")
    fig.suptitle(f'"{obs["mission"]}"', fontsize=11)
    plt.tight_layout(rect=(0, 0, 1, 0.97))
    return plt.show()


def plot_episode_frames(frames: list, title: str = ""):
    """Shows the frames of an episode (see `MiniGridFrames`) one next to the other."""
    per_row = 8
    rows = (len(frames) + per_row - 1) // per_row
    fig, axes = plt.subplots(rows, per_row, figsize=(per_row * 1.4, rows * 1.55), squeeze=False)
    for i, ax in enumerate(axes.flat):
        ax.axis("off")
        if i < len(frames):
            ax.imshow(frames[i])
            ax.set_title(f"t = {i}", fontsize=8, pad=2)
    fig.suptitle(title, fontsize=10)
    plt.tight_layout(rect=(0, 0, 1, 0.97))
    return plt.show()


def plot_returns_by_distance(returns, distances):
    """Shows the returns of a dataset: how many episodes got which, and how the start matters."""
    returns, distances = np.asarray(returns), np.asarray(distances)
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.2))
    axes[0].hist(returns, bins=20, range=(0, 1), color="tab:blue")
    axes[0].set_xlabel("Return of the episode")
    axes[0].set_ylabel("Episodes")
    axes[0].set_title("Returns in the dataset", fontsize=10)
    values = sorted(set(distances.tolist()))
    axes[1].scatter(distances, returns, s=4, alpha=0.15, color="tab:blue")
    axes[1].plot(values, [returns[distances == d].mean() for d in values], "o-", color="tab:orange")
    axes[1].plot(values, [returns[distances == d].max() for d in values], "--", color="gray")
    axes[1].set_xlabel("Steps of the shortest plan from the start")
    axes[1].set_ylabel("Return")
    axes[1].set_title("Mean (orange) and best (dashed) by distance", fontsize=10)
    plt.tight_layout()
    return plt.show()


def plot_return_dial(targets, returns, lengths, twin_return, twin_length):
    """Shows what a return-conditioned policy collects for each target, and a twin without one."""
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.4))
    axes[0].plot([0, 1], [0, 1], ":", color="gray", label="achieved = desired")
    axes[0].plot(targets, returns, "o-", color="tab:blue", label="with the return token")
    axes[0].axhline(twin_return, color="tab:orange", label="twin (no return token)")
    axes[0].set_xlabel("Desired return")
    axes[0].set_ylabel("Mean return over the episodes")
    axes[0].set_ylim(0, 1)
    axes[0].legend(fontsize=8)
    axes[1].plot(targets, lengths, "o-", color="tab:blue")
    axes[1].axhline(twin_length, color="tab:orange")
    axes[1].set_xlabel("Desired return")
    axes[1].set_ylabel("Mean length of the episodes")
    plt.tight_layout()
    return plt.show()


def plot_match_map(env: gym.Env, obs: dict, scores):
    """Shows the room and, over the agent's view, how well each cell matches the mission.

    `scores` has one number for each of the 7x7 cells of the view, in the order of `obs["image"]`.
    """
    unwrapped = env.unwrapped
    scores = np.asarray(scores, dtype=np.float32).reshape(7, 7).T  # Rows of the picture are y.
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.6))
    axes[0].imshow(unwrapped.get_frame(tile_size=32))
    axes[0].set_title("The room", fontsize=10)
    axes[1].imshow(unwrapped.get_frame(tile_size=32, agent_pov=True, highlight=False))
    axes[1].set_title("The agent's view", fontsize=10)
    image = axes[2].imshow(scores, cmap="viridis")
    axes[2].set_title("Match of each cell with the mission", fontsize=10)
    fig.colorbar(image, ax=axes[2], fraction=0.046)
    for ax in axes:
        ax.set_xticks([])
        ax.set_yticks([])
    fig.suptitle(f'"{obs["mission"]}"', fontsize=11)
    plt.tight_layout(rect=(0, 0, 1, 0.97))
    return plt.show()


def minigrid_view_cell(obs: dict) -> Optional[int]:
    """Where the object of the mission is in the agent's view, if it is in view at all.

    Returns the index of its cell in the flattened 7x7 view (the order of `obs["image"]`).
    """
    from minigrid.core.constants import COLOR_TO_IDX, OBJECT_TO_IDX

    color, obj_type = obs["mission"].lower().split()[-2:]
    image = obs["image"]
    found = np.argwhere(
        (image[..., 0] == OBJECT_TO_IDX[obj_type]) & (image[..., 1] == COLOR_TO_IDX[color])
    )
    return int(found[0][0] * 7 + found[0][1]) if len(found) else None
