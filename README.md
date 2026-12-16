# Deep Reinforcement Learning: Zero to Hero!

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Python 3.14.x](https://img.shields.io/badge/python-3.14.x-blue.svg)](https://www.python.org/downloads/)
[![Code style: black](https://img.shields.io/badge/code%20style-black-000000.svg)](https://github.com/psf/black)

Welcome to [drlzh.ai](https://drlzh.ai): a hands-on deep reinforcement learning course where you
build the algorithms, not just read about them.

<p align="center">
  <img src="assets/drlzh-splash.gif" width="75%">
</p>

Start from MDPs and tabular RL, then work your way to the algorithms behind Atari agents,
continuous-control robots, AlphaZero-style planning, RLHF for language models, Decision
Transformers, VLA-style and flow-matching policies, world models, Dreamer, and meta-learning.

If you have built a language model from scratch, this is the other half of the story: the RL that
fine-tunes it (`12_LLM`), and the RL behind agents that play games, plan, and control robots.

The root notebooks are the exercise track: code is intentionally replaced with guided `TODO`
sections. The [`solution/`](solution/) notebooks contain the complete, runnable versions, so you can
unblock yourself without leaving the course. An AI coding assistant can also be your tutor:
[`AGENTS.md`](AGENTS.md) tells it to give hints before answers and to leave the code to you.

## Curriculum

| Notebooks          | Track                                 | You build                                                                             |
| ------------------ | ------------------------------------- | ------------------------------------------------------------------------------------- |
| `00`-`07`          | Foundations                           | MDPs, tabular RL, DQN, REINFORCE, A2C, DDPG, TD3, SAC, PPO                            |
| `08`, `09`, `17`   | Breaking the foundations' assumptions | RND curiosity, MADDPG and MA-PPO for several agents, RL² and MAML                     |
| `10` → `13` → `18` | From logged data to robot policies    | BC and IQL, a Decision Transformer that reads its mission (a Nano-VLA), flow matching |
| `11`, `15` → `16`  | Models of the world                   | MCTS and AlphaZero self-play, MBPO with SAC, Dreamer                                  |
| `12`               | RL for language models                | RLHF with PPO, DPO and GRPO on a small language model                                 |
| `14`               | From notebook to system               | TensorBoard, checkpointing, debugging, multiple seeds, Ray, Optuna                    |
| `19`               | Wrap-up                               | The frontiers beyond the course                                                       |

The foundations are meant to be done in order. After them, pick whichever track grabs you; the
arrows mark the notebooks that build on each other: `13` builds on `10`, `18` on `10` and `13`, and
`16` on `15`. `07_Next` maps the tracks, and `19_EOF` closes the course with the frontiers
beyond it.

## Quick Start

The recommended setup is Docker: it gives you code-server, the notebooks, Python `>=3.14,<3.15`, the
Jupyter kernel, and dependencies in one reproducible workspace.

1. Install Docker and Git, then clone this repository and `cd` into it.
2. On Linux/macOS, run `printf "UID=$(id -u)\nGID=$(id -g)\n" > .env` so files are owned by you.
3. Start the default environment:

   ```bash
   docker compose up --build -d
   ```

4. Open `http://localhost:8080` in a Chromium-based browser.
5. Open `00_Intro.ipynb` to begin; the first TODOs are in `01_MDP.ipynb`.

For NVIDIA GPU access, use:

```bash
docker compose -f docker-compose.yml -f docker-compose.gpu.yml up --build -d
```

For a smaller CPU-only image, use:

```bash
docker compose -f docker-compose.yml -f docker-compose.cpu.yml up --build -d
```

In the container, TensorBoard (`tensorboard --logdir=runs` in code-server's terminal, for
`14_PROD`) is at `http://localhost:8080/proxy/6006/`.

No clone at all: the published image has the CPU environment and the course in one (amd64 and
arm64). Your work stays in the `drlzh` volume.

```bash
docker run -d --name drlzh -p 127.0.0.1:8080:8080 \
    -v drlzh:/home/coder/project ghcr.io/alessiodm/drl-zh
```

To update, `docker pull ghcr.io/alessiodm/drl-zh`, `docker rm -f drlzh`, run the same command
again, then `git pull` in code-server's terminal for the new notebooks.

Prefer a native setup? See [MANUAL.md](MANUAL.md) for Python, uv, and VS Code instructions.

## Prerequisites

You should be comfortable with Python, PyTorch basics, and the usual math behind ML: probability,
statistics, linear algebra, and derivatives. The notebooks teach the RL, but they assume you can
read and modify real training code.

## License

MIT. See [LICENSE](LICENSE).
