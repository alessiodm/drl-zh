# Manual Setup

For most students, the Dockerized workflow in the main [README](README.md) is the fastest path. This
document covers the manual alternative — useful if you prefer to run everything natively on your
host, don't have Docker available, or want full control over your editor and Python environment.

## Prerequisites

- **[uv](https://docs.astral.sh/uv/)** for Python and dependency management. It downloads
  **Python 3.14** for you if you don't have it (3.15 is not supported yet because `ray` and `ale-py`
  have no 3.15 wheels).
- **System libraries** for the environments:
  - Linux (Debian/Ubuntu): `build-essential libgl1 libegl1`
  - macOS: the Xcode Command Line Tools (Apple-clang)
  - Windows: use WSL2 and follow the Linux instructions

  Box2D is compiled from source during the install. The `swig` tool it needs is provided
  automatically at build time, so you only need the C/C++ compiler above.

## Python environment

One command creates `./.venv` and installs the locked dependencies. The default dependency set ships
with CUDA-capable PyTorch. If you don't have an NVIDIA GPU, pick the CPU-only variant instead — it
installs a ~200 MB torch wheel instead of ~2.5 GB.

```bash
# Install dependencies — pick ONE:
uv sync                                          # GPU / CUDA torch (the default)
uv sync --no-default-groups --group torch-cpu    # CPU-only torch

# Activate the environment:
source .venv/bin/activate
```

Both variants are pinned in the same `uv.lock`. If you prefer `uv run` over activating the venv, add
`--no-sync` (e.g., `uv run --no-sync jupyter notebook`): a plain `uv run` re-syncs the environment
to the default torch variant first.

## Register the Jupyter kernel

So VS Code's kernel picker shows the environment as `Python (drl-zh)`:

```bash
python -m ipykernel install --user \
    --name "drl-zh-env" --display-name "Python (drl-zh)"
```

## VS Code extensions

Install these from the VS Code marketplace to match the Dockerized environment:

| Extension                                                                                        | Publisher                   | Purpose                             |
| ------------------------------------------------------------------------------------------------ | --------------------------- | ----------------------------------- |
| [Python](https://marketplace.visualstudio.com/items?itemName=ms-python.python)                   | `ms-python.python`          | Python language support             |
| [Jupyter](https://marketplace.visualstudio.com/items?itemName=ms-toolsai.jupyter)                | `ms-toolsai.jupyter`        | Notebook UI + kernel picker         |
| [Black Formatter](https://marketplace.visualstudio.com/items?itemName=ms-python.black-formatter) | `ms-python.black-formatter` | Formatter matching `pyproject.toml` |

The notebooks' Mermaid diagrams need VS Code 1.121 or later, which renders them without an
extension; on an older VS Code, install
[Markdown Mermaid](https://marketplace.visualstudio.com/items?itemName=bierner.markdown-mermaid).

After the extensions are installed, point the Python extension at the venv: **Command Palette →
`Python: Select Interpreter` → `./.venv/bin/python`**.

## Running the notebooks

```bash
# From the repo root, with the venv activated:
jupyter notebook
# — or just open 00_Intro.ipynb in VS Code and run cells there.
```

Every notebook runs from the repository root: it imports `util` and opens files under
`solution/`. VS Code does this for you (`.vscode/settings.json`); Jupyter starts each notebook in
its own folder, so in a notebook of `solution/` run `%cd ..` first.

Your numbers will not match the saved outputs digit for digit. The notebooks fix their random
seeds, but the results still depend on your CPU and on how many threads PyTorch uses, and in RL a
small numerical difference early in training grows into a different run. Expect the same behavior
(the agent learns, in about as many episodes), not the same digits.

## Troubleshooting

- **`box2d-py` fails to build** — you're missing a C/C++ toolchain. See the system-libraries list
  above.
- **MuJoCo headless render errors** — set `MUJOCO_GL=egl` (Linux) or `MUJOCO_GL=glfw` (macOS) in
  your environment before running the notebook.
- **Kernel not visible in VS Code** — re-run the `ipykernel install` step above, then
  `Command Palette → Developer: Reload Window`.
- **`import torch` pulls in the wrong variant after `uv run`** — a plain `uv run` re-syncs to the
  default (CUDA) torch. Re-run the `uv sync` command you chose above, then use the activated venv or
  `uv run --no-sync`.
