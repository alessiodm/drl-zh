# syntax=docker/dockerfile:1.6

# Base image. Defaults to the GPU-capable CUDA image.
# For a small CPU-only image, docker-compose.cpu.yml sets BASE_IMAGE to
# `ubuntu:24.04` together with TORCH_VARIANT=cpu.
ARG BASE_IMAGE=nvidia/cuda:12.9.1-runtime-ubuntu24.04

# Stage `dev`: the environment. docker-compose.yml builds it and mounts the
# repository on /home/coder/project.
FROM ${BASE_IMAGE} AS dev

ARG UID=1000
ARG GID=1000
ARG CODE_SERVER_VERSION=4.150.0
# The architecture being built (amd64 or arm64, set by BuildKit): code-server's
# release tarballs use the same names.
ARG TARGETARCH
# TORCH_VARIANT selects which PyTorch flavor uv installs from the single uv.lock:
#   cuda (default) → `torch` dependency group, wheel from PyPI (CUDA bundle)
#   cpu            → `torch-cpu` dependency group, wheel from the pytorch-cpu
#                    index (~2 GB smaller)
# Paired with BASE_IMAGE in docker-compose.cpu.yml.
ARG TORCH_VARIANT=cuda

ENV DEBIAN_FRONTEND=noninteractive

# System packages:
#   build-essential        - gymnasium[box2d] builds Box2D from source
#                            (pyproject.toml provides the swig it needs)
#   libgl1, libegl1        - EGL loader for PyOpenGL / MuJoCo headless render
#                            (real GL libs come from the NVIDIA container runtime
#                            via NVIDIA_DRIVER_CAPABILITIES=graphics)
#   libglib2.0-0t64        - OpenCV, for the Atari preprocessing in 03_DQN
RUN apt-get update && \
    apt-get install -y --no-install-recommends \
    build-essential \
    libgl1 \
    libegl1 \
    libglib2.0-0t64 \
    ca-certificates \
    curl \
    wget \
    git \
    tar \
    xz-utils \
    sudo && \
    rm -rf /var/lib/apt/lists/*

# Install uv (fast Python installer + venv manager, replacing Miniconda).
# Pinned, so that a later uv release cannot change how uv.lock is read.
COPY --from=ghcr.io/astral-sh/uv:0.13.15 /uv /uvx /usr/local/bin/

# Install uv-managed Python under /opt (world-readable) instead of the default
# ~/.local/share/uv/python. Otherwise the venv's `python` symlink points into
# /root/ which is mode 700 and unreadable by the non-root `coder` runtime user.
ENV UV_PYTHON_INSTALL_DIR=/opt/uv-python

# Create the project venv at /opt/drl-env. uv downloads and pins Python itself,
# so we don't rely on the base image's Python at all.
RUN uv venv --python 3.14 --seed /opt/drl-env

# Put the venv on PATH so `python`, `pip`, etc. resolve to it without needing
# per-layer activation.
ENV VIRTUAL_ENV=/opt/drl-env
ENV PATH="/opt/drl-env/bin:${PATH}"

# Point `uv sync` at the venv created above (instead of ./.venv), and copy
# files out of the BuildKit cache mount rather than hardlinking across
# filesystems.
ENV UV_PROJECT_ENVIRONMENT=/opt/drl-env \
    UV_LINK_MODE=copy

WORKDIR /app

# One pyproject.toml and one lockfile cover both torch variants.
COPY pyproject.toml uv.lock ./

# Install the locked dependencies straight into /opt/drl-env. TORCH_VARIANT
# picks the dependency group (see pyproject.toml). `--locked` fails the build
# if uv.lock is out of date with pyproject.toml instead of silently
# re-resolving; `--inexact` keeps the pip that `uv venv --seed` installed, so
# `pip install` still works inside the container. The BuildKit cache mount
# preserves downloaded wheels across rebuilds (torch alone is ~2.5 GB for the
# CUDA variant - we do not want to re-download it on every retry).
RUN --mount=type=cache,target=/root/.cache/uv \
    if [ "${TORCH_VARIANT}" = "cpu" ]; then \
        uv sync --locked --inexact --no-default-groups --group torch-cpu; \
    else \
        uv sync --locked --inexact; \
    fi

# Register the kernel so VS Code Jupyter sees it as "Python (drl-zh)".
RUN python -m ipykernel install --prefix=/usr/local \
    --name "drl-zh-env" --display-name "Python (drl-zh)"

# Runtime env for rendering + GPU graphics + matplotlib cache location.
# UV_NO_SYNC keeps `uv run` inside the container from re-syncing the image's
# venv to the default torch group (which would undo the CPU variant).
ENV MPLCONFIGDIR="/home/coder/.cache/matplotlib" \
    UV_NO_SYNC=1 \
    MUJOCO_GL=egl \
    NVIDIA_VISIBLE_DEVICES=all \
    NVIDIA_DRIVER_CAPABILITIES=graphics,utility,compute

# Install code-server.
RUN curl -fL "https://github.com/coder/code-server/releases/download/v${CODE_SERVER_VERSION}/code-server-${CODE_SERVER_VERSION}-linux-${TARGETARCH}.tar.gz" \
    | tar -C /usr/local/lib -xz && \
    ln -s "/usr/local/lib/code-server-${CODE_SERVER_VERSION}-linux-${TARGETARCH}/bin/code-server" \
    /usr/local/bin/code-server

# Create the non-root `coder` user. Ubuntu 24.04 ships a default `ubuntu:1000`
# account that collides with UID/GID 1000 - remove it first.
RUN (userdel -r ubuntu 2>/dev/null || true) && \
    (groupdel ubuntu 2>/dev/null || true) && \
    groupadd -g ${GID} coder && \
    useradd -m -s /bin/bash -u ${UID} -g ${GID} coder && \
    usermod -aG sudo coder && \
    echo 'coder ALL=(ALL) NOPASSWD:ALL' >> /etc/sudoers

# Seed code-server's user config: the project interpreter, and the side bar of
# the chat closed on first launch (it still opens on demand).
RUN mkdir -p /home/coder/.local/share/code-server/User /home/coder/.cache/uv && \
    printf '{\n  "python.defaultInterpreterPath": "/opt/drl-env/bin/python",\n  "workbench.secondarySideBar.defaultVisibility": "hidden"\n}\n' \
    > /home/coder/.local/share/code-server/User/settings.json && \
    chown -R ${UID}:${GID} /home/coder/.local /home/coder/.cache

USER coder

# Pre-install VS Code extensions so first launch is ready to go:
#   ms-python.python          - Python language support
#   ms-toolsai.jupyter        - notebook UI + kernel picker (owns .ipynb editing)
#   ms-python.black-formatter - formatter matching pyproject.toml
# Extensions are pulled from open-vsx (code-server's default marketplace).
# Mermaid diagrams need no extension: VS Code renders them since 1.121.
RUN code-server --install-extension ms-python.python && \
    code-server --install-extension ms-toolsai.jupyter && \
    code-server --install-extension ms-python.black-formatter

WORKDIR /home/coder/project

# `%tensorboard` in a notebook loads TensorBoard through code-server's proxy, so
# no port has to be published for it.
ENV TENSORBOARD_PROXY_URL=/proxy/%PORT%/

EXPOSE 8080

# No workspace-trust prompt: the folder is the course's own.
ENTRYPOINT ["code-server", "--auth", "none", "--disable-workspace-trust", "--bind-addr", "0.0.0.0:8080", "."]

# Stage `standalone`: the published image, the same environment with the course
# checked out, for learners who do not clone the repository. Run it with a named
# volume on /home/coder/project: the volume starts as this checkout and keeps
# the learner's work.
FROM dev AS standalone

ARG DRLZH_REPO=https://github.com/alessiodm/drl-zh.git
ARG DRLZH_REF=main

# A local `main` that `git pull` updates from the repository, also when
# DRLZH_REF is a release tag.
RUN git clone --depth 1 --branch "${DRLZH_REF}" "${DRLZH_REPO}" . && \
    git switch -C main && \
    git config branch.main.remote origin && \
    git config branch.main.merge refs/heads/main
