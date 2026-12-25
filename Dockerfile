# Two images for MASS. docs/docker.md tells how to use them.
#
# 1. The command (the default target). It keeps the shell commands of the agents
#    (agent.allow_exec) in a container:
#
#      docker build -t mass .
#      docker run --rm -e TINKER_API_KEY -v "$PWD/runs:/work/runs" \
#        mass run configs/small.yaml --stop-after plan --allow-exec
#
# 2. The checks: lint, type check, tests and the offline demo, in a clean Linux
#    environment. The image has no Tinker key, and the checks call no service:
#
#      docker build --target checks -t mass-checks .
#      docker run --rm --network none mass-checks
#
# To use another Python version or another tinker-cookbook version:
#
#   docker build --target checks -t mass-checks \
#     --build-arg PYTHON_VERSION=3.11 --build-arg TINKER_COOKBOOK="==0.9.0" .

ARG PYTHON_VERSION=3.12

# --- The dependencies. The two images use this stage. -----------------------
FROM python:${PYTHON_VERSION}-slim AS base

ENV PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    UV_LINK_MODE=copy \
    HF_HUB_OFFLINE=1 \
    TRANSFORMERS_OFFLINE=1

WORKDIR /app

# gcc: psutil is a dependency of camel-ai. For Linux on ARM (for example, Docker
# on a Mac with Apple silicon), the installation builds psutil from source.
# git: pyproject.toml takes camel-tinker from its repository, until PyPI has
# version 0.4.0.
RUN apt-get update \
    && apt-get install -y --no-install-recommends gcc libc6-dev git \
    && rm -rf /var/lib/apt/lists/* \
    && pip install --no-cache-dir uv

# CPU-only torch keeps the image small. The renderers and tinker-cookbook need
# torch. The cache mount keeps the downloads for the next build. It is not a
# part of the image.
RUN --mount=type=cache,target=/root/.cache/uv \
    uv pip install --system --index-url https://download.pytorch.org/whl/cpu torch

# The dependencies change less often than the code. Thus they have their own
# layer, which needs only pyproject.toml. The empty files stand for the files
# that the package metadata names. The later stages replace them.
COPY pyproject.toml ./
# An empty value installs the newest tinker-cookbook that pyproject.toml permits.
ARG TINKER_COOKBOOK=""
RUN --mount=type=cache,target=/root/.cache/uv \
    mkdir -p src/mass \
    && touch README.md LICENSE src/mass/__init__.py \
    && uv pip install --system -e ".[analysis]" \
        ${TINKER_COOKBOOK:+"tinker-cookbook${TINKER_COOKBOOK}"} \
    && uv pip list --system | grep -iE "^(camel-ai|camel-tinker|tinker|tinker-cookbook|tml-renderers|openai|pydantic|torch|mcp) "

# --- The checks. -------------------------------------------------------------
FROM base AS checks

RUN --mount=type=cache,target=/root/.cache/uv \
    uv pip install --system -e ".[dev]"

COPY . .

CMD ["sh", "-c", "ruff check . && ruff format --check . && mypy && pytest && python examples/offline_demo.py --generations 1"]

# --- The command. This is the default target. --------------------------------
FROM base AS runtime

# The code is in /app, which only root can change. The command runs as a user
# without rights, in /work. Thus a shell command of an agent cannot change the
# code of MASS.
COPY README.md LICENSE ./
COPY src ./src
COPY examples ./examples
COPY configs /work/configs
COPY tasks /work/tasks
RUN useradd --create-home --uid 1000 mass \
    && mkdir -p /work/runs \
    && chown mass:mass /work /work/runs

# The command prints a different note for agent.allow_exec in a container.
ENV MASS_IN_CONTAINER=1

USER mass
WORKDIR /work
# The run folders of configs/ are in /work/runs. Mount a folder there to keep them.
VOLUME ["/work/runs"]

# `mass` is the first process of the container. No other process has the
# environment of the container, and `mass` keeps its own environment from the
# other processes (see mass.workspace.protect_process). Do not add an init
# process (`docker run --init`): it would have the API key in an environment
# that the commands of the agents can read.
ENTRYPOINT ["mass"]
CMD ["--help"]
