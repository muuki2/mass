# Docker

The [`Dockerfile`](../Dockerfile) makes two images:

| Target | Image | Use |
| --- | --- | --- |
| `runtime` (default) | `mass` | The `mass` command in a container. Use it when the agents run shell commands (`agent.allow_exec`). |
| `checks` | `mass-checks` | Lint, type check, tests and the offline demo in a clean Linux environment. |

The two images have the CPU version of PyTorch. MASS trains on Tinker, so it needs no GPU.

## Run MASS in a container

> **WARNING: `mass run` and `mass evaluate` call Tinker and cost money.** Read
> [Cost and safety](cost-and-safety.md) first.

1. Build the image:

   ```bash
   docker build -t mass .
   ```

2. Try the image without cost. The offline demo needs no key and no network:

   ```bash
   docker run --rm --network none --entrypoint python mass /app/examples/offline_demo.py
   ```

3. Put your Tinker API key in the environment of your shell, and give it to the container with
   `-e TINKER_API_KEY`. Do not write the key in a file, in the image, or on the command line.

   ```bash
   export TINKER_API_KEY=tml-...
   mkdir -p runs
   docker run --rm -e TINKER_API_KEY -v "$PWD/runs:/work/runs" \
     mass run configs/small.yaml --stop-after plan
   ```

   The arguments after the image name are the arguments of the `mass` command. The run folder
   of the configuration (`runs/small`) is in `/work/runs`, which is the folder `runs` of your
   machine. Thus a run continues when you give the command again.

4. For the tasks that need commands, add `--allow-exec`, and limit the container:

   ```bash
   docker run --rm -e TINKER_API_KEY -v "$PWD/runs:/work/runs" \
     --read-only --tmpfs /tmp \
     --cap-drop ALL --security-opt no-new-privileges \
     --memory 8g --cpus 4 --pids-limit 1024 \
     mass run configs/paper.yaml --stop-after plan --allow-exec
   ```

   | Option | Effect |
   | --- | --- |
   | `--read-only --tmpfs /tmp` | The container can write only the run folder and `/tmp`. |
   | `--cap-drop ALL --security-opt no-new-privileges` | A process in the container gets no additional rights. |
   | `--memory`, `--cpus`, `--pids-limit` | Limits for the memory, the CPU and the number of processes. The executor sets no such limits. |

The image has the folders `configs` and `tasks` of the repository in `/work`. To use your own
files, mount them:

```bash
docker run --rm -e TINKER_API_KEY -v "$PWD/runs:/work/runs" \
  -v "$PWD/my-config.yaml:/work/my-config.yaml:ro" -v "$PWD/my-tasks.yaml:/work/my-tasks.yaml:ro" \
  mass run my-config.yaml --stop-after plan
```

On Linux, the user of the container (ID 1000) must be able to write the folder `runs`. If your
user has a different ID, add `--user "$(id -u):$(id -g)"`.

`docker stop` stops a run as Ctrl-C does: the run saves its state, and the same command
continues it.

## What the container protects

We ran a scripted agent with `allow_exec` in the container, with the options of step 4. Its
commands had these results:

- **The API key.** A command does not get the key in its environment. It also cannot read the
  key from the `mass` process: `cat /proc/1/environ` gives `Permission denied`. For this, the
  `mass` command makes its process not readable for other processes
  ([`protect_process`](../src/mass/workspace.py)), and it is the first process of the container.
- **The code and the configuration.** A command cannot change the files in `/app` and in
  `/work/configs`. The user of the container has no write permission there.
- **Your machine.** A command sees only the file system of the container and the run folder.
- **Processes in the background.** When a command ends, the executor stops the processes that
  the command left. No process stays in the container.

Do not use `docker run --init`. An init process is one more process that has the key in its
environment, and a command of an agent can read the environment of that process. `mass` does
the work of an init process for the commands that it starts.

## What the container does not protect

- **The network.** The container needs the network for Tinker. Thus a command of an agent can
  also use the network. It can send the files of the run folder to a different computer.
- **The run folder.** A command can read and change each file in `/work/runs`: the workspaces
  of other episodes, the records and the state of the run. The file tools of the agents stay
  in their workspace. A shell command does not.
- **The cost.** The container does not limit the tokens. The limits of the configuration do
  that (`max_sample_tokens` and `sft.max_train_tokens`).

Do not put data that you need, or other credentials, in the run folder or in the image.

## Run the checks

```bash
docker build --target checks -t mass-checks .
docker run --rm --network none mass-checks
```

The container runs `ruff check`, `ruff format --check`, `mypy`, `pytest`, and one cycle of the
offline demo. `--network none` removes the network from the container. It shows that the
checks need no service and no download: the renderers contain their tokenizers.

To use a different Python version or a different tinker-cookbook version, give build arguments:

```bash
docker build --target checks -t mass-checks \
  --build-arg PYTHON_VERSION=3.11 --build-arg TINKER_COOKBOOK="==0.9.0" .
```

CI builds the two images and runs the checks in the container.
