# Cost and safety

Read this page before you run MASS on Tinker.

## What costs money

Tinker charges for each token that it samples and for each token that it trains. A MASS cycle
has four sources of cost:

| Stage | Calls | Size |
| --- | --- | --- |
| Workflow search | `I + 1` episodes for each task, `I` optimizer calls, `I` comparisons | An episode is many model calls. Each call sends the full history of its agent. |
| Teacher collection | `M` episodes for each task | The largest part of the sampling. |
| Tournament | `M(M-1)/2` comparisons for each task with the full design | Each comparison reads two workspace digests. With `swap_positions`, it is two calls. |
| Fine-tuning | `steps` times `windows_per_step` windows, and the validation passes | The plan gives the exact number. |

The paper gives the scale of its runs: an episode of a multi-agent team generates
approximately 142,000 tokens, and one cycle trains on 119 trajectories.

The prompt tokens are the larger part of the sampling. Each model call of an agent sends its
full history again. Thus the prompt tokens of an episode increase with the square of the number
of turns.

## The limits

- **`max_sample_tokens`** is a hard limit on the sampling of a run, for all cycles together.
  The count is prompt tokens plus sampled tokens. At the limit, no new request starts, the
  run saves its state and stops. Requests that are in progress complete, so the run can exceed
  the limit by these requests. To continue, set a higher limit and start the run again.
- **`sft.max_train_tokens`** is a hard limit on the training of one cycle. The trainer draws
  its full sampling schedule first. Thus it knows the exact number of tokens before it calls
  Tinker. If the plan is more than the limit, training does not start.
- **`mass run CONFIG --stop-after plan`** runs the search and the collection, makes the
  training plan, and stops. Read the plan before you train.
- **`sft.checkpoint_ttl_seconds`** sets a lifetime for the saved checkpoints. A cycle saves
  one checkpoint for each validation step, and one training state for each, if `save_state`
  is on.

The limits count the tokens of Tinker models only. A judge of a different platform, for example
an external judge, has no token limit here. Its cost is the number of comparisons times the
judgments for each pair.

The count of sampled tokens is saved at the end of each stage, and when a limit or an error
stops the run. If the process is stopped by force in a stage, the saved count does not have the
tokens of that stage.

A judge of a different platform gets only the request settings that you give it in `params`.
Some platforms refuse settings such as `max_tokens` or `seed`. If a judge cannot be reached,
the evaluation stops with the error. It does not count the comparison as a tie.

## How to reduce the cost

- Use `--stop-after search` and `--stop-after collect` to pay for one stage at a time.
- Use `collect.design: sparse`. For 18 runs, it needs approximately one third of the
  comparisons of the full design.
- Set `agent.orchestrator_max_turns`, `agent.worker_max_turns` and `agent.max_worker_calls`.
  They limit the length of an episode.
- Set `model.max_tokens`. It limits each completion.
- Set `evaluator.digest_chars`. It limits the size of each comparison.
- Train each conversation as one sequence. By default, a model that reasons gets no packing:
  each turn is one training example with its full history. There are two methods to change
  this. In the scripted offline run, training then needs approximately 35% of the tokens.
  - `model.send_reasoning: true` keeps the reasoning and sends it back to the model. The
    requests of the sampling then have more prompt tokens. See
    [Configuration](configuration.md#reasoning-in-the-history).
  - A renderer without reasoning, for example `renderer: {enable_thinking: false}` for
    Qwen3.5. See [Configuration](configuration.md#the-renderer).

  The two methods change what the model gets or writes. Thus they are decisions about your
  experiment, and not only about the cost. [Method](method.md#windows) has the numbers.
- Use `warm_start: true` for the cycles after the first. The search then starts from a
  workflow that is already good.

## Command execution

The research tasks need commands: the agents write code and run it. With `agent.allow_exec`,
each agent gets the `run_command` tool, and **the commands that the model writes run on your
machine with your user rights.**

`allow_exec` is off by default. `mass run --allow-exec` sets it on and prints a warning.

What the executor does:

- It runs each command in the workspace folder, with a time limit. At the limit, it stops the
  command and the processes that the command started. When a command ends, it also stops the
  processes that the command left in the background. A command that starts a process in the
  background returns when its shell ends.
- It gives the command a small environment: `PATH`, the locale, and a `HOME` in the workspace.
  The command does not get the other variables of the parent process. Thus it does not get
  `TINKER_API_KEY` or other keys from the environment.
- On Linux, the `mass` command makes its own process not readable for the other processes of
  the user. Thus a command cannot read the key from the environment of the `mass` process in
  `/proc`. macOS has no such protection: there, a command can ask the system for the
  environment of the `mass` process.
- It keeps the file tools in the workspace folder. A path that leaves the folder is an error,
  also through a symbolic link.
- It does not send a symbolic link to a judge. The text view of a workspace has regular files
  only.

What the executor does not do:

- **It is not a sandbox.** A command can read and write each file that your user can read and
  write. It can use the network. It can find credentials that are in files.
- It does not limit memory, CPU or disk space.

Thus, if you set `allow_exec` on, run MASS in the container of this repository.
[Docker](docker.md) gives the commands and tells what the container protects. In short:

1. Use a container that has no credentials and no data that you need.
2. Give the container only the run folder as a writable volume.
3. Give the Tinker API key in the environment of the container (`-e TINKER_API_KEY`). Do not
   put it in a file in the container.
4. The container needs the network for Tinker. Thus a command of an agent can also use the
   network.

## What the loop changes

MASS here is a narrow form of self-improvement:

- It changes one thing: a LoRA adapter on your Tinker account, by supervised training on the
  trajectories of its own task runs.
- It does not change its code, its tools, its prompts or its limits. The workflows that it
  optimizes are text in a task prompt, and they must pass the guardrails.
- A person starts each run and sets its limits. Each cycle ends with a checkpoint that you can
  evaluate before you start the next cycle (`generations: 1`).

The paper says that the loop gives no guarantee that each cycle improves the model. The
self-evaluator can prefer a workspace that is not better. Use external judges, and read the
workspaces, before you trust a result.

## Data

- The trajectories contain the task prompts, the files that the agents read, and the outputs
  of the commands. Training sends them to Tinker. Do not put private data in a task or in a
  workspace if you do not want to send it.
- An external judge gets the task prompt and the digests of two workspaces.
