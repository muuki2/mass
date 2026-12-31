# Changelog

This file records all important changes to this project. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/). The project uses
[Semantic Versioning](https://semver.org/).

## [Unreleased]

### Added

- `configs/dabstep-inkling.yaml` and `configs/dabstep-inkling-pilot.yaml`: the DABstep
  experiment with the free tier of Inkling 2 Mini on Tinker
  (`thinkingmachines/Inkling-2-Mini:peft:65536:free`). `docs/dabstep.md` has the conditions of
  the free tier and what we do not know about it.
- The DABstep experiment ran on Tinker from 2026-12-25 to 2026-12-28, with the free tier of
  Inkling 2 Mini: one MASS round on 40 training tasks, and 600 episodes of the base model and
  of the trained model on 100 held-out tasks. `docs/dabstep.md` has the results that do not
  need the answers of the benchmark. The trained model calls sub-agents in 56% of the episodes
  (the base model: none), it wrote 180 answers (the base model: 202), and it uses 2.1 times
  the output tokens. The accuracy is not known: the leaderboard did not score the answers yet.
- A second measurement of the DABstep experiment: the checkpoint of the last training step
  (step 682), on the same tasks with the same seeds. It calls sub-agents in 85% of the
  episodes, it wrote 186 answers (the base model: 202), and it uses 3.7 times the output
  tokens. `docs/dabstep.md` also gives data on why the training did not help.
- The pilot of the DABstep experiment ran on Tinker on 2026-12-25, with the free tier of
  Inkling 2 Mini. This is the first run of the code on the service. Each step ran: the
  measurement of the base model, the workflow search, the teacher collection, the training
  with `send_reasoning`, and the measurement of the trained model. `docs/dabstep.md` has the
  numbers. The pilot is too small to show a difference between the models.
- The offline tests also use the renderer and the tokenizer of
  `thinkingmachines/Inkling-2-Mini` (`mass.testing.MODELS`). They run an episode, a context
  summary and a full MASS cycle in its format, and a cycle with the model ID of the free tier.
- The report of `mass benchmark` has a Timeouts column: the number of episodes of each model
  that got to their time limit. `report.json` has the number as `timeouts`.

### Fixed

- An episode that got to its time limit because a model call waited for the service or the
  network had the status `timeout`. That is a result of the model: a wrong answer in a
  measurement, and a run that is not a teacher. Such an episode now has the status `error`,
  and the next start executes it again. `agent.stalled_call_s` (1200 seconds) is the time of
  one model call from which the episode counts as stopped by the service.
- The teacher collection continued after a model call failed. With a Tinker session that
  expired, it saved a tournament without runs for each task that followed. It now stops, as
  the workflow search does, and the next start executes the runs that failed.
- `mass benchmark` counted an episode in which a model call failed as a wrong answer. Such an
  episode now has no score. The report gives the number of these episodes and says that the
  measurement is not complete, and the same command executes them again.

### Changed

- `configs/dabstep.yaml` has a validation pass each 50 steps, and not each 20 steps. A
  validation pass costs training tokens.
- The teacher collection runs more than one task at the same time, if `max_concurrency` has
  room for the runs of more than one task (two times `collect.candidates` or more). Before,
  it collected the tasks one after the other, and a larger `max_concurrency` did not make it
  faster. The selected teachers do not change.
- `configs/dabstep-inkling.yaml` has `max_concurrency: 8`. With 18, each request to the free
  tier was 4 times slower, and the run was not faster.
- `configs/dabstep-inkling.yaml` has `max_tokens: 16384` and `agent.context_tokens: 47104`.
  In the pilot, 3 of the 10 episodes of the trained model stopped without an answer at the
  limit of 8,192 output tokens.

## [0.4.0] - 2026-12-25

This version adds a measurement on a benchmark with checked answers, and it prepares an
experiment on the DABstep benchmark. The experiment did not run. See `docs/dabstep.md`.

### Added

- `mass benchmark` and `run_benchmark`: each model of a run works alone on the test tasks, in
  trials with matched seeds, as the paper measures public benchmarks (Appendix C.5). The
  answer of an episode is the text of `answer.txt` in its workspace. The report gives the
  accuracy, the output tokens for each task, the score for each output token as a ratio to
  the base model, and the accuracy difference with an interval.
  - The correct answers come from a references file, or from the per-task scores that a
    leaderboard gave for a file of answers. A model never gets them.
  - The command writes one file of answers for each model and each trial, for a leaderboard.
- `mass dabstep prepare` and `mass.benchmarks.dabstep`: the command downloads the DABstep
  benchmark (Egg et al., 2025, CC BY 4.0) at a fixed revision, compares each file with a
  checksum, and makes the tasks of an experiment. The repository does not contain the data.
  - The split keeps families of hard questions out of the training tasks. Most hard tasks of
    the benchmark are the same question with different parameters.
  - `mass.benchmarks.dabstep_scorer` is a port of the scoring function of the leaderboard. It
    gave the same result as the original for 200,007 pairs of answers.
- `agent.data_dirs`: folders with the data of the tasks, which are not in the workspaces. The
  `read_file` tool reads their files by an absolute path. No file tool writes to them.
- `configs/dabstep.yaml` and `configs/dabstep-pilot.yaml`.
- The Docker images have pandas, for the shell commands of the agents.

### Changed

- `Workspace.read` reads a file line by line. Thus a range of lines of a large file does not
  need the full file in memory.

### Known issues

The known issues of version 0.3.0 apply to this version too, with these changes:

- The DABstep experiment did not run on Tinker. The measurement is tested with a scripted
  model, also in the container with the real data of the benchmark.
- The answers of the 450 tasks of DABstep are not public. A score for the held-out tasks
  needs the leaderboard of the benchmark, or a references file from you.

## [0.3.0] - 2026-12-25

This version adds a setting that sends the reasoning of the earlier turns of an agent back
to the model. Then a conversation with reasoning trains as one sequence. The default behavior
does not change.

### Added

- `model.send_reasoning` (`ModelSpec.send_reasoning`). CAMEL removes the reasoning of a turn
  when it sends the history of an agent to the model. With `send_reasoning: true`,
  camel-tinker puts the reasoning back into each request.
  - The prompt of a turn then starts with the prompt and the sampled tokens of the turn
    before it. Thus exact packing joins the turns of a conversation with reasoning.
  - We measured one scripted episode in which each turn has reasoning, with the renderers of
    Qwen3, Qwen3.5, Qwen3.8 and Qwen4. Without the setting, the 9 turns are 9 windows. With
    it, they are 3 windows, one for each conversation, with 36% of the training tokens. The
    sampling has 1% more prompt tokens. The script writes one short sentence of reasoning in
    a turn. A model writes much more, so expect a larger increase on Tinker.
  - The context limit of an agent counts the reasoning. A trained checkpoint keeps the
    setting.
  - The setting is for a Tinker model. For a model of another platform, it is an error.
- `mass.testing.team_policy(workers_think=True)`: a scripted model that writes reasoning in
  each turn of each agent. `examples/offline_demo.py` uses it, and it has the option
  `--send-reasoning`.

### Changed

- `model.send_reasoning` needs the `send_reasoning` option of camel-tinker, which is for its
  version 0.4.0. PyPI does not have that version yet. Thus `pyproject.toml` takes
  camel-tinker from its repository, at the commit of the pull request that adds the option
  (<https://github.com/muuki2/camel-tinker/pull/4>). The installation needs `git`.

### Known issues

The known issues of version 0.2.0 apply to this version too, with these changes:

- We tested `send_reasoning` only offline, with the real renderers. The tests do not show how
  a model behaves with its earlier reasoning in the prompt.
- A turn is joined with the turn before it only if the renderer writes the reasoning as the
  model wrote it, token for token. The scripted reasoning is one line of text. We did not
  examine the reasoning of a model on Tinker.
- After a context summary of CAMEL, the conversation continues without the earlier
  reasoning.

## [0.2.0] - 2026-12-25

This version changes mass to camel-tinker 0.3.0, which uses the renderers of the
`tml-renderers` package. tinker-cookbook 0.9.0 warns that version 0.10 removes the renderers
that camel-tinker 0.2 uses. This version also adds a Docker image for the `mass` command.

This version changes the configuration and the API. Read "Changed" before you upgrade.

### Changed

- **The renderers come from `tml-renderers`.** The requirements are camel-tinker 0.3.0,
  `tinker-cookbook>=0.9` and `torch>=2.11`. mass imports no name that tinker-cookbook 0.9.0
  marks as deprecated.
  - PyPI does not have camel-tinker 0.3.0 yet. Thus `pyproject.toml` takes camel-tinker from
    its repository, at the commit `48fe5c8`. The installation needs `git`.
  - A renderer contains its tokenizer. Thus a run and a training plan need no download from
    Hugging Face.
  - A base model that `tml-renderers` does not know needs a complete renderer config.
- **`renderer` replaces `renderer_name`.** A renderer has settings, not a name. Change your
  configuration and your code as follows:

  | Version 0.1 | Version 0.2 |
  | --- | --- |
  | `model: {renderer_name: qwen3_5_disable_thinking}` | `model: {renderer: {enable_thinking: false}}` |
  | `ModelSpec(..., renderer_name=...)` | `ModelSpec(..., renderer={...})` |
  | `SFTConfig(..., renderer_name=...)` | `SFTConfig(..., renderer=...)` |
  | `plan.renderer_name`, `result.renderer_name` | `plan.renderer_config`, `result.renderer_config` |
  | `TinkerModel(spec, renderer=...)`, `model.renderer_name` | `TinkerModel(spec)`, `model.renderer`, `model.renderer_config` |
  | `train_sft(..., renderer=...)`, `MassRun(..., renderer=...)` | `SFTConfig(..., renderer=...)` |
  | `render_windows(..., renderer_name=...)` | `render_windows(...)` |

  - The settings name only what you change. The other settings come from the default
    renderer of the base model (`resolve_renderer`).
  - `renderer_name` in a configuration is an error that tells you the new form.
  - `sft.renderer` in a configuration is an error. The run gives the renderer of the model to
    the fine-tuning.
- **The run folder.** A model in `state.json` has `renderer` with the complete settings. It
  had `renderer_name`. The records of camel-tinker 0.3 have a renderer config, and the records
  of version 0.2 have a name. Training renders the turns of a version 0.2 record again from
  text, and the plan counts them as not exact. Thus start a new run folder.
- **The prompts.** The new renderers do not write each prompt as the old renderers wrote it.
  The changelog of camel-tinker 0.3.0 has the list. For example, `Qwen/Qwen3.5-4B` now
  declares a tool in the OpenAI form.
- **The renderer settings are checked when the configuration loads.** A model without a
  renderer, or a wrong setting, stops the run before a call to Tinker.
- **A command returns when its shell ends.** A process that the command left in the background
  no longer holds the command until its time limit. `Workspace.run` stops that process and
  returns the exit code of the shell.
- `mass.testing`: `fake_tokenizer`, `fake_renderer` and `RENDERER_NAME` are removed. The fakes
  use the real renderers. `BASE_MODEL` is `Qwen/Qwen3-8B`.

### Added

- A `Dockerfile` with two images. The `runtime` image runs the `mass` command as a user
  without rights, for runs with `agent.allow_exec`. The `checks` image runs lint, the type
  check, the tests and the offline demo. CI builds the two images and runs the checks in a
  container that has no network. See `docs/docker.md`.
- `protect_process`: on Linux, the `mass` command makes its process not readable for other
  processes of the user. Thus a command of an agent cannot read the API key from the
  environment of the `mass` process in `/proc`.
- The `mass` command stops for `SIGTERM` as it stops for Ctrl-C. Thus `docker stop` saves the
  state of a run.
- `resolve_renderer`: the renderer of a base model with the settings that you give.
- Offline tests with the real renderers and tokenizers of four models (`mass.testing.MODELS`):
  Qwen3, Qwen3.5, Qwen3.8 and Qwen4. The tests run an episode, a context summary and a full
  MASS cycle in each format. `examples/offline_demo.py --model` selects the model.
- CI runs each week. A deprecation warning for the code of mass or for the tests is an error
  in the tests.

### Fixed

- A command that started a process in the background could leave that process. On macOS, a
  process that was in a fork when its group got the signal survived in 1 of 12 commands. The
  executor now sends the signal until the group has no process.
- If `mass` is the first process of a container, it collects the processes that it stopped.
  They do not stay in the process table.

### Known issues

The known issues of version 0.1.0 apply to this version too, with these changes:

- The code did not run on the Tinker service. camel-tinker 0.3.0 ran its ten live tests with
  `Qwen/Qwen3.5-4B` and `Qwen/Qwen4-35B-A3B` on 2026-12-25.
- We could not test tinker-cookbook 0.10, because it was not released on 2026-12-25.
- Exact packing applies only to the turns without reasoning. The default renderers of
  Qwen3.5 and Qwen3.8 give no packing, also for a turn without reasoning. In the scripted
  run, a renderer without reasoning (`enable_thinking: false` or `support_thinking: false`)
  trains each conversation as one sequence, with 35% of the tokens. CAMEL does not send the
  reasoning of a turn back to the model. We checked one tool round with the four renderers:
  if the request has the reasoning, the next prompt continues the sampled tokens of the turn.
  Thus a conversation with reasoning could also train as one sequence. mass does not do this
  yet, because it changes the prompt that the model gets.
- On macOS, a command of an agent can read the environment of the `mass` process. Use the
  container for runs with `agent.allow_exec`.
- In the container, a command of an agent can use the network and can change each file of the
  run folder.

## [0.1.0] - 2026-12-24

This is the first version. It implements the method of the paper *Recursive Self-Improvement
through Multi-Agent Self-Supervision* (arXiv:2610.12176) with camel-tinker 0.2.1.

### Added

- `MassRun`: the recursive loop (Algorithm 1). A run writes each result to a folder and
  continues from the files after a stop.
- `Workflow`, `WorkflowLimits`, `parse_workflow`: the workflow with hops, roles, instructions
  and output contracts, and its structural guardrails.
- `MultiAgentExecutor`: an orchestrator and its sub-agents as CAMEL agents on one Tinker
  model, with file tools, an optional command tool, and the `agent` tool.
- `PairwiseEvaluator`: pairwise comparison of workspaces, in the two orders, with a cache.
- `WorkflowOptimizer` and `optimize_workflow`: workflow optimization (Algorithm 2).
- `collect_teachers`, `bradley_terry`, `sparse_design`: teacher runs, tournaments and
  Bradley-Terry ranking (Algorithm 3).
- `episode_conversations` and `render_windows`: training conversations with the bare task
  prompt, exact packing, and the window limit.
- `train_sft`: fine-tuning on Tinker with the role-weighted sampler, the warmup and cosine
  schedule, an exact token plan, and checkpoint selection by validation loss.
- `SamplingBudget`: a hard limit on the sampled tokens of a run.
- A context limit for each agent from the context length that Tinker reports for the model.
- Checks for saved work: an episode, a search and a teacher collection are used again only
  with the same prompt, model, seed and settings. A failed model call is not saved as a result.
- `evaluate_run`: bare-prompt rollouts, a panel of judges, win shares, the evaluator accuracy,
  and the generic-directive control.
- `mass.analysis`: the behavioral audit and the workflow-information estimates.
- `mass.testing`: a fake Tinker and a scripted model for all roles.
- The `mass` command: `run`, `evaluate`, `status`, `audit` and `infoflow`.
- Twelve example tasks in three domains, a small configuration and the configuration of the
  paper.

### Known issues

- The code did not run on the Tinker service. The tests use the fake Tinker of `mass.testing`.
- For a model with reasoning, the renderer removes the reasoning from the history. Then exact
  packing does not apply, and the training tokens increase with the square of the number of
  turns of a conversation.
- Training does not continue in the middle of a run. A cycle that stops in training trains
  again from its start.
- The count of sampled tokens is saved at the end of each stage. A process that is stopped by
  force loses the count of its current stage.
- tinker-cookbook 0.9 says that it removes `tinker_cookbook.renderers` in version 0.10.
  camel-tinker 0.2.1 imports that module. Thus this version needs tinker-cookbook below 0.10.
