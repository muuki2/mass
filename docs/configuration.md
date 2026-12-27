# Configuration

A run has one YAML file. `mass run CONFIG` reads it. An unknown setting is an error.

[`configs/small.yaml`](../configs/small.yaml) is a small first run.
[`configs/paper.yaml`](../configs/paper.yaml) has the settings of the paper.

## Top level

| Setting | Default | Meaning |
| --- | --- | --- |
| `run_dir` | required | The folder of the run. All output is in this folder. |
| `tasks` | required | The YAML or JSON file of the tasks. |
| `model` | required | The base model `L(0)`. A name, or a mapping (see below). |
| `sft` | required | The fine-tuning settings. `max_train_tokens` is required. |
| `generations` | 2 | The number of MASS cycles `R`. |
| `max_sample_tokens` | none | A hard limit on the sampling of the run: prompt tokens plus sampled tokens. |
| `max_concurrency` | 4 | The largest number of episodes or judgments at the same time. The search runs this number of tasks at the same time. The teacher collection runs the `collect.candidates` runs of a task at the same time, and it runs more than one task at the same time if this limit has room for their runs. |
| `require_improvement` | true | Collect teachers only for tasks with a workflow that is better than the initial workflow. |
| `warm_start` | false | Start the search of a cycle from the best workflows of the cycle before it. |
| `continue_adapter` | true | Train the adapter of the last cycle further. If false, each cycle trains a new adapter on the base model with the teachers of all cycles. |
| `evaluator_model` | the current model | A different model for the evaluator role. Only for ablations. |
| `optimizer_model` | the current model | A different model for the optimizer role. Only for ablations. |
| `name` | `mass` | The start of the checkpoint names. |

## `model`

| Setting | Default | Meaning |
| --- | --- | --- |
| `model` | required | A Tinker base model, or a `tinker://` sampler checkpoint. |
| `base_model` | from Tinker | The base model of a checkpoint. |
| `renderer` | the default renderer | The settings of the renderer, as a mapping. See [The renderer](#the-renderer). |
| `platform` | `tinker` | A CAMEL platform name for a model that is not on Tinker, for example an external judge. |
| `temperature` | 0.6 | The values of Appendix C.5. |
| `top_p` | 0.95 | |
| `top_k` | 20 | |
| `max_tokens` | 8192 | The largest length of one completion. Give a model with reasoning enough room. |
| `timeout` | none | The time in seconds to wait for one response. |
| `params` | none | For a model of another platform: the request settings that CAMEL sends. Such a model gets only these settings, and not the sampling settings above. |
| `send_seed` | false | For a model of another platform: also send the seed. Set it only if the platform has a `seed` setting. |
| `send_reasoning` | false | Send the reasoning of the earlier turns of an agent back to the model. See [Reasoning in the history](#reasoning-in-the-history). |

### The renderer

A renderer changes a conversation into the tokens of a model, and it reads the response of the
model. The renderers come from the `tml-renderers` package. Each base model has a default
renderer. A model that `tml-renderers` does not know needs a complete renderer config from you.

`renderer` names only the settings that you change. The other settings are the settings of
the default renderer of the model:

```yaml
model:
  model: Qwen/Qwen3.5-4B
  renderer:
    enable_thinking: false   # The model writes no reasoning.
```

| Model | Default settings |
| --- | --- |
| `Qwen/Qwen3-8B` | `renderer: Qwen3`, `strip_thinking_from_history: true`, `support_thinking: true`, `prefix_empty_thinking: false`, `vision: false` |
| `Qwen/Qwen3.5-4B` | `renderer: Qwen35`, `strip_thinking_from_history: true`, `enable_thinking: true` |
| `Qwen/Qwen3.8-27B` | `renderer: Qwen38`, `reasoning_effort: xhigh`, `support_thinking: true`, `strip_thinking_from_history: false` |
| `Qwen/Qwen4-35B-A3B` | `renderer: Qwen4`, `reasoning_effort: high`, `support_thinking: true`, `strip_thinking_from_history: false` |

These are the settings of `tml-renderers` 0.5.3. To see the settings of a model:

```bash
python -c "from mass import resolve_renderer; print(resolve_renderer('Qwen/Qwen3.5-4B').to_config())"
```

- The run checks the settings when it reads the configuration, before a call to Tinker. A
  wrong setting is an error that names the correct settings.
- Sampling and training use the same renderer. The run gives the settings to the fine-tuning,
  and the trained checkpoint keeps the complete settings in `state.json`. Thus `sft` has no
  `renderer` setting.
- A renderer name, for example `renderer_name: qwen3_5_disable_thinking`, is from mass 0.1. It
  is an error now.
- A renderer without reasoning needs fewer training tokens. See [Method](method.md#windows).

### Reasoning in the history

A model with reasoning writes its reasoning before each response. CAMEL removes the reasoning
of a turn when it sends the history of an agent to the model. Thus an agent does not see its
earlier reasoning, and no prompt continues the tokens that the model sampled in the turn
before it.

With `send_reasoning: true`, camel-tinker puts the reasoning back into each request:

```yaml
model:
  model: Qwen/Qwen3.8-27B
  send_reasoning: true
```

- **What the model gets.** The renderer decides which reasoning stays in the prompt. The
  renderers of Qwen3 and Qwen3.5 keep the reasoning of the tool rounds that follow the last
  user message. The renderers of Qwen3.8 and Qwen4 keep all reasoning. An agent of MASS has
  one user message, then tool rounds. Thus each of these renderers keeps the reasoning of
  each turn of an episode.
- **Training.** The prompt of a turn then starts with the prompt and the sampled tokens of
  the turn before it. Thus a conversation with reasoning trains as one sequence, and not as
  one example for each turn. In the scripted offline run, training needs 36% of the tokens.
  See [Method](method.md#windows).
- **Sampling.** Each request has more prompt tokens, because it contains the reasoning of the
  earlier turns. In the scripted run, the increase is 1%, but the script writes one short
  sentence of reasoning in a turn. The reasoning of a model is much longer. The context
  limit of an agent counts the reasoning, so CAMEL makes a summary earlier.
- **A context summary.** After a summary, the conversation continues without the earlier
  reasoning. The reasoning of the new turns is sent back again.
- **The cycles.** A trained checkpoint keeps the setting. Thus each cycle samples and trains
  in the same way.
- The setting is for a Tinker model. For a model of another platform, it is an error.

The setting changes the prompts that the model gets. It is a decision about your experiment,
and not only about the cost. We tested it only offline: the tests do not show how a model
behaves with its earlier reasoning in the prompt. Read the training plan
(`mass run CONFIG --stop-after plan`) before you train: it gives the number of windows and
the tokens that packing saves.

## `agent`

| Setting | Default | Meaning |
| --- | --- | --- |
| `allow_exec` | false | Give the agents the `run_command` tool. See [Cost and safety](cost-and-safety.md). |
| `command_timeout_s` | 120 | The time limit of a command that sets none. |
| `max_command_timeout_s` | 900 | The largest time limit that a command can set. |
| `orchestrator_max_turns` | 60 | The largest number of model calls of the orchestrator. |
| `worker_max_turns` | 40 | The largest number of model calls of one worker. |
| `max_worker_calls` | 24 | The largest number of `agent` calls in an episode. |
| `episode_timeout_s` | 3600 | The time limit of an episode. |
| `loop_limit` | 4 | The number of identical tool calls before an error. At two times this number, the episode stops. |
| `context_tokens` | from Tinker | The token limit that CAMEL applies to the context of an agent. The default is the context length that Tinker reports for the model, minus `max_tokens`, minus 2048. |
| `summarize_threshold` | 80 | The percentage of the context limit at which CAMEL replaces the history with a summary. |
| `isolate_home` | true | Give commands a `HOME` in the workspace. |
| `error_retries` | 1 | The number of new executions of an episode in which a model call failed. |
| `stalled_call_s` | 1200 | If an episode gets to its time limit and one of its model calls took this number of seconds or more, the episode has the status `error` and not `timeout`, and the next start executes it again. The service or the network stopped the call, not the model. `null` turns this off. |
| `data_dirs` | none | Folders with the data of the tasks, which are not in the workspaces. The `read_file` tool also reads their files, by an absolute path. No file tool writes to them. |

When an agent gets near its context limit, CAMEL makes a summary of the history with one more
model call, and the agent continues from the summary. The summary call is recorded. It is
training data in the worker group, as the auxiliary conversations of the paper are.

## `search` (Algorithm 2)

| Setting | Default | Meaning |
| --- | --- | --- |
| `iterations` | 10 | The iteration budget `I`. |
| `use_directive` | true | Add the teacher execution directive to each execution of the search. |
| `seed` | 0 | Iteration `i` samples with the seed `seed + i`. |

## `limits` (the guardrails of a workflow)

| Setting | Default |
| --- | --- |
| `min_agents`, `max_agents` | 1, 8 |
| `max_hops` | 24 |
| `max_role_chars`, `max_instruction_chars`, `max_contract_chars` | 200, 4000, 4000 |
| `max_total_chars` | 24000 |
| `require_contracts`, `require_hops` | true, true |

## `collect` (Algorithm 3)

| Setting | Default | Meaning |
| --- | --- | --- |
| `candidates` | 18 | The number of runs for each task (`M`). |
| `selected` | 16 | The number of selected runs (`K`). Ranks 1 to `K-1` train, rank `K` validates. |
| `design` | `full` | `full` compares each pair. `sparse` compares each run with `degree` other runs. |
| `degree` | 6 | The smallest number of opponents of each run in the sparse design. |
| `require_delegation` | true | Use only runs with one sub-agent report or more. |
| `min_coverage` | 0.6 | Use only runs with this fraction of the deliverables of the task. |
| `seed` | 1000 | Run `j` samples with the seed `seed + j`. |

The full design needs `M(M-1)/2` comparisons for each task: 153 for `M = 18`. The sparse design
with `degree: 6` needs approximately 54.

## `evaluator` (the self-evaluator)

| Setting | Default | Meaning |
| --- | --- | --- |
| `swap_positions` | true | Judge each pair in the two orders. |
| `seeds` | `[0]` | One comparison for each seed. |
| `digest_chars` | 24000 | The largest length of the text view of one workspace. |

## `sft`

`max_train_tokens` is required. It is a hard limit on the tokens that one cycle sends to the
Tinker training API. The run sets `base_model` and `resume_from` itself.

| Setting | Default | Meaning |
| --- | --- | --- |
| `max_train_tokens` | required | The hard limit of a cycle: training steps and validation passes. |
| `lora_rank` | 64 | The LoRA rank of a new adapter. |
| `learning_rate` | from tinker-cookbook | The highest learning rate. The paper uses 3e-5 for its own LoRA setup. |
| `warmup_steps` | 5 | The steps of the linear warmup. |
| `final_lr_ratio` | 0.1 | The learning rate at the last step, as a fraction of the highest rate. |
| `epochs` | 2.0 | The nominal epochs. The number of draws is `epochs` times the training windows. |
| `steps` | from `epochs` | The number of optimizer steps. |
| `windows_per_step` | 3 | The windows in one optimizer step. |
| `orchestrator_fraction` | 1/3 | The probability that a draw selects an orchestrator window. |
| `eval_every` | 150 | The steps between two validation passes. A checkpoint follows each pass. |
| `eval_batch_windows` | 8 | The windows in one validation request. |
| `max_window_tokens` | 49152 | The largest length of a window. |
| `context_tokens` | 8192 | The largest length of masked earlier text in a later window. |
| `pack` | true | Join examples that continue one another. |
| `beta1`, `beta2`, `eps` | 0.9, 0.95, 1e-8 | The Adam settings. |
| `weight_decay`, `grad_clip_norm` | 0, 0 | 0 sets them off. |
| `seed` | 0 | The seed of the sampler and of the LoRA initialization. |
| `checkpoint_ttl_seconds` | none | The lifetime of the checkpoints. The minimum is 3600. |
| `save_state` | true | Also save the training state. The next cycle continues from it. |
| `pipeline_depth` | 1 | The optimizer steps that the run sends before it waits for the oldest step. |

## `external` (the evaluation that reports the result)

| Setting | Default | Meaning |
| --- | --- | --- |
| `judges` | none | The external judge models, each as a `model` mapping. |
| `seeds` | `[42, 43, 44]` | The seeds of each judge. |
| `swap_positions` | false | Judge each pair in the two orders. |
| `rollouts` | 10 | The bare-prompt rollouts of each model on each task. |
| `seed` | 5000 | Rollout `i` samples with the seed `seed + i`, for each model. |
| `digest_chars` | 24000 | The largest length of the text view of one workspace. |

## Tasks

A tasks file is a list of tasks, or a mapping with a `tasks` list.

```yaml
tasks:
  - task_id: fin_momentum        # A name without spaces. It becomes a folder name.
    prompt: |                    # The bare task prompt.
      Study cross-sectional momentum ...
    split: train                 # train or test. The default is train.
    domain: finance              # Optional.
    deliverables:                # Optional. The files of a complete workspace.
      - research_report.md
      - results/metrics.json
```

Only training tasks are in the workflow search and give training data. The evaluation uses all
tasks and reports the two splits.

## The run folder

```text
runs/small/
  state.json                     The model of each cycle, and the sampled tokens.
  gen0/
    summary.json                 The result of each stage of the cycle.
    judgments.jsonl              The cache of the self-evaluator.
    search/<task>/
      state.json                 The executed workflows, the comparisons, the feedback.
      iter00/episode/            The episode of the initial workflow.
      iter01/workflow.json       The proposal of iteration 1.
      iter01/episode/
    teachers/<task>/
      run00/ ... run17/          The candidate runs.
      tournament.json            The comparisons, the scores, the ranking, the selection.
    sft/
      train.jsonl                The training conversations (camel-tinker format).
      validation.jsonl
      plan.json                  The training plan of --stop-after plan.
      result.json                The metrics, the checkpoints, the selected checkpoint.
      checkpoints.jsonl          Each saved checkpoint, written during training.
  gen1/ ...
  eval/
    L0/<task>/rollout00/         The bare-prompt rollouts of each model.
    judgments.jsonl
    report.json, report.md
```

An episode folder has these files:

```text
episode.json        The status, the prompts, the seed, the token usage.
trajectory.jsonl    The recorded model calls (camel-tinker records).
events.jsonl        The tool calls, for the behavioral audit.
workspace/          The deliverable workspace.
context/            The summaries of CAMEL, if an agent got near its context limit.
```

## Continue a run

Give the same command again. The run reads the files and continues:

- An episode with an `episode.json` is not executed again, if it has the same prompt, model
  and seed. An episode with the status `error` or `budget` is executed again.
- A comparison that is in a `judgments.jsonl` file is not judged again. The key of a
  comparison has the content of the two workspaces.
- A search continues after its last complete iteration. A proposal that was saved is executed
  again and is not proposed again. If you set a larger `search.iterations`, the search
  continues to the new number.
- The teachers of a task are collected again if the best workflow, the model or a `collect`
  setting changed. Runs and judgments that still apply are used again.
- A cycle that has a trained model in `state.json` does not run again.

A failed model call is not a result. If a call fails, the episode is executed again
(`agent.error_retries`). If it fails again in the workflow search or in the teacher
collection, the run stops with the error, and the next start continues at that iteration or
executes the runs that failed. A judge or an optimizer that cannot be reached stops the run
too. An episode that gets to its time limit because a model call waited for the service
(`agent.stalled_call_s`) is a failed episode also. Thus a service problem does not become a
lost comparison, a workflow that was not tried, a run that is not a teacher, or a wrong
answer in a measurement.

If the computer sleeps or has no network for some minutes, the session of Tinker expires,
and each model call after that fails. The run then stops. Give the command again.

Two processes can use one run folder, for example `mass evaluate` during `mass run`. Each
process adds only its own sampled tokens to `state.json`, and only the process that trains a
model writes the models.

Training does not continue in the middle of a run. If training stops, the error names the
checkpoints that were saved, and the next start trains the cycle from its start.

To run a cycle again, remove its folder and remove its model and the later models from
`state.json`.
