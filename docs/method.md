# Method

This page connects each part of the paper to the code. The paper is
[arXiv:2610.12176](https://arxiv.org/abs/2610.12176). Section numbers, algorithm numbers and
appendix letters are those of the paper.

## Terms

| Term | Meaning |
| --- | --- |
| Task `x_t` | The bare task prompt. `Task.prompt`. |
| Workflow `w_t` | Text that is added to the task prompt. It describes the team. `Workflow`. |
| Workspace `y_t` | The folder of files that an execution makes. `Episode.workspace`. |
| Trajectory `tau_t` | The recorded model calls of an execution. `Episode.trajectory`. |
| Episode | One execution of a task: a trajectory and a workspace. `Episode`. |
| Orchestrator | The agent that gets the task and calls the sub-agents. |
| Worker | A sub-agent that the orchestrator calls with the `agent` tool. |
| Cycle `g` | One round of workflow search and fine-tuning. It makes `L(g+1)` from `L(g)`. |

## Algorithm 1: the recursive loop

`MassRun` in [`loop.py`](../src/mass/loop.py).

For each cycle `g`, the current model has all three roles: `L_agent = L_eval = L_opt = L(g)`.
`MassRun.generation` runs the stages `search`, `collect`, `dataset` and `train`. The trained
checkpoint becomes the model of the next cycle.

One `TinkerModel` serves all roles. It makes the Tinker sampling client one time, and each
agent gets its own CAMEL backend with its own agent ID.

For an ablation of the roles (Section 5.1), set `evaluator_model` or `optimizer_model` to a
different model.

## The workflow

`Workflow` and `Subagent` in [`workflow.py`](../src/mass/workflow.py).

A workflow is `w = {h, (r_j, u_j, c_j)}`:

- `hops` is `h`: the order of the sub-agent calls. An ID can occur again for a recall.
- Each `Subagent` has a `role` (`r_j`), an `instruction` (`u_j`), and an `output_contract`
  (`c_j`). The contract says what the sub-agent returns to the orchestrator.
- The orchestrator can have a role and an instruction too, as in the examples of Appendix I.

`Workflow.render` makes the text that the executor adds to the task. It has the header of the
saved designs of the paper, "Create an agent team with following agent candidates to solve this
problem:", and then a JSON list. The first entry is `agent_orchestrator`, with the hops.

`seed_workflow()` is the initial workflow `w(0)`: three general roles without hops and without
contracts. The paper says that its initial workflow has no contracts and no hops (Appendix F.1).
It does not print the text, so this one is ours.

**Guardrails.** `WorkflowLimits` gives the structural limits of a proposal: 1 to 8 sub-agents,
unique IDs in snake case, hops that name only known agents and contain each agent, a role, an
instruction and a contract for each agent, and length limits. A proposal that does not pass is
not executed. The optimizer gets the cause and can correct the proposal.

## The executor

`MultiAgentExecutor` in [`executor.py`](../src/mass/executor.py).

The paper writes the execution as `A(x_t + w_t; L)`: a coding agent with a fixed harness. Here:

- The orchestrator is a CAMEL `ChatAgent` with four file tools (`write_file`, `read_file`,
  `edit_file`, `list_files`), the `run_command` tool if you permit it, and the `agent` tool.
- Each call of the `agent` tool starts a new worker: a `ChatAgent` with the same tools without
  `agent`. The worker sees only its assignment and the files. It returns a report.
- The orchestrator and all workers sample from the same model.
- Each agent runs one `step`. Thus each agent gives one continuous conversation. This avoids
  the history-order problem of camel-ai 0.2.90 that the camel-tinker documentation describes.
- The system prompts and the tools are the same with and without a workflow.

The harness has limits that the paper also describes for its agent: a limit on the model calls
of each agent, a time limit, and a loop guard that stops an agent that repeats one tool call.
`Episode.status` records how an episode ended.

CAMEL keeps the context of each agent below the context length of the model. Near the limit,
it replaces the history with a summary and the agent continues. A model call that fails is not
a result of the team: the episode gets the status `error` and is executed again.

**The teacher execution directive.** `TEACHER_DIRECTIVE` in
[`prompts.py`](../src/mass/prompts.py) is the text of Appendix B.3 without a change. The
executor adds it after the workflow. It makes the orchestrator call each role as a real
sub-agent.

## The evaluator

`PairwiseEvaluator` in [`evaluator.py`](../src/mass/evaluator.py).

`L_eval(y_1, y_2; x_eval)` compares two workspaces and gives a verdict and a rationale.

- The evaluator reads a text view of each workspace (`workspace_digest`): the list of files,
  then the content of reports, result files, code and logs, with the same limit for the two.
- The prompt `x_eval` asks for a rationale and then for one line, `VERDICT: A`, `VERDICT: B`
  or `VERDICT: TIE`. The paper gives no text for `x_eval`, so this prompt is ours.
- A comparison is a set of judgments: one for each judge, each seed and each order.
  `y_1` is preferred if it has more judgments than `y_2`.
- With `swap_positions`, each pair is judged in the two orders. This is on for the
  self-evaluator. It is our addition.
- A cache file keeps each comparison. The key has the content of the two workspaces.

The same class is the external panel: give it the external judges and their seeds.

## Algorithm 2: workflow optimization

`optimize_workflow` in [`search.py`](../src/mass/search.py).

```text
execute w(0); w* = w(0); y* = y(0); D = {}
for i = 1 .. I:
    w(i) = L_opt(w(i-1), w*, D; x_opt)        WorkflowOptimizer.propose
    y(i) = A(x + w(i); L_agent)               MultiAgentExecutor.run
    d    = L_eval(y(i), y*; x_eval)           PairwiseEvaluator.compare
    D    = D + d
    if y(i) is preferred: w* = w(i); y* = y(i)
```

- This is an evolution with one elite. Each proposal is executed, also if it does not replace
  the best workflow.
- `x_opt` (`optimization_prompt`) has the task, the best workflow, the most recent workflow,
  the feedback history, and the structure emphasis. The structure emphasis tells the optimizer
  to change the hops and the output contracts before the roles and the instructions.
- The search does not accept a proposal that is equal to an executed workflow.
- `SearchResult.best_path` is the index of the best workflow after each iteration (Figure 8).
- `Iteration.edit_size` is the fraction of tokens that a proposal rewrites (Appendix E.2).

**Tasks without a better workflow.** The paper does not collect teachers for a task if the
search finds no workflow that is better than its reference. Here, `SearchResult.improved` is
true if the best workflow is different from the initial workflow. With `require_improvement`,
a task that is not improved gives no teachers.

## Algorithm 3: workflow internalization

### Teachers

`collect_teachers` in [`collect.py`](../src/mass/collect.py).

1. The executor runs the task `M` times with `w*` and the directive. Run `j` has the seed
   `seed + j`. The paper uses `M = 18`.
2. A run is eligible if it ran to its end, wrote files, has the required deliverable coverage
   (0.6 in the paper), and has one sub-agent report or more.
3. The evaluator compares pairs of eligible runs. `design: full` compares each pair.
   `design: sparse` compares each run with a small number of other runs, in a connected design.
4. `bradley_terry` in [`tournament.py`](../src/mass/tournament.py) changes the judgments into
   one score for each run. A tie counts as half a win for each run.
5. Ranks 1 to `K-1` are training data. Rank `K` is validation data. The paper uses `K = 16`.

### Conversations

`episode_conversations` in [`dataset.py`](../src/mass/dataset.py).

camel-tinker makes one conversation for the orchestrator and one for each worker. The first
message of the orchestrator is the task, the workflow and the directive. The function replaces
it with the bare task. The assignments of the workers do not change. This is the step "replace
each orchestrator's initial workflow prompt with the bare task; retain worker assignments".

If CAMEL replaced a long history with a summary, the prompt is also in the first message after
the summary. The function replaces it there too. The summary call has its own system message.
It is training data in the worker group, as the auxiliary conversations of the paper are. A
summary is text that the model wrote, so it can still name parts of the workflow.

### Windows

`render_windows` in [`dataset.py`](../src/mass/dataset.py).

camel-tinker renders each assistant turn as one example: the prompt that the model saw at that
turn, then the tokens that it sampled. Only the tokens of the turn have loss. System messages,
user messages and tool results have no loss. This is the loss mask of the paper.

Then the function makes windows:

- **Exact packing.** If the tokens of one example are the start of the tokens of the next
  example, the two examples are one sequence with two loss spans. A causal model gives each
  supervised token the same loss in the two forms, because the tokens before it are the same.
  The function compares the token IDs, so it needs no knowledge of the renderer.
- **When packing applies.** It applies when the history that the model gets is the text that
  the model wrote. By default, it does not apply to a turn with reasoning: CAMEL does not send
  the reasoning of a turn back to the model, so the next prompt has different tokens. Then
  each turn stays one example, and the token cost increases with the square of the number of
  turns. There are two methods to train each conversation as one sequence, as in the paper:
  - `model.send_reasoning: true` sends the reasoning back. The model then gets the tokens
    that it wrote, and the prompt of a turn continues the turn before it.
  - A renderer without reasoning (`renderer: {enable_thinking: false}` for Qwen3.5,
    `renderer: {support_thinking: false}` for Qwen3.8 and Qwen4).

  We measured one scripted episode with 9 turns in 3 conversations. The script writes
  reasoning in each turn. The numbers are almost the same for Qwen3, Qwen3.5, Qwen3.8 and
  Qwen4:

  | Setting | Windows | Training tokens | Prompt tokens of the sampling |
  | --- | --- | --- | --- |
  | Default | 9: one for each turn | 100% | 100% |
  | `send_reasoning: true` | 3: one for each conversation | 36% | 101% |
  | A renderer without reasoning | 3: one for each conversation | 34% to 35% | 97% to 100% |

  The script writes one short sentence of reasoning in a turn. A model writes much more. Thus, with
  `send_reasoning`, expect a larger increase of the prompt tokens in a run on Tinker. A
  turn is joined only if the renderer writes the reasoning as the model wrote it, token for
  token. The training plan gives the numbers of your run before you pay for the training.
  [Configuration](configuration.md#reasoning-in-the-history) tells more.
- **The window limit.** A sequence that is longer than `max_window_tokens` (49,152 in the
  paper) becomes more than one window. A later window starts with up to `context_tokens`
  (8,192) of the earlier text, without loss. A supervised token has loss in one window only.
  Such a window does not show the model the start of its conversation. The plan counts these
  windows.

The plan reports how the windows compare with inference: the number of turns that are exact,
and the number with a rewritten prompt. The orchestrator turns have a rewritten prompt, because
the workflow was removed from their first message.

### Fine-tuning

`train_sft` in [`sft.py`](../src/mass/sft.py).

| Part | Paper (Appendix B.2) | Here |
| --- | --- | --- |
| Loss | Mean cross-entropy over the supervised tokens of a window | The same (`reduction="mean"`) |
| Sampler | A task uniformly; orchestrator 1/3, worker 2/3; a window uniformly; with replacement | `draw_schedule` |
| Step | 3 windows | `windows_per_step: 3` |
| Budget | Two nominal epochs of draws | `epochs: 2.0` |
| Optimizer | AdamW, beta1 0.9, beta2 0.95 | Tinker `AdamParams` with the same values |
| Schedule | 5 warmup steps, cosine to 10% of the highest rate | `learning_rate_at` |
| Highest rate | 3e-5 | The value of tinker-cookbook for the base model. You can set 3e-5. |
| LoRA | Rank 64, scaling 128, dropout 0.05 | Rank 64. Tinker has no scaling and no dropout setting. |
| Validation | Before training, each 150 steps, and at the end | `eval_every: 150` |
| Checkpoints | Each 50 steps | At each validation step |
| Selection | The lowest validation loss | The same |

The function draws the full sampling schedule from the seed before it calls Tinker. Thus the
plan has the exact number of tokens, and `max_train_tokens` is a hard limit.

`SFTResult.processed_supervised_tokens` is `N_processed` of Appendix D.2: the supervised
targets of the steps up to the selected checkpoint. `plan.train.supervised_tokens` is
`N_stored`.

## The external evaluation

`evaluate_run` in [`evaluate.py`](../src/mass/evaluate.py). See [Analysis](analysis.md).

## Differences from the paper

| Paper | Here | Effect |
| --- | --- | --- |
| The `qwen-code` agent, served with vLLM | CAMEL agents with their own tools, on Tinker | The traces are not the traces of the paper. |
| 12 private tasks | 12 tasks of our own in the same domains (`tasks/research12.yaml`) | Results are not comparable with the paper. |
| The adapter is merged, and the next cycle starts a new adapter | The next cycle trains the same adapter further (`continue_adapter`) | Tinker does not merge adapters. `continue_adapter: false` trains a new adapter on the base model with the teachers of all cycles. |
| LoRA scaling 128 and dropout 0.05 | The LoRA settings of Tinker | The highest learning rate of the paper does not transfer directly. |
| Each conversation is cut into windows of 49,152 tokens | One example for each turn, with exact packing. The window limit applies only to longer sequences. | The training prompt is the inference prompt. For a model with reasoning, training costs more tokens. |
| The chat template of the agent framework | The renderers of `tml-renderers`, which camel-tinker 0.3 uses for sampling and for training | The prompt of a model is the prompt that Tinker documents for it. |
| Auxiliary conversations are sampled with the worker windows | The same: two groups, the orchestrator, and all other conversations | A summary call of CAMEL is an auxiliary conversation. |
| The texts of `x_eval`, `x_opt` and `w(0)` are not printed | Our texts | |
| One evaluator call for each comparison (not described in detail) | Two calls, in the two orders (`swap_positions`) | Two times the evaluator cost. A position preference gives a tie. |
| A workflow in the search has no directive (Appendix D.3) | The search adds the directive (`search.use_directive`) | Each searched workflow is executed with real sub-agents. |
| Checkpoints each 50 steps, validation each 150 steps | A checkpoint at each validation step | Each saved checkpoint has a validation loss. |
| GPT-5.5 and Claude Opus 4.8 as external judges | The judges that you configure | Without a judge, the base model judges, and the report says so. |

## What the paper reports, for reference

These numbers are from the paper. This repository did not reproduce them.

- Two cycles with Qwen3.6-27B. The win rate against the base model on three test tasks goes
  from 53.9% (`L1`) to 69.9% (`L2`).
- On four research benchmarks, the score for each output token of `L2` is 1.2 to 1.6 times that
  of the base model.
- The evaluator accuracy goes from 0.73 to 0.93, although training uses only task-solving
  trajectories.
- A student that is trained on multi-agent trajectories gets a 68.3% win rate. A single-agent
  student with approximately 1.4 times the training tokens gets 64.0%.
