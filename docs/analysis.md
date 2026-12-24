# Analysis

This page describes the measurements of the paper that this repository implements: the
external evaluation, the behavioral audit, and the workflow-information estimates.

## The external evaluation

```bash
mass evaluate CONFIG [--rollouts N] [--evaluator-accuracy] [--generic-directive]
```

`evaluate_run` in [`evaluate.py`](../src/mass/evaluate.py). This is Section 4.1 and
Appendix C of the paper.

1. Each model `L(g)` of the run executes each task `rollouts` times with the **bare task
   prompt**: no workflow and no directive. The agent has the same tools as in the loop, with
   the `agent` tool. Rollout `i` has the same seed for each model.
2. Rollout `i` of `L(g)` is compared with rollout `i` of `L(0)`, and with rollout `i` of
   `L(g-1)`. Each rollout is in the comparison, also if a limit stopped it.
3. A panel of judges compares the two workspaces. With two judges and three seeds, each pair
   has six judgments, as in the paper.
4. The win share is `W / (W + L)` over all judgments. Ties are not in the share.

The report is in `eval/report.md` and `eval/report.json` in the run folder. It has one table
for each pair of models, in the layout of Table 5 of the paper, with the pooled results of the
training tasks and of the test tasks.

**The judges.** Set `external.judges` to models that are not in the loop. The judgments are
only for the report. They do not go back to the agents or to the optimizer. If you set no
judge, the base model judges the pairs, and the report says that this is not an external
evaluation.

**The evaluator accuracy.** With `--evaluator-accuracy`, each model of the run also judges the
pairs of `L(1)` against `L(0)` as a self-evaluator. The accuracy is the fraction of pairs for
which the self-evaluator and the panel prefer the same workspace (Figure 3c). A pair for which
the panel has no preference is not counted.

**The generic-directive control.** With `--generic-directive`, each model gets the same
directive, which tells it to form a team of three to six roles (Appendix C.4). The control
shows the coordination that a model has when the prompt asks for it. The bare-prompt
evaluation shows the coordination that a model uses without such a request. The output of the
control is in the folder `eval_directive`.

Read the limits of these numbers in the paper too: the judgments of one pair are repeated
assessments of the same two outputs. They are not independent executions.

## The behavioral audit

```bash
mass audit FOLDER...
```

`audit_episodes` in [`analysis/behavior.py`](../src/mass/analysis/behavior.py). This is
Section 5.2 and Appendix G.

The audit reads the event log of each episode (`events.jsonl`). It counts the episodes that
show each of four behaviors:

| Behavior | Definition |
| --- | --- |
| Delegation | A worker returns a report without a tool error. |
| Code handoff | A worker writes a Python file and returns. Then a different worker reads that file. The first worker must be the last writer of the file. |
| Subagent revision | A later worker writes or edits Python code of a different worker that has returned. |
| Main edit | The orchestrator writes or edits Python code of a worker after that worker has returned. |

The audit counts only explicit file tools. A read through an import or through a shell command
is not counted. Thus the counts are lower limits.

The evaluation report has the same table for the bare-prompt rollouts of each model (Table 2a).
If the count of delegations increases from `L(0)` to `L(1)`, the trained model uses
coordination that the prompt did not ask for.

## The workflow-information estimates

```bash
mass infoflow CONFIG [--generation G] [--iterations 3,6,9,11]
```

[`analysis/infoflow.py`](../src/mass/analysis/infoflow.py). This is Section 4.3 and
Appendix F.

The analysis follows the best workflow of each task through the search. For each sub-agent, it
embeds four components: the role, the instruction, the output contract, and the hop sequence
of its workflow. It embeds the task description too. Then it calculates:

- **Task information** `I(Z_c; T)`: how much a component tells about its task. A component
  that changes much between tasks has high task information.
- **Component redundancy** `TC(Z)`: the total correlation of the four components. The
  task-centered version subtracts the mean of each task first.

The estimates are Gaussian proxies in nats. The steps are those of the paper: chunks of a long
text are embedded and averaged, each component is reduced to 10 whitened principal components,
the covariances have a shrinkage of 0.1, and the permutation adjustment subtracts the estimate
of shuffled data over 400 repetitions.

The claim of the paper is that the search moves task information into the contracts and the
hops, and that the roles and the instructions become more general.

**The embedding function.** The paper uses `text-embedding-3-large` and `all-mpnet-base-v2`.
The command uses `hashing_embedder`, which needs no model and no download. It is enough for a
first look. For the numbers of a report, call the functions with a sentence-embedding model:

```python
from sentence_transformers import SentenceTransformer  # Not a dependency of mass.
from mass.analysis import embed_workflows, information_report

model = SentenceTransformer("all-mpnet-base-v2")
embeddings = embed_workflows(workflows, task_prompts, model.encode)
report = information_report(embeddings)
```

**Limits.** The estimates need many sub-agents: the paper has 43 to 51. With few tasks, the
covariances are not stable. The hop embedding is our reading of "resampled at eight phase
anchors": the sequence of hop embeddings is interpolated at eight positions from the first hop
to the last. The estimates describe the text of the workflows. They do not measure the
messages of an execution.

## Token counts

- `Episode.generated_tokens` is the completion tokens of all requests of an episode
  (`N_gen` in Appendix D.3). The evaluation report gives the mean for each model.
- `plan.train.supervised_tokens` in `sft/result.json` is the stored supervision `N_stored`.
- `processed_supervised_tokens` is the supervision that the selected checkpoint saw
  (`N_processed` in Appendix D.2). The draws are with replacement, so the two numbers are
  different.
