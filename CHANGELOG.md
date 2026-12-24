# Changelog

This file records all important changes to this project. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/). The project uses
[Semantic Versioning](https://semver.org/).

## [Unreleased]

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
