# mass

[![CI](https://github.com/muuki2/mass/actions/workflows/ci.yml/badge.svg)](https://github.com/muuki2/mass/actions/workflows/ci.yml)
[![License](https://img.shields.io/badge/license-Apache--2.0-blue)](LICENSE)

**Multi-Agent Self-Supervision (MASS): recursive self-improvement of a model, with CAMEL agents
on Tinker.**

This repository implements the method of the paper
[*Recursive Self-Improvement through Multi-Agent Self-Supervision*](https://arxiv.org/abs/2610.12176)
(Lee et al., 2026). It uses [camel-tinker](https://github.com/muuki2/camel-tinker), which
connects [CAMEL-AI](https://github.com/camel-ai/camel) agents to
[Tinker](https://tinker-docs.thinkingmachines.ai), the LoRA training API from Thinking Machines.

In MASS, one model has three roles: it solves the tasks, it evaluates the results, and it
optimizes its own way of working. The method alternates two steps:

1. **Workflow search.** The model proposes a multi-agent workflow for each task: sub-agents
   with roles, instructions and output contracts, and the order of their calls. It executes
   the workflow, compares the result with the best result, and keeps the better workflow.
2. **Fine-tuning.** The model runs each task many times with its best workflow. It ranks the
   runs, and it trains on the conversations of the orchestrator and of the sub-agents. The
   workflow is removed from the training prompt, so the model learns to coordinate without it.

The trained model then has all three roles in the next cycle.

```mermaid
flowchart LR
    subgraph cycle["One MASS cycle with the model L(g)"]
        direction LR
        O["Optimizer<br/>proposes a workflow"] --> X["Executor<br/>orchestrator + sub-agents"]
        X --> E["Evaluator<br/>compares workspaces"]
        E -- "feedback" --> O
        E -- "best workflow" --> T["M runs for each task<br/>Bradley-Terry ranking"]
        T --> S["Fine-tuning on Tinker<br/>orchestrator + worker windows"]
    end
    S -- "L(g+1) takes all three roles" --> O
```

## Status

- **This is an independent implementation.** It does not use the code of the authors, and it
  is not a product of Sakana AI, UC Berkeley, CAMEL-AI.org or Thinking Machines.
- **The code is tested offline.** 287 tests run the full loop with a scripted model and a fake
  Tinker service: workflow search, teacher collection, the tournament, the dataset, training,
  checkpoint selection, a second cycle, and the evaluation. They also test what happens when
  a model call fails, when a limit stops a run, and when a run continues. The tests use the
  real renderers and tokenizers of four Qwen models and of Inkling 2 Mini, which write
  reasoning and tool calls in four different formats.
- **One experiment ran on the Tinker service. The results of the paper are not reproduced
  here.** [The DABstep experiment](docs/dabstep.md#the-experiment) ran one MASS round with the
  free tier of Inkling 2 Mini: the search, the teacher collection, the training, and the
  measurement of the base model and of the trained model on 100 held-out tasks. The trained
  model delegates to sub-agents without a workflow, as the paper reports. It did not write
  more answers, and it uses two to four times the output tokens. Its accuracy is not known
  yet. A run
  on Tinker can cost money. Start with `configs/small.yaml`, and read
  [Cost and safety](docs/cost-and-safety.md) first.

## What this implementation gives you

- **The method of the paper, complete.** Algorithms 1, 2 and 3, the teacher execution
  directive, the role-weighted sampler, the training schedule, checkpoint selection by
  validation loss, the external evaluation, the behavioral audit and the workflow-information
  estimates. [Method](docs/method.md) connects each part of the paper to the code.
- **Training on the tokens that the model sampled.** camel-tinker records the token IDs of
  each response and a fingerprint of each prompt. The training windows use these tokens. The
  plan tells you how many turns are the same as inference.
- **Exact packing.** If one training example is the start of the next example, the two are one
  sequence with two loss spans. This gives the same loss for fewer tokens. By default, a model
  that reasons in each turn gets no packing, because CAMEL removes the reasoning from the
  history. With `model.send_reasoning: true`, the model gets its reasoning back, and each
  conversation trains as one sequence. In the scripted offline run, this needs 36% of the
  training tokens. See [Method](docs/method.md#windows).
- **Hard limits on cost.** `max_sample_tokens` limits all sampling of a run.
  `sft.max_train_tokens` limits the training of a cycle. The training plan gives the exact
  number of tokens before a call to Tinker.
- **A run that continues.** Each episode, each judgment and each search step is a file. A run
  that stopped continues from these files and does not pay for the same work again. A failed
  model call is not saved as a result.
- **Work at the same time.** Episodes and judgments run in threads on one sampling client. The
  trainer sends the next optimizer step to Tinker before the last step returns.
- **A loop that you can try without cost.** `mass.testing` has a fake Tinker and a scripted
  model for all roles.
- **A measurement on a benchmark with checked answers.** `mass benchmark` runs each model
  alone on held-out tasks, in trials with matched seeds, and reports the accuracy and the
  score for each output token. `mass dabstep prepare` makes the tasks of the DABstep
  benchmark. See [The DABstep experiment](docs/dabstep.md).
- **A container for the commands of the agents.** The Docker image runs the `mass` command as
  a user without rights. A command that the model writes cannot read the API key and cannot
  change the code. See [Docker](docs/docker.md).

## Install

You need Python 3.11 or later.

```bash
pip install "mass-rsi @ git+https://github.com/muuki2/mass"
```

You also need `git`: mass takes camel-tinker from its repository, at the commit of the pull
request that adds `send_reasoning`. PyPI does not have that version of camel-tinker yet.

For development:

```bash
git clone https://github.com/muuki2/mass && cd mass
pip install -e ".[dev]"
```

The renderers and tinker-cookbook need PyTorch 2.11 or later, which is a large download. If
you do not need a GPU, install the CPU version of PyTorch first:

```bash
pip install --index-url https://download.pytorch.org/whl/cpu torch
```

You can also use the Docker image, which has all dependencies:

```bash
docker build -t mass .
docker run --rm --network none --entrypoint python mass /app/examples/offline_demo.py
```

## Try the loop without cost

The demo runs two MASS cycles and the evaluation with a scripted model. It needs no API key and
no network.

```bash
python examples/offline_demo.py --out runs/demo
```

It prints the path of the best workflow of each search, the selected teachers, the training
plan and the evaluation tables. The files of the run are in `runs/demo/run`. The demo shows the
steps of the method. It does not show that a model improves.

`--model Qwen/Qwen3.8-27B` runs the demo with the renderer and the tokenizer of that model.
`--model thinkingmachines/Inkling-2-Mini` is also possible.
`--send-reasoning` sends the reasoning of the earlier turns back to the model. Compare the
training plan with and without it.

## Run on Tinker

> **WARNING: Tinker charges for each token that it samples and trains.** Set the two limits in
> the configuration to the cost that you agree to pay. Use a small model first.

1. Put your Tinker API key in the environment:

   ```bash
   export TINKER_API_KEY=tml-...
   ```

2. Run the search and the teacher collection, and look at the training plan. This step samples
   from Tinker. It does not train.

   ```bash
   mass run configs/small.yaml --stop-after plan
   ```

3. Train, and then evaluate the trained model against the base model:

   ```bash
   mass run configs/small.yaml
   mass evaluate configs/small.yaml
   ```

`mass status configs/small.yaml` shows the state of a run. If a run stops, give the same
command again: the run continues.

[`configs/paper.yaml`](configs/paper.yaml) has the settings of the paper. It is a large run.
Its tasks run shell commands that the model writes, so use the container and `--allow-exec`:

```bash
docker build -t mass .
docker run --rm -e TINKER_API_KEY -v "$PWD/runs:/work/runs" \
  --read-only --tmpfs /tmp --cap-drop ALL --security-opt no-new-privileges \
  mass run configs/paper.yaml --stop-after plan --allow-exec
```

[Docker](docs/docker.md) tells what the container protects and what it does not protect.

## Use it from Python

```python
from mass import MassRun, evaluate_run, load_config

run = MassRun(load_config("configs/small.yaml"))
run.run(stop_after="plan")  # Search and collect. Make the training plan. Do not train.
models = run.run()  # Train. models[0] is the base model, models[1] is L1.
report = evaluate_run(run)  # Bare-prompt rollouts and pairwise judgments.
```

Each step is also a function that you can call alone:

```python
from mass import (
    MultiAgentExecutor,
    PairwiseEvaluator,
    SearchConfig,
    Task,
    TinkerModel,
    ModelSpec,
    WorkflowOptimizer,
    collect_teachers,
    episode_conversations,
    optimize_workflow,
    train_sft,
)

model = TinkerModel(ModelSpec("Qwen/Qwen3.5-4B"))  # One model for all three roles.
task = Task("demo", "Write a small library and its tests.")
search = optimize_workflow(  # Algorithm 2.
    task,
    "runs/demo/search",
    agent=model,
    evaluator=PairwiseEvaluator([model]),
    optimizer=WorkflowOptimizer(model),
    executor=MultiAgentExecutor(),
    config=SearchConfig(iterations=3),
)
teachers = collect_teachers(  # Algorithm 3: runs and ranking.
    task,
    search.best_workflow,
    "runs/demo/teachers",
    agent=model,
    evaluator=PairwiseEvaluator([model]),
    executor=MultiAgentExecutor(),
)
```

## The paper and the code

| Paper | Code |
| --- | --- |
| Workflow `w = {h, (r, u, c)}`: hops, roles, instructions, output contracts | [`workflow.py`](src/mass/workflow.py) |
| Agent `A(x + w; L)`: an orchestrator and its sub-agents in one workspace | [`executor.py`](src/mass/executor.py), [`tools.py`](src/mass/tools.py), [`workspace.py`](src/mass/workspace.py) |
| Evaluator `L_eval`: pairwise comparison of two workspaces, with a rationale | [`evaluator.py`](src/mass/evaluator.py) |
| Optimizer `L_opt` with the prompt `x_opt` and the structure emphasis | [`optimizer.py`](src/mass/optimizer.py), [`prompts.py`](src/mass/prompts.py) |
| Algorithm 2: workflow optimization, an evolution with one elite | [`search.py`](src/mass/search.py) |
| Algorithm 3: M runs, pairwise tournament, Bradley-Terry scores, top K | [`collect.py`](src/mass/collect.py), [`tournament.py`](src/mass/tournament.py) |
| Bare task in the training prompt, windows, loss on assistant tokens only | [`dataset.py`](src/mass/dataset.py) |
| SFT: 1/3 orchestrator and 2/3 worker windows, warmup and cosine, lowest validation loss | [`sft.py`](src/mass/sft.py) |
| Algorithm 1: the recursive loop | [`loop.py`](src/mass/loop.py) |
| External judges, win share `W / (W + L)`, evaluator accuracy, the directive control | [`evaluate.py`](src/mass/evaluate.py) |
| Delegation, code handoff, subagent revision, main edit (Table 2) | [`analysis/behavior.py`](src/mass/analysis/behavior.py) |
| Task information and component redundancy of workflows (Section 4.3) | [`analysis/infoflow.py`](src/mass/analysis/infoflow.py) |
| Teacher execution directive (Appendix B.3), without a change | [`prompts.py`](src/mass/prompts.py) |

## Differences from the paper

These are the most important differences. [Method](docs/method.md#differences-from-the-paper)
has the full list.

- **The agent.** The paper uses the `qwen-code` agent. This implementation uses CAMEL agents
  with its own tools: four file tools, a command tool, and the `agent` tool for delegation.
- **The tasks.** The 12 tasks of the paper are private. [`tasks/research12.yaml`](tasks/research12.yaml)
  has 12 tasks of our own in the same three domains, with the same split.
- **The adapter.** The paper merges the adapter into the model and starts a new adapter for the
  next cycle. Tinker does not merge adapters. Here, the next cycle trains the same adapter
  further. The paper also sets a LoRA scaling factor and a dropout. Tinker has no such settings.
- **The training examples.** The paper cuts each conversation into windows. Here, each assistant
  turn has the prompt that the model saw, and turns are joined only if the tokens permit it.
  The window limit of the paper applies only to a sequence that is longer than the limit.
- **Position bias.** The self-evaluator judges each pair in the two orders. A judge that
  prefers a position gives a tie. The paper does not describe this step. You can set it off.

## Safety

- **Commands that the model writes can run on your machine.** This is off by default
  (`agent.allow_exec`). If you set it on, use the [Docker image](docs/docker.md). A workspace
  is a folder, not a sandbox.
- **Commands do not get your API keys from the environment.** A command gets `PATH`, the locale
  and a `HOME` in its workspace. On Linux, and thus in the container, a command also cannot
  read the key from the `mass` process. On macOS it can. A command can use the network.
- **Self-improvement here is narrow.** The loop changes a LoRA adapter on your Tinker account
  with supervised training on its own task trajectories. It does not change its own code, its
  tools or its limits.

## Documentation

| Page | Contents |
| --- | --- |
| [Method](docs/method.md) | Each part of the paper and where it is in the code. The differences. |
| [Configuration](docs/configuration.md) | All settings of a run, and the files of a run folder. |
| [Cost and safety](docs/cost-and-safety.md) | What costs money, the limits, and command execution. |
| [Analysis](docs/analysis.md) | The evaluation, the behavioral audit, and the workflow-information estimates. |
| [The DABstep experiment](docs/dabstep.md) | A prepared experiment on a public data-analysis benchmark: the split, the measurement, the commands, and the cost. |
| [Docker](docs/docker.md) | The image for the `mass` command, what it protects, and the checks in a container. |
| [Development](docs/development.md) | The checks, the offline tests, and the fake Tinker. |

## Citation

If you use the method, cite the paper:

```bibtex
@article{lee2026mass,
  title   = {Recursive Self-Improvement through Multi-Agent Self-Supervision},
  author  = {Lee, Hyunin and Xu, Jinglue and Seely, Jeffrey and Lee, Donghyun and
             Sojoudi, Somayeh and Zaharia, Matei and Tang, Yujin},
  journal = {arXiv preprint arXiv:2610.12176},
  year    = {2026}
}
```

## Acknowledgements

mass uses [camel-tinker](https://github.com/muuki2/camel-tinker),
[CAMEL-AI](https://github.com/camel-ai/camel), the
[Tinker SDK](https://tinker-docs.thinkingmachines.ai),
[tinker-cookbook](https://github.com/thinking-machines-lab/tinker-cookbook), and the renderers
of `tml-renderers`.

[`dabstep_scorer.py`](src/mass/benchmarks/dabstep_scorer.py) is a port of the scoring function
of [DABstep](https://huggingface.co/spaces/adyen/DABstep) (Egg et al., 2025), and the task
prompt of the DABstep tasks is the prompt of its baseline agent. They have the license CC BY
4.0.

## License

Apache-2.0. See [LICENSE](LICENSE).
