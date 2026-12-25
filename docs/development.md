# Development

## The checks

1. Install the package with the development tools:

   ```bash
   pip install -e ".[dev]"
   ```

2. Run the checks:

   ```bash
   ruff check . && ruff format --check . && mypy && pytest
   ```

CI runs the same checks on Python 3.11, 3.12 and 3.13, and then the offline demo. In CI, the
tests cannot connect to the network. CI also runs each week, to find a new version of a
dependency that breaks the package.

A deprecation warning for the code of mass or for the tests is an error in the tests.
tinker-cookbook removes a deprecated name one minor version after it starts to warn. Thus the
tests fail before the name is removed.

## The checks in Docker

The `checks` target of the `Dockerfile` makes a clean Linux environment with the newest
versions of the dependencies:

```bash
docker build --target checks -t mass-checks .
docker run --rm --network none mass-checks
```

The container runs the same four checks and one cycle of the offline demo, without a network.
[Docker](docker.md) tells more, also about the image for the `mass` command.

## The offline tests

The tests do not use the network and need no API key. [`mass.testing`](../src/mass/testing.py)
has the stand-ins:

- **The real renderers.** The tests use the renderers of `tml-renderers`, and each renderer
  contains its real tokenizer. Thus the tests need no download, and they use the real
  rendering code of camel-tinker, with the real loss masks and the real prompt fingerprints.
- **`PolicySamplingClient`**: a Tinker sampling client that gets each completion from a
  function. The function gets the text of the prompt. It writes the completion in the format
  of Qwen3. For a different model, the client changes the completion into the format of
  that model.
- **`MODELS`**: the five models that the fakes can play: `Qwen/Qwen3-8B`, `Qwen/Qwen3.5-4B`,
  `Qwen/Qwen3.8-27B`, `Qwen/Qwen4-35B-A3B` and `thinkingmachines/Inkling-2-Mini`. They write
  reasoning and tool calls in four different formats. The tests run an episode, a context
  summary and a full MASS cycle with each of them.
- **`FakeServiceClient`** and **`FakeTrainingClient`**: they record each training call. A test
  can set the validation loss of each pass, and thus decide which checkpoint is the best.
- **`team_policy`**: a function that plays all roles. With `workers_think=True`, each turn of
  each agent starts with reasoning, as the turns of a model with reasoning do. The
  orchestrator calls an engineer and a reviewer. The engineer writes a solution and a metrics file. The reviewer reads and edits
  the solution. The evaluator prefers the workspace with the higher score. The optimizer
  proposes workflows of a known quality.

With these, a test knows the correct result of each step: which proposals the search accepts,
the Bradley-Terry order of the runs, and the selected checkpoint.

| File | What it tests |
| --- | --- |
| `test_workflow.py` | Workflows, guardrails, prompts, tasks. |
| `test_workspace.py` | File limits, commands, digests, tools, the loop guard. |
| `test_executor.py` | Episodes, records, statuses, limits, saved episodes, failed calls, the sampling budget. |
| `test_evaluator.py` | Verdicts, the two orders, the cache, the optimizer. |
| `test_tournament.py` | Pair designs and Bradley-Terry scores. |
| `test_search.py` | Algorithm 2, and the teacher collection of Algorithm 3. |
| `test_dataset.py` | The bare-task rewrite, exact packing, windows. |
| `test_sft.py` | The sampler, the schedule, the plan, checkpoint selection. |
| `test_loop.py` | Algorithm 1 for two cycles, continued runs, the evaluation, the command. |
| `test_analysis.py` | The behavioral audit and the information estimates. |
| `test_benchmark.py` | The measurement with checked answers: trials, seeds, scores, files of answers. |
| `test_dabstep.py` | The scoring function of DABstep, the families of questions, the split, the files. |

## What the offline tests do not show

- **They do not call Tinker.** The fake service accepts each request. The Tinker calls are the
  calls that camel-tinker makes in its own live tests (`forward_backward`, `optim_step`,
  `forward`, `save_weights_for_sampler`, `save_state`, `create_training_client_from_state`,
  `sample`), with the same arguments.
- **They do not show that a model improves.** The scripted model does not learn.
- **They use the renderers of five models.** For a different model, read the training
  plan before you train: it gives the number of turns that are exact.
- **They do not show that the prompt of a renderer is the prompt that the model expects.**
  That is the work of `tml-renderers` and of the live tests of camel-tinker.

Before a first run on the service, run `mass run configs/small.yaml --stop-after plan` and read
the plan.

## Rules for a change

- Add a test that fails without the change.
- Keep the offline tests offline. Use `mass.testing`.
- Training must show the model the prompt that it saw at inference, then the tokens that it
  sampled. The removal of the workflow from the first message of the orchestrator is the one
  planned difference.
- If you change a default that comes from the paper, add the difference to
  [Method](method.md#differences-from-the-paper).
- The documents and the docstrings use simplified technical English: short sentences, the
  active voice, one word for one meaning.
