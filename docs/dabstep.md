# The DABstep experiment

This page describes an experiment that tests MASS on a benchmark that the paper does not use:
[DABstep](https://arxiv.org/abs/2506.23719) (Data Agent Benchmark for Multi-step Reasoning,
Egg et al., 2025), a benchmark of payments-analytics questions from Adyen.

> **Status: the experiment is prepared, and it did not run.** Each step is tested offline
> with a scripted model, also in the container with the real data of the benchmark. No step
> ran on Tinker. This page has no results.

## The question

Does one MASS round on some tasks of the benchmark make the model better on other tasks of
the benchmark, when the model works alone and gets no workflow?

1. Measure the base model `L0` on held-out tasks.
2. Run one MASS round on training tasks: workflow search, teacher collection, fine-tuning.
   The round uses no answers. It trains on the judgments of the model itself.
3. Measure the trained model `L1` on the same held-out tasks, with the same seeds.
4. Compare the accuracy, and the score for each output token.

The final numbers come from the answers of the benchmark, not from a judgment of the model.

## The benchmark

We checked these facts in the dataset [`adyen/DABstep`](https://huggingface.co/datasets/adyen/DABstep)
on 2026-12-25:

| Fact | Value |
| --- | --- |
| Tasks of the main set | 450: 72 easy and 378 hard |
| Public answers of the main set | None. The leaderboard scores a file of answers. |
| Developer set | 10 tasks with public answers (3 easy, 7 hard). 6 of them are also in the main set. |
| Data | 7 files, 24 MB: a table of 138,236 payments, the fee rules, and documentation |
| Answer | A short text: a number, a name, or a list. Each task has guidelines for the format. |
| Scoring | A function that compares the answer with the correct answer, with tolerances |
| License | CC BY 4.0 |

An agent needs code and the files only. It needs no network.

**The hard tasks are few questions with many parameters.** The paper of the benchmark says
that the hard tasks come from 23 core questions. From the text of the questions, we find 16
families: for example, "What are the total fees that `<merchant>` paid in `<month>`?" is one
family of 25 tasks. Thus a random split would put the same question in the training tasks and
in the held-out tasks, with a different merchant or month. The split of this experiment keeps
6 families out of the training tasks.

## The design

### The split

`mass dabstep prepare` makes the split. The seed is 0.

| Group | Tasks | Selection |
| --- | ---: | --- |
| Training | 40 | Hard tasks of 10 families, 4 tasks of each family |
| Held-out: `easy` | 30 | Easy tasks |
| Held-out: `hard_seen` | 30 | Hard tasks of the 10 training families, with other parameters |
| Held-out: `hard_unseen` | 40 | Hard tasks of the 6 families that have no training task |
| Developer set | 10 | Not in the split. For a local test of the scoring. |

- `hard_unseen` is the test of the question of this page. `hard_seen` shows what the model
  learned for the questions of the training tasks. The report gives each group its own table.
- The families are an estimate from the text of the questions. The benchmark does not publish
  its core questions. All hard tasks use the same fee rules, so `hard_unseen` is not a
  different subject.
- `data/dabstep/split.json` has the task IDs and the families.

### The agent

- The prompt of a task is the task prompt of the baseline agent of the benchmark, with the
  question and its guidelines. Two sentences follow: the names of the data files, and the
  instruction to write the answer to `answer.txt`.
- The data folder is a read-only volume of the container. The `read_file` tool reads its
  files (`agent.data_dirs`), and the commands of the agent read them with Python and pandas.
- In the measurement, a model works alone: it gets the bare task prompt, with the same tools
  as in the MASS round, also the `agent` tool. This is the method of the paper for public
  benchmarks (Appendix C.5).

### The measurement

`mass benchmark` does the measurement, as the paper does it for public benchmarks:

- Each model runs each held-out task in three trials. Trial `i` has the same sampling seed for
  the two models.
- The answer of an episode is the text of `answer.txt`. An episode without this file has a
  wrong answer. An episode that a limit stopped stays in the result.
- An episode in which a call to Tinker failed has no score. The report gives the number of
  these episodes, and the same command executes them again. Thus an error of the service is
  not a wrong answer of a model.
- The accuracy of a trial is the fraction of correct answers. The report gives the mean and
  the sample standard deviation of the three trial values.
- The report gives the output tokens for each task, and the score for each output token as a
  ratio to `L0`. The paper reports this ratio.
- The report also gives the accuracy difference to `L0` with a 95% interval. The interval
  comes from draws of the tasks with replacement.

With 100 tasks and three trials, a difference of a few points is not more than noise. Read
the interval.

### The settings

[`configs/dabstep.yaml`](../configs/dabstep.yaml):

| Setting | Value | Paper |
| --- | --- | --- |
| Model | `Qwen/Qwen4-35B-A3B` | Qwen3.6-27B |
| Rounds | 1 (`L0` to `L1`) | 2 |
| Proposals for each task (`I`) | 4 | 10 |
| Runs for each task (`M`), selected (`K`) | 6, 4 | 18, 16 |
| Training conversations | 40 tasks × 3 runs | 119 trajectories |
| Sampling | temperature 0.6, top-p 0.95, top-k 20 | The same |
| `send_reasoning` | on | Not known |

- The model has reasoning and a low price in the price list of Tinker (see
  [The cost](#the-cost)), and camel-tinker ran its live tests with it. To use a different
  model, change `model.model`.
- `send_reasoning` is on, because the renderer of this model keeps the earlier reasoning in
  the prompt, and CAMEL removes it. With the setting, each conversation trains as one
  sequence. See [Configuration](configuration.md#reasoning-in-the-history). The two models
  have the same setting, so the comparison is fair. The pilot is the first run of this
  setting on Tinker.

## Score the held-out tasks

The answers of the held-out tasks are not public. There are two methods to get a score.

**1. The leaderboard (official).** `mass benchmark` writes one file of answers for each model
and each trial, in `runs/dabstep/benchmark/submissions`. With `--all-task-ids`, a file has a
row for each of the 450 tasks, as the leaderboard needs. The tasks that the run did not
execute have the answer `Not run`.

- Give each file to the form of the [leaderboard](https://huggingface.co/spaces/adyen/DABstep).
  The form needs a Hugging Face account, an organisation, an agent name and an e-mail address.
  It accepts each pair of organisation and agent name one time. Thus two models and three
  trials are six files with six agent names.
- The leaderboard then publishes the file and the score of each task in the dataset
  (`data/task_scores`). Download the scores, and give them to `mass benchmark` with
  `--task-scores L0-trial1=FILE`.
- The public table of the leaderboard shows the accuracy for all 450 tasks. The tasks that
  the run did not execute count as wrong there. Thus the entry shows a low number.

**2. Local references.** `--references FILE` gives correct answers in a JSONL file
(`task_id`, `answer`), and `--scorer dabstep` uses the scoring function of the leaderboard.
For the developer set, `mass dabstep prepare` writes this file from the public answers.

For the held-out tasks, the dataset has the data for such a file: for each file of answers
that the leaderboard scored, it publishes the answer and the score of each task. An answer
with the score `true` is an answer that the leaderboard accepted. This repository has no tool
that makes a references file from these rows, because that file is a copy of answers that
the authors of the benchmark keep out of public files. If you use this method, do not publish
the file, and say in a report that the scores are not the scores of the leaderboard.

A model never gets a correct answer in the two methods.

## Run the experiment

> **WARNING: Each step from step 3 calls Tinker and costs money.** Read
> [Cost and safety](cost-and-safety.md) and [Docker](docker.md) first.

1. Download the benchmark and make the tasks. The path is the path of the data in the
   container.

   ```bash
   mass dabstep prepare --context-dir /work/data/dabstep/context
   ```

   The command writes the files to `data/dabstep`. Git ignores this folder.

2. Build the image, and set the key:

   ```bash
   docker build -t mass .
   export TINKER_API_KEY=tml-...
   mkdir -p runs
   ```

   Each command that follows has this form. `CONFIG` and the arguments change:

   ```bash
   docker run --rm -e TINKER_API_KEY \
     -v "$PWD/runs:/work/runs" -v "$PWD/data/dabstep:/work/data/dabstep:ro" \
     --read-only --tmpfs /tmp --cap-drop ALL --security-opt no-new-privileges \
     --memory 8g --pids-limit 2048 \
     mass <command> CONFIG <arguments> --allow-exec
   ```

3. **The pilot.** It has 4 training tasks and the 10 tasks of the developer set. It shows that
   each step operates on Tinker, and it gives the tokens that one episode needs.

   ```text
   mass benchmark configs/dabstep-pilot.yaml --trials 1 --scorer dabstep \
       --references data/dabstep/dev_references.jsonl
   mass run configs/dabstep-pilot.yaml --stop-after plan
   mass run configs/dabstep-pilot.yaml
   mass benchmark configs/dabstep-pilot.yaml --trials 1 --scorer dabstep \
       --references data/dabstep/dev_references.jsonl
   ```

   The first command measures `L0`. The last command runs only `L1`: the episodes of `L0` are
   in the run folder. Read `runs/dabstep-pilot/benchmark/report.md`, and the training plan
   that the second command prints. Then set the limits of `configs/dabstep.yaml`.

4. **The base model.** Three trials of 100 tasks:

   ```text
   mass benchmark configs/dabstep.yaml --trials 3 --all-task-ids data/dabstep/task_ids.txt
   ```

5. **The MASS round.** Look at the plan before the training:

   ```text
   mass run configs/dabstep.yaml --stop-after plan
   mass run configs/dabstep.yaml
   ```

6. **The trained model.** The same command as in step 4. It runs only `L1`.

7. **The scores.** Get the scores of the six files of answers (see above), and make the
   report:

   ```text
   mass benchmark configs/dabstep.yaml --trials 3 --all-task-ids data/dabstep/task_ids.txt \
       --task-scores L0-trial1=FILE --task-scores L1-trial1=FILE ...
   ```

   This command does not call Tinker again: the episodes are in the run folder.

`mass status CONFIG` shows the state of a run. If a command stops, give it again: the run
continues.

## The cost

The limits of the configurations are hard limits. The table has the cost of each limit with
the prices of Tinker for `Qwen/Qwen4-35B-A3B`, as its price list showed them on 2026-12-25
("as of October 19, 2026"): 0.12 USD for one million prompt tokens, 0.96 USD for one million
sampled tokens, and 0.65 USD to 0.92 USD for one million training tokens.

| Configuration | Limit | Cost of the limit |
| --- | --- | --- |
| Pilot | `max_sample_tokens`: 30 million | 3.60 USD (only prompt tokens) to 28.80 USD (only sampled tokens) |
| Pilot | `sft.max_train_tokens`: 5 million | 4.60 USD |
| Experiment | `max_sample_tokens`: 400 million | 48 USD (only prompt tokens) to 384 USD (only sampled tokens) |
| Experiment | `sft.max_train_tokens`: 60 million | 55 USD |

- An agent run has many more prompt tokens than sampled tokens. In the scripted offline run,
  96% of the sampling tokens are prompt tokens. We do not know this number for a model.
- We do not know how many tokens one episode of this benchmark needs. The pilot gives this
  number. The experiment has approximately 1,040 episodes: 200 in the search, 240 in the
  teacher collection, and 600 in the two measurements.
- Check the prices before you start. They can change.

## What is tested

- The scoring function is a port of the function of the leaderboard. It gives the same
  result as the original for 200,007 pairs of answers, which we made from six public files of
  answers. The test cases of the original are tests of this repository.
- `mass dabstep prepare` compares each downloaded file with a checksum.
- In the container, with the real data as a read-only volume and without a network, a
  scripted agent read the documentation with `read_file`, calculated two answers of the
  developer set with pandas, and wrote `answer.txt`. `mass benchmark` scored the two answers
  as correct and wrote a file of answers with 450 rows.
- The offline tests run a MASS round and the measurement with a scripted model.

## What is not tested

- No step ran on Tinker. We do not know the accuracy of the model on this benchmark.
- We did not give a file of answers to the leaderboard.
- The pilot is the first run of `send_reasoning` on Tinker.
- The context length of `Qwen/Qwen4-35B-A3B` on Tinker is 64K or 256K tokens, by the model
  ID. `mass` gets the length from Tinker when the run starts. We did not check which length
  this model name gives.

## Differences from the paper

| Paper | Here |
| --- | --- |
| Trains on 9 private research tasks, and measures on public benchmarks of other tasks | Trains on tasks of the benchmark, and measures on other tasks of the same benchmark |
| Two rounds | One round |
| The `qwen-code` agent | The CAMEL agent of this repository |
| The benchmarks give partial scores | A task is correct or wrong |
