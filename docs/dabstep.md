# The DABstep experiment

This page describes an experiment that tests MASS on a benchmark that the paper does not use:
[DABstep](https://arxiv.org/abs/2506.23719) (Data Agent Benchmark for Multi-step Reasoning,
Egg et al., 2025), a benchmark of payments-analytics questions from Adyen.

> **Status: the experiment ran on Tinker from 2026-12-25 to 2026-12-31, with the free tier of
> Inkling 2 Mini. The accuracy is not known yet.** The answers of the held-out tasks are not
> public, and the files of answers did not go to the leaderboard yet. See
> [The experiment](#the-experiment) for what the run shows without the answers: the trained
> model delegates to sub-agents, it does not write more answers than the base model, and it
> uses two to four times the output tokens.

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
  have the same setting, so the comparison is fair. The pilot was the first run of this
  setting on Tinker.
- [`configs/dabstep-inkling.yaml`](../configs/dabstep-inkling.yaml) runs the same experiment
  with the free tier of Inkling 2 Mini. See
  [The free tier of Inkling 2 Mini](#the-free-tier-of-inkling-2-mini).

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

## The free tier of Inkling 2 Mini

Tinker has a free tier for Inkling 2 Mini, a model of Thinking Machines with 26 billion
parameters. Two configurations run the experiment with it:
[`configs/dabstep-inkling-pilot.yaml`](../configs/dabstep-inkling-pilot.yaml) and
[`configs/dabstep-inkling.yaml`](../configs/dabstep-inkling.yaml). Use them in the commands
of [Run the experiment](#run-the-experiment), in place of `configs/dabstep-pilot.yaml` and
`configs/dabstep.yaml`. The split, the measurement and the scoring do not change.

The price list and the changelog of Tinker gave these conditions on 2026-12-25:

- The model ID is `thinkingmachines/Inkling-2-Mini:peft:65536:free`. Prompt tokens, sampled
  tokens and training tokens have a price of 0 USD.
- "Free training and sampling have a 64K context limit and are subject to rate limits.
  Requests may be throttled when those limits are reached." Tinker gives no numbers for the
  rate limits.
- "Prepaid accounts must have a positive balance to use the free tier."
- The storage of checkpoints is free up to 100 GB or 100 checkpoints for each organization.

Thus you still need a Tinker account with a positive balance, and its key.

The two configurations change these settings:

| Setting | Value | Reason |
| --- | --- | --- |
| `model.model` | The model ID of the free tier | |
| `agent.context_tokens` | 47,104, and 55,296 in the pilot | The context of 65,536 tokens, minus `max_tokens`, minus 2,048 tokens for the tool definitions. |
| `max_concurrency` | 8, and 2 in the pilot | The rate limit. With 8, a run samples approximately 28 million tokens in one hour. With 18, each request was 4 times slower than with 2, and the run was not faster than with 8. |
| `max_tokens` | 16,384, and 8,192 in the pilot | See [The pilot](#the-pilot). |
| `max_sample_tokens` | 1,200 million | A team episode of the experiment has approximately 1.5 million tokens, with `max_tokens: 16384`. The pilot gave 0.9 million, with 8,192. |
| `agent.episode_timeout_s` | 3,600 | The rate limit makes the calls slower. |

The training window of 49,152 tokens is in the context limit. The other settings are the
settings of `configs/dabstep.yaml`.

If the computer sleeps, the session of Tinker expires, and each model call after that fails.
Nothing is lost: give the command again. On macOS, `caffeinate -is docker run ...` keeps the
computer awake while it has power.

What we know from offline tests:

- The renderer of this model (`Inkling2`, from `tml-renderers`) writes the tool definitions,
  the tool calls, the tool results and the reasoning, and it reads them from sampled tokens.
  A scripted model that writes in this format runs an episode, a context summary and a full
  MASS round, also with the model ID of the free tier.
- The renderer keeps the reasoning of the earlier turns in the prompt, as the renderers of
  Qwen3.8 and Qwen4 do. In the scripted run, `send_reasoning` changes 54 training windows
  into 18 windows, with 35% of the training tokens and less than 1% more prompt tokens.
- tinker-cookbook has a learning rate for this model.

What we do not know:

- **The rate limit, and thus the time of the experiment.** The Tinker client waits and sends
  a request again when Tinker refuses it. Thus the rate limit makes a run slower, and it does
  not stop the run. But an episode that gets to its time limit is a wrong answer. The report
  has a Timeouts column with the number of these episodes for each model. If the two numbers
  are very different, the rate limit changed the comparison. Then make the time limit
  longer, and do the measurement of the two models again with a new `--name`.
- **The price of sampling from a trained checkpoint.** The price list gives the price for a
  model ID. A trained model is the path of a checkpoint. Look at the balance of your account
  after the pilot. If Tinker uses the prices of the model with a price (0.15 USD for one
  million prompt tokens, 0.50 USD for one million sampled tokens, 0.75 USD for one million
  training tokens), the limits of the pilot cost 15 USD and 3.75 USD at most, and the limits
  of the experiment cost 200 USD and 45 USD at most.
- **The accuracy of this model on the benchmark.** If the base model answers almost no task,
  or almost all tasks, the experiment cannot show a difference. The pilot measures the base
  model on the 10 tasks of the developer set.
- **The sampling settings.** Temperature 0.6, top-p 0.95 and top-k 20 are the settings of
  the paper, for a Qwen model. Thinking Machines gives no recommended values for this model.
  The two models have the same settings.
- **The thinking effort.** The renderer adds "Thinking effort level: 0.9" to each prompt.
  `renderer: {effort: 0.7}` in the `model` section changes it for the two models. The
  documentation of Tinker says that a higher value tends to give more reasoning.

## The pilot

The pilot ran on 2026-12-25 with
[`configs/dabstep-inkling-pilot.yaml`](../configs/dabstep-inkling-pilot.yaml): the free tier
of Inkling 2 Mini, 4 training tasks, and the 10 tasks of the developer set with one trial.
Each step ran on Tinker, in the container:

| Step | Result | Time |
| --- | --- | --- |
| `L0` alone on the 10 tasks | 10 episodes, 3.2 million sampling tokens | 13 minutes |
| Workflow search and teacher collection | 8 and 12 team episodes, 20.1 million sampling tokens. Each of the 4 tasks got a better workflow, and 2 or 3 teacher runs. | 1 hour 56 minutes |
| Training | 18 steps, 4.7 million training tokens. The validation loss is 0.164 before the training and 0.158 at the selected step 6. | 6 minutes |
| `L1` alone on the 10 tasks | 10 episodes, 2.8 million sampling tokens | 12 minutes |

| Model | Correct | Easy | Hard | Answered | Output tokens for each task |
| --- | ---: | ---: | ---: | ---: | ---: |
| `L0` | 5 of 10 | 1 of 3 | 4 of 7 | 10 of 10 | 10,973 |
| `L1` | 5 of 10 | 2 of 3 | 3 of 7 | 7 of 10 | 12,920 |

**These numbers do not show a difference between the models.** The pilot has 10 tasks and
one trial, and its training has 4 teacher runs. The interval of the accuracy difference is
-30 to +30 percentage points.

What the pilot shows:

- **Each step operates on Tinker.** No model call failed, and no episode got to its time
  limit, with 2 episodes at the same time.
- **The base model is in a range that the experiment can measure**: 5 of 10 tasks.
- **`send_reasoning` operates.** The 260 training turns are 27 windows, and the packing
  saves 85% of the training tokens. 176 turns are the exact prompts and sampled tokens of the
  records. 84 turns have a rewritten prompt. `mass` removes the workflow from the prompt of
  the orchestrator.
- **The usage report of Tinker has no cost for this model.** `AdminClient.get_billing_usage`
  gave no event for the model ID of the free tier, for the hours of the pilot. This is not
  a statement of Tinker. Look at the balance of your account.
- **The limit of the output tokens matters.** 3 of the 10 episodes of `L1` stopped without
  an answer, because one turn got to `max_tokens` (8,192). An episode stops when its
  orchestrator gets to this limit. `L0` had no such turn in 168 turns when it worked alone,
  and 6 in 1,174 turns in the teams. Thus `configs/dabstep-inkling.yaml` has
  `max_tokens: 16384` and `agent.context_tokens: 47104`. The paper uses 32,768 output tokens.
  The context of the free tier has no room for that.

The numbers for the experiment, from the pilot:

| Episode | Sampling tokens | Time |
| --- | ---: | ---: |
| A model alone, on a task of the developer set | 0.32 million | 2.6 minutes |
| A team in the workflow search | 0.89 million | 7.1 minutes |
| A team in the teacher collection | 1.05 million | 9.4 minutes |

95% of the sampling tokens are prompt tokens. With these numbers, the experiment needs
approximately 630 million sampling tokens: 200 search episodes, 240 teacher episodes and 600
measurement episodes. With `max_tokens: 16384`, the team episodes of the experiment are
larger: approximately 1.5 million tokens. Thus `configs/dabstep-inkling.yaml` has a
`max_sample_tokens` of 1,200 million. The free tier sampled approximately 28 million tokens in one hour with 8 episodes at
the same time, and more episodes at the same time did not make it faster. Thus the
experiment needs approximately 22 hours. The training of the pilot has 0.18 million tokens for each teacher run and each
epoch, and 0.2 million tokens for each validation run and each pass. Read the plan
(`--stop-after plan`) before the training, and set `sft.eval_every` and
`sft.max_train_tokens` then.

## The experiment

The experiment ran from 2026-12-25 to 2026-12-28 with
[`configs/dabstep-inkling.yaml`](../configs/dabstep-inkling.yaml), in the container.

**The accuracy is not known yet.** The answers of the held-out tasks are not public. This
section gives what the run shows without them. The accuracy comes from the scores that the
leaderboard gives for the six files of answers (see
[Score the held-out tasks](#score-the-held-out-tasks)).

| Step | Result |
| --- | --- |
| `L0` alone on the 100 held-out tasks, 3 trials | 300 episodes |
| Workflow search on the 40 training tasks, 4 proposals for each task | 200 team episodes, 268 million sampling tokens. 31 tasks got a workflow that is better than the initial workflow. |
| Teacher collection for these 31 tasks, 6 runs for each task | 186 team episodes, 326 million sampling tokens. 150 runs are eligible. The tournaments selected 88 runs for the training and 30 runs for the validation. |
| Training | 946 conversations with 9,199 turns in 1,022 windows. 682 steps, 106 million training tokens. |
| `L1` alone on the same tasks, with the same seeds | 300 episodes |

The validation loss is 0.1761 before the training, 0.1726 at step 150, and 0.1804, 0.1792,
0.1738 and 0.1745 at the steps 300, 450, 600 and 682. `L1` is the checkpoint of step 150.

### How the episodes ended

No model call failed in the 600 episodes of the measurement, and no episode got to its time
limit.

| Tasks | Model | Episodes | With an answer | Stopped at the output limit | Stopped at the turn limit | Stopped by the loop guard |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Easy (30) | `L0` | 90 | 87 | 3 | 0 | 0 |
| Easy (30) | `L1` | 90 | 83 | 7 | 0 | 0 |
| Hard, families of the training (30) | `L0` | 90 | 51 | 29 | 10 | 0 |
| Hard, families of the training (30) | `L1` | 90 | 29 | 51 | 6 | 4 |
| Hard, other families (40) | `L0` | 120 | 64 | 34 | 23 | 0 |
| Hard, other families (40) | `L1` | 120 | 68 | 51 | 4 | 1 |
| All (100) | `L0` | 300 | 202 | 66 | 33 | 0 |
| All (100) | `L1` | 300 | 180 | 109 | 10 | 5 |

An episode stops at the output limit when one turn of its orchestrator has 16,384 tokens. In
almost all of these turns, the reasoning of the model repeats the same sentences.

### How the models worked

| Tasks | Model | Episodes with a sub-agent | Sub-agent calls for each episode | Output tokens for each episode | Prompt tokens for each episode |
| --- | --- | ---: | ---: | ---: | ---: |
| Easy | `L0` | 0 of 90 | 0 | 4,060 | 95,643 |
| Easy | `L1` | 74 of 90 | 3.8 | 29,919 | 548,089 |
| Hard, families of the training | `L0` | 0 of 90 | 0 | 24,324 | 392,829 |
| Hard, families of the training | `L1` | 31 of 90 | 1.6 | 42,944 | 638,320 |
| Hard, other families | `L0` | 0 of 120 | 0 | 25,233 | 431,921 |
| Hard, other families | `L1` | 64 of 120 | 2.3 | 41,711 | 719,615 |
| All | `L0` | 0 of 300 | 0 | 18,609 | 319,310 |
| All | `L1` | 169 of 300 | 2.5 | 38,543 | 643,769 |

What these numbers show:

- **The trained model delegates.** With the bare task prompt, `L0` did not call a sub-agent
  in one episode. `L1` called sub-agents in 56% of the episodes. This is the change of
  behavior that the paper reports: the model does without a workflow what the workflows of
  its teachers told it to do.
- **The trained model did not write more answers**: 180 of 300 episodes, and 202 for `L0`.
  An episode without an answer is a wrong answer. Thus the accuracy of `L1` is 60.0% at most,
  and the accuracy of `L0` is 67.3% at most. For the hard tasks of the families of the
  training, `L1` wrote 29 answers and `L0` wrote 51.
- **More episodes of the trained model stopped at the output limit**: 109, and 66 for `L0`.
  91 of these 109 episodes have no sub-agent call.
- **The trained model uses 2.1 times the output tokens**, and 7.4 times for the easy tasks.
  Thus its score for each output token is higher than that of `L0` only if its accuracy is
  more than 2.1 times the accuracy of `L0`. With the limits above, that is possible only if
  the accuracy of `L0` is less than 29%.

These numbers are for one training run. The three trials show the variation of the sampling,
not the variation of the training.

### A later checkpoint

`L1` is the checkpoint with the lowest validation loss: step 150 of 682. It calls sub-agents
in 56% of its episodes. In the hard tasks, the episodes of `L1` with a sub-agent call have an
answer in 85% of the cases, and the episodes without one in 14%. This suggested that a
checkpoint that always delegates writes more answers. To test this, we measured the checkpoint
of the last step (step 682, validation loss 0.1745) on the same tasks with the same seeds.

| Tasks | Model | Episodes | With an answer | Stopped at the output limit | Episodes with a sub-agent | Output tokens for each episode |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Easy (30) | `L0` | 90 | 87 | 3 | 0 | 4,060 |
| Easy (30) | Step 150 | 90 | 83 | 7 | 74 | 29,919 |
| Easy (30) | Step 682 | 90 | 75 | 16 | 84 | 54,373 |
| Hard, families of the training (30) | `L0` | 90 | 51 | 29 | 0 | 24,324 |
| Hard, families of the training (30) | Step 150 | 90 | 29 | 51 | 31 | 42,944 |
| Hard, families of the training (30) | Step 682 | 90 | 40 | 42 | 73 | 75,355 |
| Hard, other families (40) | `L0` | 120 | 64 | 34 | 0 | 25,233 |
| Hard, other families (40) | Step 150 | 120 | 68 | 51 | 64 | 41,711 |
| Hard, other families (40) | Step 682 | 120 | 71 | 45 | 99 | 74,259 |
| All (100) | `L0` | 300 | 202 | 66 | 0 | 18,609 |
| All (100) | Step 150 | 300 | 180 | 109 | 169 | 38,543 |
| All (100) | Step 682 | 300 | 186 | 103 | 256 | 68,622 |

**The test does not confirm the idea.** The checkpoint of step 682 calls sub-agents in 85% of
its episodes, but it does not write more answers than `L0`:

- In the hard tasks, it wrote 111 answers in 210 episodes, and `L0` wrote 115. For the same
  task and the same trial, it wrote an answer where `L0` wrote none in 38 episodes, and it
  wrote none where `L0` wrote one in 42 episodes.
- In the easy tasks, it wrote 75 answers, and `L0` wrote 87.
- Its episodes with a sub-agent call have an answer in 64% of the hard tasks, not in 85%.
  The 85% of step 150 was an effect of the selection: that checkpoint delegated more in the
  tasks in which `L0` also wrote more answers.
- It uses 3.7 times the output tokens of `L0`.

Thus more training gives more delegation and a higher cost, and it gives no more answers. For
this model and this benchmark, the work with sub-agents does not complete more tasks than
the work of the model alone.

### Why the training did not help

These points come from the data of the run. They are not tested as causes.

- **The judge is the model, and it does not have the answers.** Of the 912 judgments of the
  round, 26% are ties, and most of these ties are judgments without a verdict. Each pair has
  two judgments with the two sequences of the workspaces. In 34% of the pairs, the two
  judgments are not the same. The workflow search accepted approximately 40% of the proposals
  in each of its four iterations.
- **The tournament had little to select.** The eligible runs of a task give the same answer
  in 82% of the cases, and the best run has the most frequent answer in 27 of 30 tasks.
- **The training data has turns that are not good examples.** 16 turns of sub-agents stopped
  at the output limit, and 13 turns repeat the same sentences. They are 2% of the supervised
  tokens. `mass` does not remove such turns.
- **The validation loss changed by 2%.** The model trains on its own runs.
- **The benchmark asks for one exact answer to a short question.** The paper measures on
  research tasks with partial scores.

### The run

- **Cost.** The usage report of Tinker (`AdminClient.get_billing_usage`) gives a rate of
  0 USD for each token of this model ID: the prompt tokens, the sampled tokens, the 111
  million training tokens of the pilot and of the experiment, and the sampling from the
  trained checkpoints. The experiment sampled 900 to 1,000 million tokens, and the
  measurement of the later checkpoint 370 million more.
- **Time.** The run needed approximately 43 hours of operation in 65 hours. The free tier
  samples 20 to 45 million tokens in one hour, and more episodes at the same time do not
  make it faster.
- **Stops.** The computer slept three times (two times with an empty battery, one time with
  a closed lid), and its network stopped three times, one time for six hours. Each time the
  session of Tinker expired or the requests waited, and the run continued from its saved
  episodes. Two corrections of the code came from this: the teacher collection stops at a
  failed model call, and an episode that gets to its time limit because a request waited is
  not a result. The teacher runs of two tasks that these problems changed were collected
  again.

## What is tested

- The scoring function is a port of the function of the leaderboard. It gives the same
  result as the original for 200,007 pairs of answers, which we made from six public files of
  answers. The test cases of the original are tests of this repository.
- `mass dabstep prepare` compares each downloaded file with a checksum.
- In the container, with the real data as a read-only volume and without a network, a
  scripted agent read the documentation with `read_file`, calculated two answers of the
  developer set with pandas, and wrote `answer.txt`. `mass benchmark` scored the two answers
  as correct and wrote a file of answers with 450 rows.
- The offline tests run a MASS round and the measurement with a scripted model. They run
  the MASS round in the format of each model that the configurations name.

## What is not tested

- The accuracy of the experiment is not known. The leaderboard did not score the files of
  answers yet.
- The experiment has one training run. We do not know the variation between training runs.
- `Qwen/Qwen4-35B-A3B` did not run. The pilot and the experiment used Inkling 2 Mini.
- We did not give a file of answers to the leaderboard.
- Tinker gives no numbers for the rate limit of the free tier of Inkling 2 Mini. The run
  sampled 20 to 45 million tokens in one hour.

## Differences from the paper

| Paper | Here |
| --- | --- |
| Trains on 9 private research tasks, and measures on public benchmarks of other tasks | Trains on tasks of the benchmark, and measures on other tasks of the same benchmark |
| Two rounds | One round |
| The `qwen-code` agent | The CAMEL agent of this repository |
| The benchmarks give partial scores | A task is correct or wrong |
