"""Score the models of a run on tasks that have a short answer.

This is the measurement of the paper for public benchmarks (Appendix C.5),
for a benchmark whose answers a function can check:

* Each model runs each task with the bare task prompt, with the same tools as
  in the loop. The prompt has no workflow of the search.
* Each task runs ``trials`` times. Trial ``i`` has the same sampling seed for
  each model.
* The answer of an episode is the text of a file in its workspace. An episode
  without this file has no answer, and no answer is a wrong answer. Thus an
  episode that a limit stopped stays in the result.
* An episode in which a model call failed is not a result of the model. It has
  no score, the report counts it, and the next call executes it again.
* The score of a trial is the fraction of correct answers. The report gives
  the mean and the sample standard deviation of the trial scores, the output
  tokens for each task, and the score for each output token as a ratio to the
  base model.

The correct answers never go to a model. They come from a file of references,
or from the per-task scores that the leaderboard of a benchmark gives for a
file of answers.
"""

from __future__ import annotations

import json
import logging
import random
import statistics
from collections.abc import Callable, Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

from .benchmarks.dabstep_scorer import question_scorer
from .evaluate import bare_rollouts
from .files import read_jsonl, write_json
from .loop import MassRun
from .tasks import Task

__all__ = [
    "ANSWER_FILE",
    "NOT_RUN",
    "NO_ANSWER",
    "SCORERS",
    "exact_scorer",
    "load_references",
    "load_task_scores",
    "read_answer",
    "run_benchmark",
]

logger = logging.getLogger(__name__)

ANSWER_FILE = "answer.txt"
"""The default name of the file that has the answer of an episode."""

NOT_RUN = "Not run"
"""The answer in a file of answers for a task that the run did not execute."""

NO_ANSWER = "No answer"
"""The answer in a file of answers for an episode that wrote no answer file.

An empty text is the correct answer of some tasks. Thus an episode without an
answer must not have an empty text in a file for a leaderboard."""

MAX_ANSWER_CHARS = 4000
"""The largest length of an answer. A longer text is cut."""

Scorer = Callable[[str, str], bool]
"""A function that gets the answer of an agent and a correct answer."""


def exact_scorer(answer: str, reference: str) -> bool:
    """Return ``True`` if the two texts are equal without case and without extra spaces."""
    return " ".join(answer.lower().split()) == " ".join(reference.lower().split())


SCORERS: dict[str, Scorer] = {"exact": exact_scorer, "dabstep": question_scorer}
"""The scoring functions, by name. ``"dabstep"`` is the function of the DABstep leaderboard."""


def read_answer(workspace: str | Path, answer_file: str = ANSWER_FILE) -> str:
    """Return the answer of an episode: the text of the answer file, or an empty text."""
    path = Path(workspace) / answer_file
    if path.is_symlink() or not path.is_file():
        return ""
    return path.read_text(encoding="utf-8", errors="replace").strip()[:MAX_ANSWER_CHARS]


def load_references(paths: Iterable[str | Path]) -> dict[str, list[str]]:
    """Read correct answers from JSONL files with ``task_id`` and ``answer``.

    A task can have more than one row. Then each of its answers is correct.
    """
    references: dict[str, list[str]] = {}
    for path in paths:
        if not Path(path).is_file():
            raise FileNotFoundError(f"the references file {path} does not exist")
        for row in read_jsonl(path):
            references.setdefault(str(row["task_id"]), []).append(str(row["answer"]))
    return references


def load_task_scores(path: str | Path) -> dict[str, bool]:
    """Read the per-task scores that a leaderboard gave for one file of answers.

    Each row has ``task_id`` and ``score``, as in the files of the folder
    ``data/task_scores`` of the DABstep dataset.
    """
    if not Path(path).is_file():
        raise FileNotFoundError(f"the file of task scores {path} does not exist")
    return {str(row["task_id"]): bool(row["score"]) for row in read_jsonl(path)}


def _stats(values: Sequence[float]) -> dict[str, Any]:
    return {
        "trials": list(values),
        "mean": statistics.fmean(values) if values else None,
        "std": statistics.stdev(values) if len(values) > 1 else None,
    }


def _paired_bootstrap(
    first: Mapping[str, float], second: Mapping[str, float], *, seed: int = 0, draws: int = 2000
) -> dict[str, Any] | None:
    """Return the difference of two mean scores, with a 95% interval over the tasks.

    Each value is the mean score of one task over the trials. The interval
    comes from draws of the tasks with replacement. It shows the uncertainty
    from the selection of the tasks, not from the trials.
    """
    task_ids = sorted(set(first) & set(second))
    if not task_ids:
        return None
    deltas = [first[task_id] - second[task_id] for task_id in task_ids]
    rng = random.Random(seed)
    means = sorted(statistics.fmean(rng.choices(deltas, k=len(deltas))) for _ in range(draws))
    return {
        "tasks": len(task_ids),
        "difference": statistics.fmean(deltas),
        "low": means[int(0.025 * draws)],
        "high": means[int(0.975 * draws) - 1],
    }


def run_benchmark(
    run: MassRun,
    *,
    tasks: Sequence[Task] | None = None,
    trials: int = 3,
    name: str = "benchmark",
    answer_file: str = ANSWER_FILE,
    scorer: str = "exact",
    references: Mapping[str, Sequence[str]] | None = None,
    task_scores: Mapping[str, Mapping[str, bool]] | None = None,
    all_task_ids: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Run each model of a run on the tasks, and score the answers.

    Episodes that the folder has are not executed again. Thus a second call
    after the training runs only the new model.

    Args:
        run: The MASS run. Its models are L0, and L1 and later after training.
        tasks: The tasks. The default is the test tasks of the run.
        trials: The number of executions of each task for each model.
        name: The name of the output folder in the run folder.
        answer_file: The file of a workspace that has the answer.
        scorer: The name of the scoring function for ``references``, a key of
            :data:`SCORERS`.
        references: The correct answers of the tasks, by task ID. A task
            without an entry has no local score.
        task_scores: The scores that a leaderboard gave. The key is the name of
            a file of answers without its suffix, for example ``"L0-trial1"``.
            The value has ``True`` or ``False`` for each task ID. These scores
            have priority over ``references``.
        all_task_ids: All task IDs of the benchmark. Each file of answers then
            also has a row with :data:`NOT_RUN` for each task that the run did
            not execute. The DABstep leaderboard needs a row for each task.

    Returns:
        The report. It is also in ``report.json`` and ``report.md`` in the
        output folder. The folder ``submissions`` has one file of answers for
        each model and each trial.
    """
    try:
        return _benchmark(
            run, tasks, trials, name, answer_file, scorer, references, task_scores, all_task_ids
        )
    finally:
        # Also if the sampling limit stops the run: keep the count of its tokens.
        run.save_state()


def _benchmark(
    run: MassRun,
    tasks: Sequence[Task] | None,
    trials: int,
    name: str,
    answer_file: str,
    scorer: str,
    references: Mapping[str, Sequence[str]] | None,
    task_scores: Mapping[str, Mapping[str, bool]] | None,
    all_task_ids: Sequence[str] | None,
) -> dict[str, Any]:
    if trials < 1:
        raise ValueError("trials must be 1 or more")
    if scorer not in SCORERS:
        raise ValueError(f"unknown scorer {scorer!r}; use one of {sorted(SCORERS)}")
    items = list(tasks) if tasks is not None else list(run.test_tasks)
    if not items:
        raise ValueError("there is no task to run: the tasks file has no task with split 'test'")
    compare = SCORERS[scorer]
    config = run.config
    folder = run.run_dir / name
    names = [f"L{index}" for index in range(len(run.model_specs))]

    rows: list[dict[str, Any]] = []
    for model_name, spec in zip(names, run.model_specs, strict=True):
        episodes = bare_rollouts(
            items,
            run.model(spec),
            folder / model_name,
            executor=run.executor,
            rollouts=trials,
            seed=config.external.seed,
            max_workers=config.max_concurrency,
        )
        run.save_state()
        for task in items:
            for trial, episode in enumerate(episodes[task.task_id], start=1):
                answer = read_answer(episode.workspace, answer_file)
                answer_path = episode.workspace / answer_file
                answered = answer_path.is_file() and not answer_path.is_symlink()
                submission = f"{model_name}-trial{trial}"
                official = (task_scores or {}).get(submission, {})
                correct: bool | None = None
                source = ""
                if episode.status == "error":
                    # The service failed, not the model. The next call runs the episode again.
                    source = "error"
                elif task.task_id in official:
                    correct, source = official[task.task_id], "leaderboard"
                elif references is not None and task.task_id in references:
                    # No answer file is a wrong answer. An empty file is an answer.
                    accepted = references[task.task_id]
                    correct = answered and any(compare(answer, ref) for ref in accepted)
                    source = scorer
                rows.append(
                    {
                        "model": model_name,
                        "trial": trial,
                        "task_id": task.task_id,
                        "group": task.domain or task.split,
                        "agent_answer": answer,
                        "answered": answered,
                        "status": episode.status,
                        "seed": episode.seed,
                        "generated_tokens": episode.generated_tokens,
                        "prompt_tokens": sum(
                            group.get("prompt_tokens", 0) for group in episode.usage.values()
                        ),
                        "worker_calls": episode.worker_calls,
                        "correct": correct,
                        "score_source": source,
                    }
                )

    folder.mkdir(parents=True, exist_ok=True)
    (folder / "answers.jsonl").write_text(
        "".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8"
    )
    _write_submissions(folder / "submissions", rows, names, trials, all_task_ids)

    report = _report(rows, names, trials, items)
    report["models"] = {n: s.model for n, s in zip(names, run.model_specs, strict=True)}
    report["scorer"] = scorer
    report["seed"] = config.external.seed
    write_json(folder / "report.json", report)
    (folder / "report.md").write_text(_markdown(report), encoding="utf-8")
    return report


def _write_submissions(
    folder: Path,
    rows: Sequence[Mapping[str, Any]],
    names: Sequence[str],
    trials: int,
    all_task_ids: Sequence[str] | None,
) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    for model_name in names:
        for trial in range(1, trials + 1):
            answers = {
                row["task_id"]: row["agent_answer"] if row["answered"] else NO_ANSWER
                for row in rows
                if row["model"] == model_name and row["trial"] == trial
            }
            for task_id in all_task_ids or ():
                answers.setdefault(task_id, NOT_RUN)
            lines = [
                json.dumps({"task_id": task_id, "agent_answer": answer})
                for task_id, answer in answers.items()
            ]
            path = folder / f"{model_name}-trial{trial}.jsonl"
            path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _summary(rows: Sequence[Mapping[str, Any]], trials: int) -> dict[str, Any]:
    """The scores and the tokens of one model for one group of tasks."""
    scored = [row for row in rows if row["correct"] is not None]
    accuracy = [
        statistics.fmean(float(row["correct"]) for row in scored if row["trial"] == trial)
        for trial in range(1, trials + 1)
        if any(row["trial"] == trial for row in scored)
    ]
    tokens = [
        statistics.fmean(row["generated_tokens"] for row in rows if row["trial"] == trial)
        for trial in range(1, trials + 1)
        if any(row["trial"] == trial for row in rows)
    ]
    by_task: dict[str, list[float]] = {}
    for row in scored:
        by_task.setdefault(row["task_id"], []).append(float(row["correct"]))
    return {
        "tasks": len({row["task_id"] for row in rows}),
        "scored_tasks": len(by_task),
        "episodes": len(rows),
        "answered": sum(1 for row in rows if row["answered"]),
        "completed": sum(1 for row in rows if row["status"] == "completed"),
        "errors": sum(1 for row in rows if row["status"] == "error"),
        "timeouts": sum(1 for row in rows if row["status"] == "timeout"),
        "accuracy": _stats(accuracy),
        "output_tokens_per_task": _stats(tokens),
        "prompt_tokens_per_task": statistics.fmean(row["prompt_tokens"] for row in rows),
        "task_accuracy": {task_id: statistics.fmean(v) for task_id, v in by_task.items()},
    }


def _report(
    rows: Sequence[Mapping[str, Any]], names: Sequence[str], trials: int, tasks: Sequence[Task]
) -> dict[str, Any]:
    groups = list(dict.fromkeys(row["group"] for row in rows))
    selections: dict[str, Callable[[Mapping[str, Any]], bool]] = {"all": lambda row: True}
    if len(groups) > 1:
        for group in groups:
            selections[group] = lambda row, group=group: row["group"] == group  # type: ignore[misc]

    results: dict[str, dict[str, Any]] = {}
    for label, selected in selections.items():
        results[label] = {}
        for model_name in names:
            own = [row for row in rows if row["model"] == model_name and selected(row)]
            results[label][model_name] = _summary(own, trials)
        base = results[label][names[0]]
        for model_name in names:
            summary = results[label][model_name]
            accuracy, tokens = (
                summary["accuracy"]["mean"],
                summary["output_tokens_per_task"]["mean"],
            )
            base_accuracy = base["accuracy"]["mean"]
            base_tokens = base["output_tokens_per_task"]["mean"]
            summary["score_per_1k_output_tokens"] = (
                1000 * accuracy / tokens if accuracy is not None and tokens else None
            )
            ratio = None
            if accuracy and tokens and base_accuracy and base_tokens:
                ratio = (accuracy / tokens) / (base_accuracy / base_tokens)
            summary["score_per_output_token_vs_base"] = ratio
            summary["accuracy_vs_base"] = (
                None
                if model_name == names[0]
                else _paired_bootstrap(summary["task_accuracy"], base["task_accuracy"])
            )
    for by_model in results.values():
        for summary in by_model.values():
            del summary["task_accuracy"]
    unscored = sorted(
        {row["task_id"] for row in rows if row["correct"] is None and row["status"] != "error"}
    )
    return {
        "failed_episodes": sum(1 for row in rows if row["status"] == "error"),
        "trials": trials,
        "tasks": len(tasks),
        "groups": {
            group: sum(1 for t in tasks if (t.domain or t.split) == group) for group in groups
        },
        "unscored_tasks": len(unscored),
        "score_sources": sorted(
            {row["score_source"] for row in rows if row["score_source"] not in ("", "error")}
        ),
        "results": results,
    }


def _markdown(report: Mapping[str, Any]) -> str:
    def number(value: float | None, pattern: str = "{:.1f}") -> str:
        return "-" if value is None else pattern.format(value)

    def spread(stats: Mapping[str, Any], scale: float, pattern: str) -> str:
        if stats["mean"] is None:
            return "-"
        text = pattern.format(scale * stats["mean"])
        return text if stats["std"] is None else f"{text} ± {pattern.format(scale * stats['std'])}"

    lines = [
        "# Benchmark report",
        "",
        f"{report['tasks']} tasks, {report['trials']} trials for each model, with the bare task "
        "prompt. Trial `i` has the same sampling seed for each model.",
        "",
    ]
    for name, model in report["models"].items():
        lines.append(f"- {name}: `{model}`")
    lines.append("")
    if report["failed_episodes"]:
        lines += [
            f"**The measurement is not complete: {report['failed_episodes']} episodes ended "
            "with an error of a model call.** They have no score, and they are not in the "
            "numbers below. Give the command again to execute them again.",
            "",
        ]
    if report["unscored_tasks"]:
        lines += [
            f"**{report['unscored_tasks']} tasks have no score.** Their correct answers are not "
            "in the references. The folder `submissions` has a file of answers for each model "
            "and each trial, for the leaderboard of the benchmark.",
            "",
        ]
    if report["score_sources"]:
        lines += [f"Scores from: {', '.join(report['score_sources'])}.", ""]
    for label, by_model in report["results"].items():
        tasks = next(iter(by_model.values()))
        lines += [
            f"## {label} ({tasks['tasks']} tasks, {tasks['scored_tasks']} with a score)",
            "",
            "| Model | Accuracy (%) | Output tokens per task | Score per output token, "
            "ratio to L0 | Accuracy difference to L0 (95% interval over tasks) | Answered | "
            "Timeouts |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
        for name, summary in by_model.items():
            delta = summary["accuracy_vs_base"]
            interval = (
                "-"
                if delta is None
                else f"{100 * delta['difference']:+.1f} "
                f"({100 * delta['low']:+.1f} to {100 * delta['high']:+.1f})"
            )
            lines.append(
                f"| {name} | {spread(summary['accuracy'], 100, '{:.1f}')} | "
                f"{spread(summary['output_tokens_per_task'], 1, '{:.0f}')} | "
                f"{number(summary['score_per_output_token_vs_base'], '{:.2f}')} | {interval} | "
                f"{summary['answered']}/{summary['episodes']} | {summary['timeouts']} |"
            )
        lines.append("")
    lines += [
        "Accuracy and output tokens are the mean and the sample standard deviation of the "
        "trial values. An episode without an answer file is a wrong answer. An episode that "
        "got to its time limit is in the Timeouts column. If Tinker makes the requests of one "
        "model slower than the requests of the other model, this column shows it.",
        "",
    ]
    return "\n".join(lines)
