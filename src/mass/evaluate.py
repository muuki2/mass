"""External evaluation: compare model generations under the bare task prompt.

This is the reporting step of the paper (Section 4.1 and Appendix C). It is
not a part of the MASS loop, and its judgments never go back to the agents or
to the optimizer.

* Each model runs each task ``rollouts`` times with the bare task prompt. The
  prompt has no workflow and no directive. The agent has the same tools as in
  the loop, with the ``agent`` tool.
* Rollout ``i`` of one model is compared with rollout ``i`` of the other model.
* A panel of external judges compares the two workspaces. The win share is
  ``W / (W + L)`` over all judgments. Ties are not in the share.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .analysis.behavior import audit_episodes
from .evaluator import Comparison, PairwiseEvaluator, agreement, win_share
from .executor import Episode, MultiAgentExecutor
from .loop import MassRun
from .models import BackendFactory
from .parallel import parallel_map
from .prompts import GENERIC_DIRECTIVE
from .tasks import Task

__all__ = ["WinTable", "bare_rollouts", "evaluate_run", "head_to_head"]

logger = logging.getLogger(__name__)


def bare_rollouts(
    tasks: Sequence[Task],
    model: BackendFactory,
    directory: str | Path,
    *,
    executor: MultiAgentExecutor,
    rollouts: int,
    seed: int,
    max_workers: int = 1,
    directive: str | None = None,
) -> dict[str, list[Episode]]:
    """Run each task ``rollouts`` times with the bare task prompt.

    Args:
        tasks: The tasks.
        model: The model.
        directory: The folder of the rollouts. Episodes that it contains are
            not executed again.
        executor: The multi-agent executor.
        rollouts: The number of rollouts for each task.
        seed: Rollout ``i`` samples with the seed ``seed + i``. Use the same
            seed for the models that you compare.
        max_workers: The largest number of episodes at the same time.
        directive: Text to add to each task prompt. The generic-directive
            control uses :data:`mass.prompts.GENERIC_DIRECTIVE`.

    Returns:
        The episodes of each task, by task ID, in the sequence of the seeds.
    """
    root = Path(directory)
    jobs = [(task, index) for task in tasks for index in range(rollouts)]

    def run(job: tuple[Task, int]) -> Episode:
        task, index = job
        return executor.run(
            task,
            model,
            root / task.task_id / f"rollout{index:02d}",
            directive=directive,
            seed=seed + index,
            episode_id=f"{task.task_id}-{root.name}-{index:02d}",
        )

    episodes = parallel_map(run, jobs, max_workers)
    result: dict[str, list[Episode]] = {task.task_id: [] for task in tasks}
    for (task, _), episode in zip(jobs, episodes, strict=True):
        result[task.task_id].append(episode)
    return result


@dataclass
class WinTable:
    """The result of a comparison of two models on a set of tasks.

    Attributes:
        first: The name of the first model. A win is a judgment for this model.
        second: The name of the second model.
        rows: One row for each task: ``task_id``, ``split``, ``pairs``,
            ``wins``, ``losses``, ``ties`` and ``share``.
        comparisons: The comparisons of each task, by task ID.
    """

    first: str
    second: str
    rows: list[dict[str, Any]] = field(default_factory=list)
    comparisons: dict[str, list[Comparison]] = field(default_factory=dict)

    def pooled(self, split: str | None = None) -> dict[str, Any]:
        """Return the pooled counts and the win share, for one split or for all tasks."""
        rows = [row for row in self.rows if split is None or row["split"] == split]
        wins = sum(row["wins"] for row in rows)
        losses = sum(row["losses"] for row in rows)
        return {
            "tasks": len(rows),
            "pairs": sum(row["pairs"] for row in rows),
            "wins": wins,
            "losses": losses,
            "ties": sum(row["ties"] for row in rows),
            "share": wins / (wins + losses) if wins + losses else None,
        }

    def to_dict(self) -> dict[str, Any]:
        """Return a dict that you can write as JSON."""
        return {
            "first": self.first,
            "second": self.second,
            "rows": self.rows,
            "train": self.pooled("train"),
            "test": self.pooled("test"),
            "all": self.pooled(),
        }

    def to_markdown(self) -> str:
        """Return the table in Markdown, in the layout of Table 5 of the paper."""

        def share(value: float | None) -> str:
            return "-" if value is None else f"{100 * value:.1f}%"

        lines = [
            f"**{self.first} vs. {self.second}**",
            "",
            "| Task | Split | Pairs | Wins | Losses | Ties | Win share |",
            "| --- | --- | ---: | ---: | ---: | ---: | ---: |",
        ]
        for row in self.rows:
            lines.append(
                f"| {row['task_id']} | {row['split']} | {row['pairs']} | {row['wins']} | "
                f"{row['losses']} | {row['ties']} | {share(row['share'])} |"
            )
        for label, split in (("Train pooled", "train"), ("Test pooled", "test"), ("All", None)):
            pooled = self.pooled(split)
            if pooled["tasks"]:
                lines.append(
                    f"| {label} | | {pooled['pairs']} | {pooled['wins']} | {pooled['losses']} | "
                    f"{pooled['ties']} | {share(pooled['share'])} |"
                )
        return "\n".join(lines)


def head_to_head(
    tasks: Sequence[Task],
    first: Mapping[str, Sequence[Episode]],
    second: Mapping[str, Sequence[Episode]],
    panel: PairwiseEvaluator,
    *,
    first_name: str = "first",
    second_name: str = "second",
    max_workers: int = 1,
) -> WinTable:
    """Compare the rollouts of two models, pair by pair, with a panel of judges.

    Rollout ``i`` of ``first`` is compared with rollout ``i`` of ``second``.
    Each rollout is in the comparison, also if a limit stopped it.

    Args:
        tasks: The tasks.
        first: The rollouts of the first model, by task ID.
        second: The rollouts of the second model, by task ID.
        panel: The judges.
        first_name: The name of the first model in the table.
        second_name: The name of the second model in the table.
        max_workers: The largest number of comparisons at the same time.
    """
    jobs = [
        (task, a, b)
        for task in tasks
        for a, b in zip(first.get(task.task_id, ()), second.get(task.task_id, ()), strict=False)
    ]
    comparisons = parallel_map(
        lambda job: panel.compare(job[0], job[1].workspace, job[2].workspace), jobs, max_workers
    )
    table = WinTable(first_name, second_name)
    for task in tasks:
        own = [c for (t, _, _), c in zip(jobs, comparisons, strict=True) if t is task]
        wins, losses, ties, share = win_share(own)
        table.comparisons[task.task_id] = own
        table.rows.append(
            {
                "task_id": task.task_id,
                "split": task.split,
                "pairs": len(own),
                "wins": wins,
                "losses": losses,
                "ties": ties,
                "share": share if wins + losses else None,
            }
        )
    return table


def evaluate_run(
    run: MassRun,
    *,
    rollouts: int | None = None,
    evaluator_accuracy: bool = False,
    generic_directive: bool = False,
) -> dict[str, Any]:
    """Evaluate each model of a run against the base model, and write a report.

    The function makes bare-prompt rollouts of each model L^(g) on all tasks.
    Then the external panel compares L^(g) with L^(0), and with L^(g-1), for
    each trained model.

    Args:
        run: The MASS run.
        rollouts: The number of rollouts for each task. The default is the
            value of the configuration.
        evaluator_accuracy: Also measure how often the self-evaluator of each
            model agrees with the external panel on the same pairs.
        generic_directive: Run the control of Appendix C.4. Each model gets
            the same generic directive, which tells it to form a team. The
            control shows the coordination that a model has when the prompt
            asks for it. Its output is in the folder ``eval_directive``.

    Returns:
        The report. It is also in ``report.json`` and ``report.md``, in the
        folder ``eval`` of the run folder.
    """
    try:
        return _evaluate(run, rollouts, evaluator_accuracy, generic_directive)
    finally:
        # Also if the sampling limit stops the evaluation: keep the count of its tokens.
        run.save_state()


def _evaluate(
    run: MassRun, rollouts: int | None, evaluator_accuracy: bool, generic_directive: bool
) -> dict[str, Any]:
    config = run.config
    external = config.external
    folder = run.run_dir / ("eval_directive" if generic_directive else "eval")
    count = rollouts or external.rollouts
    specs = run.model_specs
    models = [run.model(spec) for spec in specs]
    names = [f"L{index}" for index in range(len(specs))]

    episodes = [
        bare_rollouts(
            run.tasks,
            model,
            folder / name,
            executor=run.executor,
            rollouts=count,
            seed=external.seed,
            max_workers=config.max_concurrency,
            directive=GENERIC_DIRECTIVE if generic_directive else None,
        )
        for name, model in zip(names, models, strict=True)
    ]
    run.save_state()

    judges: list[BackendFactory] = [run.model(spec) for spec in external.judges]
    note = ""
    if not judges:
        judges = [models[0]]
        note = (
            "No external judge is configured. The base model judged the pairs. This is not "
            "the external evaluation of the paper."
        )
        logger.warning(note)
    panel = PairwiseEvaluator(
        judges,
        seeds=external.seeds,
        swap_positions=external.swap_positions,
        digest_chars=external.digest_chars,
        cache=folder / "judgments.jsonl",
    )

    tables: list[WinTable] = []
    pairs = [(g, 0) for g in range(1, len(specs))]
    pairs += [(g, g - 1) for g in range(2, len(specs))]
    for g, other in pairs:
        tables.append(
            head_to_head(
                run.tasks,
                episodes[g],
                episodes[other],
                panel,
                first_name=names[g],
                second_name=names[other],
                max_workers=config.max_concurrency,
            )
        )

    report: dict[str, Any] = {
        "models": {name: spec.model for name, spec in zip(names, specs, strict=True)},
        "prompt": "generic directive" if generic_directive else "bare",
        "rollouts_per_task": count,
        "judgments_per_pair": panel.judgments_per_pair,
        "note": note,
        "comparisons": [table.to_dict() for table in tables],
        "behavior": {},
        "generated_tokens_per_episode": {},
    }
    for name, by_task in zip(names, episodes, strict=True):
        flat = [episode for group in by_task.values() for episode in group]
        report["behavior"][name] = audit_episodes(flat)
        report["generated_tokens_per_episode"][name] = (
            sum(episode.generated_tokens for episode in flat) / len(flat) if flat else 0.0
        )

    if evaluator_accuracy and tables:
        accuracy: dict[str, float] = {}
        reference_table = tables[0]  # L1 vs. L0: the same pairs for each self-evaluator.
        task_ids = [task.task_id for task in run.tasks]
        reference = [c for task_id in task_ids for c in reference_table.comparisons[task_id]]
        for name, model in zip(names, models, strict=True):
            own_panel = PairwiseEvaluator(
                [model],
                seeds=config.evaluator.seeds,
                swap_positions=config.evaluator.swap_positions,
                digest_chars=config.evaluator.digest_chars,
                cache=folder / f"self_judgments_{name}.jsonl",
            )
            own_table = head_to_head(
                run.tasks,
                episodes[1],
                episodes[0],
                own_panel,
                max_workers=config.max_concurrency,
            )
            own = [c for task_id in task_ids for c in own_table.comparisons[task_id]]
            accuracy[name] = agreement(own, reference)
        report["evaluator_accuracy"] = accuracy
    run.save_state()

    folder.mkdir(parents=True, exist_ok=True)
    (folder / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    (folder / "report.md").write_text(_markdown(report, tables), encoding="utf-8")
    return report


def _markdown(report: Mapping[str, Any], tables: Sequence[WinTable]) -> str:
    lines = ["# MASS evaluation", ""]
    if report["note"]:
        lines += [f"> {report['note']}", ""]
    lines += ["## Models", ""]
    lines += [f"- {name}: `{model}`" for name, model in report["models"].items()]
    lines += [
        "",
        f"Each model has {report['rollouts_per_task']} rollouts for each task, with the "
        f"{report['prompt']} prompt. Judgments for each pair: "
        f"{report['judgments_per_pair']}. The win share is W / (W + L).",
        "",
    ]
    for table in tables:
        lines += [table.to_markdown(), ""]
    lines += [
        "## Coordination",
        "",
        "| Model | Episodes | Delegation | Code handoff | Subagent revision | Main edit | "
        "Output tokens for each episode |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for name, counts in report["behavior"].items():
        tokens = report["generated_tokens_per_episode"][name]
        lines.append(
            f"| {name} | {counts['episodes']} | {counts['delegation']} | {counts['handoff']} | "
            f"{counts['revision']} | {counts['main_edit']} | {tokens:.0f} |"
        )
    if "evaluator_accuracy" in report:
        lines += ["", "## Evaluator accuracy", "", "| Evaluator | Agreement with the panel |"]
        lines += ["| --- | ---: |"]
        for name, value in report["evaluator_accuracy"].items():
            lines.append(f"| {name} | {value:.2f} |")
    return "\n".join(lines) + "\n"
