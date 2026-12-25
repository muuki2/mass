"""The ``mass`` command.

    mass run CONFIG            Run the MASS cycles that are not complete.
    mass evaluate CONFIG       Compare the models of a run with the bare task prompt.
    mass benchmark CONFIG      Score the models of a run on tasks with a short answer.
    mass dabstep prepare       Download the DABstep benchmark and make its tasks.
    mass status CONFIG         Show the state of a run.
    mass audit FOLDER...       Count the coordination behaviors of the episodes in folders.
    mass infoflow CONFIG       Calculate the workflow-information estimates of a cycle.

``run``, ``evaluate`` and ``benchmark`` call Tinker and cost money.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import signal
import sys
import threading
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any

from .analysis.behavior import audit_episodes
from .analysis.infoflow import embed_workflows, hashing_embedder, information_report
from .benchmark import ANSWER_FILE, SCORERS, load_references, load_task_scores, run_benchmark
from .benchmarks import dabstep
from .config import MassConfig, load_config
from .evaluate import evaluate_run
from .loop import STAGES, MassRun
from .models import SamplingBudgetExceeded
from .search import SearchResult
from .tasks import load_tasks
from .workspace import protect_process

__all__ = ["main"]

EXEC_WARNING = (
    "WARNING: agent.allow_exec is on. The agents run shell commands that the model writes, on "
    "this machine. Use a container or a virtual machine."
)

CONTAINER_ENV = "MASS_IN_CONTAINER"
"""The image of the Dockerfile sets this environment variable."""

CONTAINER_EXEC_NOTE = (
    "agent.allow_exec is on. The agents run shell commands that the model writes, in this "
    "container. The commands can use the network and each file that the container can write."
)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="mass", description=__doc__.split("\n\n")[0])
    parser.add_argument("-v", "--verbose", action="store_true", help="Show more log messages.")
    commands = parser.add_subparsers(dest="command", required=True)

    run = commands.add_parser("run", help="Run the MASS cycles that are not complete.")
    run.add_argument("config", type=Path, help="The YAML configuration of the run.")
    run.add_argument(
        "--stop-after",
        choices=STAGES,
        help="Stop the next cycle after this stage. 'plan' shows the training plan and "
        "does not train.",
    )
    run.add_argument(
        "--allow-exec",
        action="store_true",
        help="Let the agents run shell commands. This sets agent.allow_exec.",
    )

    evaluate = commands.add_parser(
        "evaluate", help="Compare the models of a run with the bare task prompt."
    )
    evaluate.add_argument("config", type=Path)
    evaluate.add_argument("--rollouts", type=int, help="The rollouts of each model on each task.")
    evaluate.add_argument(
        "--evaluator-accuracy",
        action="store_true",
        help="Also measure the agreement of each self-evaluator with the panel.",
    )
    evaluate.add_argument(
        "--generic-directive",
        action="store_true",
        help="Run the control in which each model gets the same generic team directive.",
    )
    evaluate.add_argument("--allow-exec", action="store_true")

    benchmark = commands.add_parser(
        "benchmark", help="Score the models of a run on tasks with a short answer."
    )
    benchmark.add_argument("config", type=Path)
    benchmark.add_argument(
        "--trials", type=int, default=3, help="The executions of each task for each model."
    )
    benchmark.add_argument(
        "--tasks",
        type=Path,
        help="A tasks file to run in the place of the test tasks of the configuration.",
    )
    benchmark.add_argument(
        "--name", default="benchmark", help="The name of the output folder in the run folder."
    )
    benchmark.add_argument(
        "--references",
        type=Path,
        action="append",
        default=[],
        help="A JSONL file with the correct answers (task_id, answer). You can give more "
        "than one file.",
    )
    benchmark.add_argument(
        "--scorer", choices=sorted(SCORERS), default="exact", help="The scoring function."
    )
    benchmark.add_argument(
        "--task-scores",
        action="append",
        default=[],
        metavar="NAME=FILE",
        help="The per-task scores that a leaderboard gave for one file of answers, for "
        "example L0-trial1=scores.jsonl. You can give more than one.",
    )
    benchmark.add_argument(
        "--all-task-ids",
        type=Path,
        help="A file with all task IDs of the benchmark, one in each line. Each file of "
        "answers then has a row for each of them.",
    )
    benchmark.add_argument(
        "--answer-file", default=ANSWER_FILE, help="The file of a workspace with the answer."
    )
    benchmark.add_argument("--allow-exec", action="store_true")

    dabstep_command = commands.add_parser("dabstep", help="Tools for the DABstep benchmark.")
    dabstep_commands = dabstep_command.add_subparsers(dest="dabstep_command", required=True)
    prepare = dabstep_commands.add_parser(
        "prepare", help="Download the DABstep benchmark and make its tasks."
    )
    prepare.add_argument(
        "--data", type=Path, default=Path("data/dabstep"), help="The folder for the files."
    )
    prepare.add_argument(
        "--context-dir",
        help="The path of the data folder as the agents see it. The default is the absolute "
        "path of DATA/context. For a run in the container, give the path in the container.",
    )
    prepare.add_argument("--train", type=int, default=40, help="The training tasks (hard).")
    prepare.add_argument("--easy", type=int, default=30, help="The held-out easy tasks.")
    prepare.add_argument(
        "--hard-seen",
        type=int,
        default=30,
        help="The held-out hard tasks of the families that have training tasks.",
    )
    prepare.add_argument(
        "--hard-unseen",
        type=int,
        default=40,
        help="The held-out hard tasks of the families that have no training task.",
    )
    prepare.add_argument("--seed", type=int, default=0, help="The seed of the split.")

    status = commands.add_parser("status", help="Show the state of a run.")
    status.add_argument("config", type=Path)

    audit = commands.add_parser(
        "audit", help="Count the coordination behaviors of the episodes in folders."
    )
    audit.add_argument("folders", type=Path, nargs="+")

    infoflow = commands.add_parser(
        "infoflow", help="Calculate the workflow-information estimates of a cycle."
    )
    infoflow.add_argument("config", type=Path)
    infoflow.add_argument("--generation", type=int, default=0, help="The cycle. The default is 0.")
    infoflow.add_argument(
        "--iterations",
        default="",
        help="Search iterations, for example '3,6,9'. The default is the last iteration.",
    )
    infoflow.add_argument("--repetitions", type=int, default=400)
    return parser


def _config(args: argparse.Namespace) -> MassConfig:
    config = load_config(args.config)
    if getattr(args, "allow_exec", False):
        config = replace(config, agent=replace(config.agent, allow_exec=True))
    if config.agent.allow_exec:
        in_container = os.environ.get(CONTAINER_ENV) == "1"
        print(CONTAINER_EXEC_NOTE if in_container else EXEC_WARNING, file=sys.stderr)
    return config


def _run(args: argparse.Namespace) -> int:
    config = _config(args)
    print(
        "MASS calls Tinker. Tinker charges for each token that it samples and trains. The run "
        f"limits: max_sample_tokens={config.max_sample_tokens}, "
        f"sft.max_train_tokens={config.sft['max_train_tokens']} for each cycle.",
        file=sys.stderr,
    )
    run = MassRun(config)
    try:
        models = run.run(stop_after=args.stop_after)
    except SamplingBudgetExceeded as exc:
        print(f"The run stopped at its sampling limit: {exc}", file=sys.stderr)
        print("Raise max_sample_tokens and start the run again to continue.", file=sys.stderr)
        return 2
    _print_status(run)
    if args.stop_after == "plan":
        plan = run.generation_dir(run.completed_generations) / "sft" / "plan.json"
        if plan.is_file():
            summary = json.loads(plan.read_text(encoding="utf-8"))["plan"]["summary"]
            print(f"Training plan: {summary}")
    print(f"Models: {len(models)} (L0 to L{len(models) - 1}).")
    return 0


def _print_status(run: MassRun) -> None:
    print(f"Run folder: {run.run_dir}")
    for index, spec in enumerate(run.model_specs):
        print(f"  L{index}: {spec.model}")
    print(f"  Sampling: {json.dumps(run.budget.snapshot())}")
    for generation in range(run.config.generations):
        path = run.generation_dir(generation) / "summary.json"
        if not path.is_file():
            continue
        summary: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
        search = summary.get("search") or {}
        improved = sum(1 for item in search.values() if item["improved"])
        print(f"  Cycle {generation}: {improved} of {len(search)} tasks have a better workflow.")
        for task_id, item in (summary.get("teachers") or {}).items():
            print(
                f"    {task_id}: {item['eligible']} eligible runs, {item['train']} for "
                f"training, {item['validation']} for validation"
            )
        if "sft" in summary:
            print(f"    SFT: {summary['sft']['plan']}")
            print(f"    Selected: step {summary['sft']['selected_step']}")


def _evaluate(args: argparse.Namespace) -> int:
    run = MassRun(_config(args))
    try:
        report = evaluate_run(
            run,
            rollouts=args.rollouts,
            evaluator_accuracy=args.evaluator_accuracy,
            generic_directive=args.generic_directive,
        )
    except SamplingBudgetExceeded as exc:
        print(f"The evaluation stopped at the sampling limit: {exc}", file=sys.stderr)
        return 2
    folder = "eval_directive" if report["prompt"] != "bare" else "eval"
    print((run.run_dir / folder / "report.md").read_text(encoding="utf-8"))
    return 0


def _audit(args: argparse.Namespace) -> int:
    for folder in args.folders:
        episodes = sorted(path.parent for path in folder.rglob("episode.json"))
        print(f"{folder}: {json.dumps(audit_episodes(episodes))}")
    return 0


def _infoflow(args: argparse.Namespace) -> int:
    config = load_config(args.config)
    run = MassRun(config)
    prompts = {task.task_id: task.prompt for task in run.train_tasks}
    searches = {
        task.task_id: SearchResult.load(
            run.generation_dir(args.generation) / "search" / task.task_id, task.task_id
        )
        for task in run.train_tasks
    }
    searches = {task_id: search for task_id, search in searches.items() if search.iterations}
    if not searches:
        print("This cycle has no search state.", file=sys.stderr)
        return 1
    last = max(len(search.iterations) for search in searches.values()) - 1
    iterations = [int(part) for part in args.iterations.split(",") if part.strip()] or [last]
    embed = hashing_embedder()
    for iteration in iterations:
        # The best workflow of each task at this iteration: the retained path of the search.
        workflows = {
            task_id: search.iterations[
                search.best_path[min(iteration, len(search.iterations) - 1)]
            ].workflow
            for task_id, search in searches.items()
        }
        embeddings = embed_workflows(workflows, prompts, embed)
        if embeddings.agents < 4:
            print(f"iteration {iteration}: fewer than 4 subagents with hops and contracts")
            continue
        report = information_report(embeddings, repetitions=args.repetitions)
        print(f"iteration {iteration} ({embeddings.agents} subagents):")
        print(json.dumps(report, indent=2))
    return 0


def _benchmark(args: argparse.Namespace) -> int:
    config = _config(args)
    print(
        "The benchmark calls Tinker for each model of the run. The run limit: "
        f"max_sample_tokens={config.max_sample_tokens}.",
        file=sys.stderr,
    )
    task_scores = {}
    for item in args.task_scores:
        name, separator, path = item.partition("=")
        if not separator or not name or not path:
            print(f"--task-scores needs NAME=FILE, not {item!r}", file=sys.stderr)
            return 1
        task_scores[name] = load_task_scores(path)
    all_task_ids = None
    if args.all_task_ids is not None:
        all_task_ids = args.all_task_ids.read_text(encoding="utf-8").split()
    run = MassRun(config)
    try:
        report = run_benchmark(
            run,
            tasks=load_tasks(args.tasks) if args.tasks is not None else None,
            trials=args.trials,
            name=args.name,
            answer_file=args.answer_file,
            scorer=args.scorer,
            references=load_references(args.references) if args.references else None,
            task_scores=task_scores or None,
            all_task_ids=all_task_ids,
        )
    except SamplingBudgetExceeded as exc:
        print(f"The benchmark stopped at the sampling limit: {exc}", file=sys.stderr)
        print("Raise max_sample_tokens and give the command again to continue.", file=sys.stderr)
        return 2
    folder = run.run_dir / args.name
    print((folder / "report.md").read_text(encoding="utf-8"))
    print(f"The report and the files of answers are in {folder}")
    return 0 if report else 1


def _dabstep(args: argparse.Namespace) -> int:
    split = dabstep.prepare(
        args.data,
        context_dir=args.context_dir,
        train=args.train,
        easy=args.easy,
        hard_seen=args.hard_seen,
        hard_unseen=args.hard_unseen,
        seed=args.seed,
    )
    held_out = {group: len(ids) for group, ids in split.held_out.items()}
    pools = [value["pool"] for value in split.family_pools.values()]
    print(f"The files of the benchmark are in {args.data}")
    print(
        f"Training tasks: {len(split.train)} hard tasks of {pools.count('train')} families. "
        f"Held-out tasks: {held_out}. {pools.count('held_out')} families of hard tasks have "
        "no training task."
    )
    print(
        f"The developer set has {len(split.dev)} tasks with public answers "
        f"({args.data / 'dev.yaml'}, {args.data / 'dev_references.jsonl'}). The answers of "
        "the other tasks are not public."
    )
    return 0


def _status(args: argparse.Namespace) -> int:
    _print_status(MassRun(load_config(args.config)))
    return 0


def _interrupt(signum: int, frame: Any) -> None:
    raise KeyboardInterrupt


def main(argv: Sequence[str] | None = None) -> int:
    """Run the ``mass`` command and return its exit code."""
    args = _parser().parse_args(argv)
    # On Linux, the commands of the agents cannot read the API key of this process.
    protect_process()
    logging.basicConfig(
        level=logging.INFO if args.verbose else logging.WARNING,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    logging.getLogger("mass").setLevel(logging.DEBUG if args.verbose else logging.INFO)
    for noisy in ("httpx", "camel", "root"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    handlers = {
        "run": _run,
        "evaluate": _evaluate,
        "benchmark": _benchmark,
        "dabstep": _dabstep,
        "status": _status,
        "audit": _audit,
        "infoflow": _infoflow,
    }
    # `docker stop` sends SIGTERM. The run then stops as it stops for Ctrl-C, and it
    # saves its state. The first process of a container ignores a signal without a handler.
    # Only the main thread can set a handler.
    main_thread = threading.current_thread() is threading.main_thread()
    previous = signal.signal(signal.SIGTERM, _interrupt) if main_thread else None
    try:
        return handlers[args.command](args)
    finally:
        if main_thread:
            signal.signal(signal.SIGTERM, previous)


if __name__ == "__main__":
    sys.exit(main())
