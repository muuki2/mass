"""The ``mass`` command.

    mass run CONFIG            Run the MASS cycles that are not complete.
    mass evaluate CONFIG       Compare the models of a run with the bare task prompt.
    mass status CONFIG         Show the state of a run.
    mass audit FOLDER...       Count the coordination behaviors of the episodes in folders.
    mass infoflow CONFIG       Calculate the workflow-information estimates of a cycle.

``run`` and ``evaluate`` call Tinker and cost money.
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
from .config import MassConfig, load_config
from .evaluate import evaluate_run
from .loop import STAGES, MassRun
from .models import SamplingBudgetExceeded
from .search import SearchResult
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
