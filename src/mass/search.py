"""Algorithm 2: multi-agent workflow optimization.

For each training task, the search keeps a best workflow w* and its workspace
y*. In each iteration:

1. The optimizer proposes a workflow from the last workflow, the best
   workflow, and the feedback history.
2. The executor runs the task with the proposal.
3. The evaluator compares the new workspace with y*.
4. If the evaluator prefers the new workspace, the proposal becomes w*.

This is an evolution with one elite. Each proposal is executed, also if it
does not replace the best workflow.

The search writes its state to a folder after each step. If a run stops, the
next run continues from that state and does not pay for the same calls again.
"""

from __future__ import annotations

import hashlib
import json
import logging
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .evaluator import Comparison, PairwiseEvaluator
from .executor import Episode, MultiAgentExecutor
from .files import write_json
from .models import BackendFactory
from .optimizer import WorkflowOptimizer
from .parallel import parallel_map
from .prompts import TEACHER_DIRECTIVE
from .tasks import Task
from .workflow import Workflow, edit_size, seed_workflow
from .workspace import Workspace

__all__ = ["Iteration", "SearchConfig", "SearchResult", "optimize_workflow", "optimize_workflows"]

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class SearchConfig:
    """The settings of the workflow search.

    Attributes:
        iterations: The iteration budget I. The search executes the initial
            workflow and then ``iterations`` proposals.
        use_directive: Add the teacher execution directive to each execution.
            Then the orchestrator must call the sub-agents of the workflow.
        seed: The seed of the search. Iteration ``i`` samples with ``seed + i``.
    """

    iterations: int = 10
    use_directive: bool = True
    seed: int = 0


@dataclass
class Iteration:
    """One executed workflow of a search.

    Attributes:
        index: The iteration i. The initial workflow has the index 0.
        workflow: The executed workflow w^(i).
        status: The status of the episode.
        accepted: ``True`` if the workflow became the best workflow.
        comparison: The comparison of its workspace with the best workspace at
            that time. The initial workflow has none.
        edit_size: The fraction of tokens that this workflow rewrites in the
            workflow before it.
        fallback: ``True`` if the optimizer gave no valid proposal and the
            search executed the best workflow again.
        worker_calls: The number of workers that returned a report.
    """

    index: int
    workflow: Workflow
    status: str
    accepted: bool
    comparison: Comparison | None = None
    edit_size: float = 0.0
    fallback: bool = False
    worker_calls: int = 0

    def to_dict(self) -> dict[str, Any]:
        """Return a dict that you can write as JSON."""
        return {
            "index": self.index,
            "workflow": self.workflow.to_dict(),
            "status": self.status,
            "accepted": self.accepted,
            "comparison": self.comparison.to_dict() if self.comparison else None,
            "edit_size": self.edit_size,
            "fallback": self.fallback,
            "worker_calls": self.worker_calls,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> Iteration:
        """Make an iteration from the output of :meth:`to_dict`."""
        comparison = data.get("comparison")
        return cls(
            index=int(data["index"]),
            workflow=Workflow.from_dict(data["workflow"]),
            status=str(data["status"]),
            accepted=bool(data["accepted"]),
            comparison=Comparison.from_dict(comparison) if comparison else None,
            edit_size=float(data.get("edit_size", 0.0)),
            fallback=bool(data.get("fallback", False)),
            worker_calls=int(data.get("worker_calls", 0)),
        )


@dataclass
class SearchResult:
    """The state and the result of the search for one task.

    Attributes:
        task_id: The task.
        directory: The folder of the search.
        iterations: The executed workflows, with the initial workflow first.
        feedback: The feedback history D_t: one text for each proposal.
        signature: The model, the seed, the directive setting and the task
            prompt of the search. A folder continues only a search with the
            same signature.
    """

    task_id: str
    directory: Path
    iterations: list[Iteration] = field(default_factory=list)
    feedback: list[str] = field(default_factory=list)
    signature: dict[str, Any] = field(default_factory=dict)

    @property
    def best_index(self) -> int:
        """The iteration of the retained best workflow w*."""
        return max((it.index for it in self.iterations if it.accepted), default=0)

    @property
    def best_workflow(self) -> Workflow:
        """The retained best workflow w*."""
        return self.iterations[self.best_index].workflow

    @property
    def improved(self) -> bool:
        """``True`` if the best workflow is different from the initial workflow.

        If the optimizer gives no valid proposal, the search executes the best
        workflow again. Such a run can replace the best workspace, but it is
        not a better workflow.
        """
        return self.best_workflow.fingerprint != self.iterations[0].workflow.fingerprint

    @property
    def best_path(self) -> list[int]:
        """The index of the best workflow after each iteration (Figure 8 of the paper)."""
        path: list[int] = []
        best = 0
        for iteration in self.iterations:
            if iteration.accepted:
                best = iteration.index
            path.append(best)
        return path

    def episode_directory(self, index: int) -> Path:
        """The folder of the episode of iteration ``index``."""
        return self.directory / f"iter{index:02d}" / "episode"

    def save(self) -> None:
        """Write ``state.json`` in the folder of the search."""
        data = {
            "task_id": self.task_id,
            "signature": self.signature,
            "best_index": self.best_index,
            "best_path": self.best_path,
            "iterations": [it.to_dict() for it in self.iterations],
            "feedback": self.feedback,
        }
        write_json(self.directory / "state.json", data)

    @classmethod
    def load(cls, directory: str | Path, task_id: str) -> SearchResult:
        """Read the state of a folder. A folder without a state gives a new search."""
        folder = Path(directory)
        path = folder / "state.json"
        if not path.is_file():
            return cls(task_id=task_id, directory=folder)
        data = json.loads(path.read_text(encoding="utf-8"))
        return cls(
            task_id=task_id,
            directory=folder,
            iterations=[Iteration.from_dict(it) for it in data["iterations"]],
            feedback=list(data.get("feedback") or []),
            signature=dict(data.get("signature") or {}),
        )


def _feedback_text(iteration: Iteration, comparison: Comparison | None, episode: Episode) -> str:
    kept = "became the new best workflow" if iteration.accepted else "did not replace the best"
    hops = iteration.workflow.hop_text() or "(no hops)"
    header = (
        f"Iteration {iteration.index}: the proposal {kept}. Hops: {hops}. Execution status: "
        f"{episode.status}; sub-agent reports: {episode.worker_calls}."
    )
    if comparison is None:
        return header + "\nThe execution wrote no files, so the evaluator made no comparison."
    return header + "\n" + comparison.feedback()


def optimize_workflow(
    task: Task,
    directory: str | Path,
    *,
    agent: BackendFactory,
    evaluator: PairwiseEvaluator,
    optimizer: WorkflowOptimizer,
    executor: MultiAgentExecutor,
    config: SearchConfig | None = None,
    initial: Workflow | None = None,
) -> SearchResult:
    """Run Algorithm 2 for one task and return the retained best workflow.

    Args:
        task: The training task.
        directory: The folder of the search. The function continues a search
            that this folder contains.
        agent: The model of the executor (L_agent).
        evaluator: The evaluator (L_eval). In homogeneous MASS, its judge is
            the same model as ``agent``.
        optimizer: The optimizer (L_opt).
        executor: The multi-agent executor.
        config: The settings of the search.
        initial: The initial workflow w^(0). The default is
            :func:`mass.workflow.seed_workflow`.

    Returns:
        The search state. ``result.best_workflow`` is w*.
    """
    config = config or SearchConfig()
    directive = TEACHER_DIRECTIVE if config.use_directive else None
    result = SearchResult.load(directory, task.task_id)
    signature = {
        "model": agent.name,
        "seed": config.seed,
        "use_directive": config.use_directive,
        "task": hashlib.sha256(task.prompt.strip().encode("utf-8")).hexdigest()[:16],
    }
    if result.iterations and result.signature and result.signature != signature:
        changed = sorted(k for k in signature if result.signature.get(k) != signature[k])
        raise ValueError(
            f"{result.directory} contains a search with a different {', '.join(changed)}. "
            "Use a different run_dir, or remove the folder to start the search again."
        )
    result.signature = signature

    def execute(index: int, workflow: Workflow) -> Episode:
        episode = executor.run(
            task,
            agent,
            result.episode_directory(index),
            workflow=workflow,
            directive=directive,
            seed=config.seed + index,
            episode_id=f"{task.task_id}-search-{index:02d}",
        )
        if episode.status == "error":
            # A failed model call is not a result of the workflow. The search does not
            # record it, so the next start executes this iteration again.
            raise RuntimeError(
                f"task {task.task_id}, search iteration {index}: the execution failed "
                f"({episode.error}). Start the run again to continue from this iteration."
            )
        return episode

    if not result.iterations:
        workflow = initial or seed_workflow()
        episode = execute(0, workflow)
        result.iterations.append(
            Iteration(0, workflow, episode.status, True, worker_calls=episode.worker_calls)
        )
        result.save()

    for index in range(len(result.iterations), config.iterations + 1):
        best = result.iterations[result.best_index]
        previous = result.iterations[-1]
        # The proposal is saved before its execution. A run that stops in the
        # execution then executes the same proposal again.
        proposal_path = result.directory / f"iter{index:02d}" / "workflow.json"
        if proposal_path.is_file():
            saved = json.loads(proposal_path.read_text(encoding="utf-8"))
            workflow, fallback = Workflow.from_dict(saved["workflow"]), bool(saved["fallback"])
        else:
            proposal = optimizer.propose(
                task,
                previous=previous.workflow,
                best=best.workflow,
                feedback=result.feedback,
                seed=config.seed + index,
                executed=[it.workflow.fingerprint for it in result.iterations],
            )
            workflow, fallback = proposal.workflow, proposal.fallback
            write_json(proposal_path, {"workflow": workflow.to_dict(), "fallback": fallback})

        episode = execute(index, workflow)
        comparison: Comparison | None = None
        if Workspace(episode.workspace).files():
            comparison = evaluator.compare(
                task, episode.workspace, result.episode_directory(best.index) / "workspace"
            )
        iteration = Iteration(
            index=index,
            workflow=workflow,
            status=episode.status,
            accepted=comparison is not None and comparison.preferred == "first",
            comparison=comparison,
            edit_size=edit_size(previous.workflow, workflow),
            fallback=fallback,
            worker_calls=episode.worker_calls,
        )
        result.iterations.append(iteration)
        result.feedback.append(_feedback_text(iteration, comparison, episode))
        result.save()
        logger.info(
            "task %s iteration %d: %s (best is now %d)",
            task.task_id,
            index,
            "accepted" if iteration.accepted else "not accepted",
            result.best_index,
        )
    return result


def optimize_workflows(
    tasks: Sequence[Task],
    directory: str | Path,
    *,
    agent: BackendFactory,
    evaluator: PairwiseEvaluator,
    optimizer: WorkflowOptimizer,
    executor: MultiAgentExecutor,
    config: SearchConfig | None = None,
    initial: Mapping[str, Workflow] | None = None,
    max_workers: int = 1,
) -> dict[str, SearchResult]:
    """Run Algorithm 2 for each task. The tasks run at the same time.

    Args:
        tasks: The training tasks.
        directory: The folder of the searches. Each task gets one subfolder.
        agent: The model of the executor.
        evaluator: The evaluator.
        optimizer: The optimizer.
        executor: The multi-agent executor.
        config: The settings of the search.
        initial: An initial workflow for some tasks, by task ID.
        max_workers: The largest number of tasks at the same time.

    Returns:
        The search result of each task, by task ID.
    """
    root = Path(directory)
    initial = initial or {}

    def run(task: Task) -> SearchResult:
        return optimize_workflow(
            task,
            root / task.task_id,
            agent=agent,
            evaluator=evaluator,
            optimizer=optimizer,
            executor=executor,
            config=config,
            initial=initial.get(task.task_id),
        )

    results = parallel_map(run, list(tasks), max_workers)
    return {task.task_id: result for task, result in zip(tasks, results, strict=True)}
