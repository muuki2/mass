"""Algorithm 3, first part: generate candidate teachers and select the best.

For one training task and its retained workflow w*:

1. The executor runs the task M times, each with a different sampling seed.
2. The evaluator compares pairs of the workspaces in a tournament.
3. A Bradley-Terry model changes the pairwise judgments into one score for
   each workspace.
4. The trajectories of ranks 1 to K-1 go to the training set. The trajectory
   of rank K goes to the validation set.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import logging
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .evaluator import Comparison, PairwiseEvaluator
from .executor import Episode, MultiAgentExecutor
from .files import write_json
from .models import BackendFactory
from .parallel import parallel_map
from .prompts import TEACHER_DIRECTIVE
from .tasks import Task
from .tournament import bradley_terry, ranking, round_robin, sparse_design
from .workflow import Workflow
from .workspace import Workspace

__all__ = ["CollectConfig", "TeacherSet", "collect_teachers", "is_eligible"]

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class CollectConfig:
    """The settings of the teacher collection.

    Attributes:
        candidates: The number of independent runs for each task (M).
        selected: The number of selected runs for each task (K). Ranks 1 to
            K-1 are training data. Rank K is validation data.
        design: ``"full"`` compares each pair of runs: M(M-1)/2 comparisons.
            ``"sparse"`` compares each run with ``degree`` other runs.
        degree: The smallest number of opponents of each run in the sparse
            design.
        require_delegation: Use only runs in which one sub-agent or more
            returned a report.
        min_coverage: Use only runs with this deliverable coverage or more.
        seed: Run ``j`` samples with the seed ``seed + j``.
    """

    candidates: int = 18
    selected: int = 16
    design: str = "full"
    degree: int = 6
    require_delegation: bool = True
    min_coverage: float = 0.6
    seed: int = 1000

    def __post_init__(self) -> None:
        if self.candidates < 1:
            raise ValueError("candidates must be 1 or more")
        if not 1 <= self.selected <= self.candidates:
            raise ValueError("selected must be between 1 and candidates")
        if self.design not in ("full", "sparse"):
            raise ValueError(f"unknown design {self.design!r}")


@dataclass
class TeacherSet:
    """The candidate runs of one task and the result of their tournament.

    Attributes:
        task_id: The task.
        directory: The folder of the collection.
        episodes: All candidate runs, in the sequence of their seeds.
        eligible: The indices of the runs that the tournament compares.
        scores: The Bradley-Terry score of each eligible run, by index.
        order: The indices of the eligible runs, from the best to the worst.
        train: The indices of the runs for the training set.
        validation: The indices of the runs for the validation set.
        outcomes: ``[i, j, wins of i, wins of j, ties]`` for each compared pair.
        signature: The workflow, the model and the settings of the collection.
            A saved collection is used again only with the same signature.
    """

    task_id: str
    directory: Path
    episodes: list[Episode] = field(default_factory=list)
    eligible: list[int] = field(default_factory=list)
    scores: dict[int, float] = field(default_factory=dict)
    order: list[int] = field(default_factory=list)
    train: list[int] = field(default_factory=list)
    validation: list[int] = field(default_factory=list)
    outcomes: list[list[int]] = field(default_factory=list)
    signature: dict[str, Any] = field(default_factory=dict)

    @property
    def train_episodes(self) -> list[Episode]:
        """The selected runs for the training set."""
        return [self.episodes[i] for i in self.train]

    @property
    def validation_episodes(self) -> list[Episode]:
        """The selected runs for the validation set."""
        return [self.episodes[i] for i in self.validation]

    def to_dict(self) -> dict[str, Any]:
        """Return a dict that you can write as JSON."""
        return {
            "task_id": self.task_id,
            "signature": self.signature,
            "candidates": len(self.episodes),
            "statuses": [episode.status for episode in self.episodes],
            "eligible": self.eligible,
            "scores": {str(index): score for index, score in self.scores.items()},
            "order": self.order,
            "train": self.train,
            "validation": self.validation,
            "outcomes": self.outcomes,
        }

    def save(self) -> None:
        """Write ``tournament.json`` in the folder of the collection."""
        write_json(self.directory / "tournament.json", self.to_dict())

    @classmethod
    def load(cls, directory: str | Path) -> TeacherSet | None:
        """Read the collection of a folder. Return ``None`` if it is not complete."""
        folder = Path(directory)
        path = folder / "tournament.json"
        if not path.is_file():
            return None
        data: Mapping[str, Any] = json.loads(path.read_text(encoding="utf-8"))
        folders = [folder / f"run{index:02d}" for index in range(int(data["candidates"]))]
        if not all((run / "episode.json").is_file() for run in folders):
            return None
        episodes = [Episode.load(run) for run in folders]
        return cls(
            task_id=str(data["task_id"]),
            directory=folder,
            episodes=episodes,
            eligible=list(data["eligible"]),
            scores={int(index): float(score) for index, score in data["scores"].items()},
            order=list(data["order"]),
            train=list(data["train"]),
            validation=list(data["validation"]),
            outcomes=[list(row) for row in data["outcomes"]],
            signature=dict(data.get("signature") or {}),
        )


def is_eligible(episode: Episode, task: Task, config: CollectConfig) -> bool:
    """Return ``True`` if a run can be a teacher.

    A teacher ran to its end, wrote files, has the required deliverable
    coverage, and, with ``require_delegation``, has one sub-agent report or
    more.
    """
    if not episode.completed:
        return False
    if config.require_delegation and episode.worker_calls < 1:
        return False
    if not Workspace(episode.workspace).files():
        return False
    return task.coverage(episode.workspace) >= config.min_coverage


def collect_teachers(
    task: Task,
    workflow: Workflow,
    directory: str | Path,
    *,
    agent: BackendFactory,
    evaluator: PairwiseEvaluator,
    executor: MultiAgentExecutor,
    config: CollectConfig | None = None,
    max_workers: int = 1,
) -> TeacherSet:
    """Run a task M times with its workflow, rank the runs, and select the teachers.

    Args:
        task: The training task.
        workflow: The retained best workflow w* of the task.
        directory: The folder of the collection. A collection that this folder
            contains is not made again.
        agent: The model of the executor.
        evaluator: The evaluator of the tournament. In homogeneous MASS, its
            judge is the same model as ``agent``.
        executor: The multi-agent executor.
        config: The settings of the collection.
        max_workers: The largest number of episodes or comparisons at the same
            time.

    Returns:
        The runs, the Bradley-Terry scores, and the selection.

    Raises:
        RuntimeError: If a model call of a run failed. The function saves no
            collection then. The next call executes only the runs that failed.
    """
    config = config or CollectConfig()
    folder = Path(directory)
    signature = {
        "workflow": workflow.fingerprint,
        "model": agent.name,
        "task": hashlib.sha256(task.prompt.strip().encode("utf-8")).hexdigest()[:16],
        "judgments_per_pair": evaluator.judgments_per_pair,
        **dataclasses.asdict(config),
    }
    saved = TeacherSet.load(folder)
    # A saved collection is used again only if it was made with the same workflow, model
    # and settings, and if no run of it stopped at a failed model call.
    if (
        saved is not None
        and saved.signature == signature
        and all(episode.status not in ("error", "budget") for episode in saved.episodes)
    ):
        return saved
    folder.mkdir(parents=True, exist_ok=True)

    def run(index: int) -> Episode:
        return executor.run(
            task,
            agent,
            folder / f"run{index:02d}",
            workflow=workflow,
            directive=TEACHER_DIRECTIVE,
            seed=config.seed + index,
            episode_id=f"{task.task_id}-teacher-{index:02d}",
        )

    episodes = parallel_map(run, list(range(config.candidates)), max_workers)
    failed = [episode for episode in episodes if episode.status == "error"]
    if failed:
        # A failed model call is not a result of the workflow. The collection is not
        # saved, so the next start executes these runs again.
        raise RuntimeError(
            f"task {task.task_id}: {len(failed)} of {config.candidates} teacher runs failed "
            f"({failed[0].error}). Start the run again to continue the collection."
        )
    teachers = TeacherSet(
        task_id=task.task_id, directory=folder, episodes=episodes, signature=signature
    )
    teachers.eligible = [i for i, ep in enumerate(episodes) if is_eligible(ep, task, config)]
    count = len(teachers.eligible)
    logger.info(
        "task %s: %d of %d runs are eligible teachers", task.task_id, count, config.candidates
    )

    if count >= 2:
        pairs = (
            round_robin(count)
            if config.design == "full"
            else sparse_design(count, config.degree, config.seed)
        )

        def compare(pair: tuple[int, int]) -> Comparison:
            first, second = (episodes[teachers.eligible[k]] for k in pair)
            return evaluator.compare(task, first.workspace, second.workspace)

        comparisons = parallel_map(compare, pairs, max_workers)
        outcomes = [
            (a, b, c.wins + 0.5 * c.ties, c.losses + 0.5 * c.ties)
            for (a, b), c in zip(pairs, comparisons, strict=True)
        ]
        scores = bradley_terry(count, outcomes)
        teachers.scores = {teachers.eligible[k]: float(scores[k]) for k in range(count)}
        teachers.order = [teachers.eligible[k] for k in ranking(scores)]
        teachers.outcomes = [
            [teachers.eligible[a], teachers.eligible[b], c.wins, c.losses, c.ties]
            for (a, b), c in zip(pairs, comparisons, strict=True)
        ]
    else:
        teachers.scores = {index: 0.0 for index in teachers.eligible}
        teachers.order = list(teachers.eligible)

    selected = teachers.order[: config.selected]
    if len(selected) >= 2:
        teachers.train, teachers.validation = selected[:-1], selected[-1:]
    else:
        teachers.train, teachers.validation = selected, []
    teachers.save()
    return teachers
