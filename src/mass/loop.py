"""Algorithm 1: recursive self-improvement with MASS.

In each cycle g, the current model L^(g) has all three roles: it executes the
tasks, it evaluates the workspaces, and it optimizes the workflows.

1. Algorithm 2 finds a best workflow for each training task.
2. Algorithm 3 runs each task M times with its workflow, selects the best
   trajectories, and fine-tunes the model on them. The result is L^(g+1).

The next cycle starts again with L^(g+1) in all three roles.

A :class:`MassRun` writes each result to the run folder. If the run stops, the
next start continues from the files: it does not execute an episode again, it
does not judge a pair again, and it does not train a completed cycle again.
"""

from __future__ import annotations

import json
import logging
import threading
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from typing import Any

from camel_tinker import Conversation, load_conversations, save_conversations

from .collect import TeacherSet, collect_teachers
from .config import MassConfig
from .dataset import episode_conversations
from .evaluator import PairwiseEvaluator
from .executor import MultiAgentExecutor
from .files import write_json
from .models import BackendFactory, CamelModel, ModelSpec, SamplingBudget, TinkerModel
from .optimizer import WorkflowOptimizer
from .parallel import parallel_map
from .search import SearchResult, optimize_workflows
from .sft import SFTResult, train_sft
from .tasks import Task, load_tasks, split_tasks
from .workflow import Workflow

__all__ = ["MassRun", "ModelFactory"]

logger = logging.getLogger(__name__)

ModelFactory = Callable[[ModelSpec, SamplingBudget], BackendFactory]
"""A function that makes the model of a spec. Tests give one that uses no network."""

_SAMPLING_COUNTS = ("prompt_tokens", "completion_tokens", "requests")

STAGES = ("search", "collect", "plan")
"""The values of ``stop_after``: the cycle stops after this stage."""


class MassRun:
    """A MASS run: R cycles of workflow search and fine-tuning.

    Args:
        config: The settings of the run.
        service_client: The Tinker service client for sampling and training.
            With ``None``, the Tinker SDK makes one.
        model_factory: A function that makes the model of a spec. The default
            makes a :class:`mass.models.TinkerModel`, or a
            :class:`mass.models.CamelModel` for another platform.
    """

    def __init__(
        self,
        config: MassConfig,
        *,
        service_client: Any = None,
        model_factory: ModelFactory | None = None,
    ) -> None:
        self.config = config
        self.run_dir = Path(config.run_dir)
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self._service_client = service_client
        self._model_factory = model_factory or self._default_factory
        self._models: dict[str, BackendFactory] = {}
        self._models_changed = False
        self._warm_started: dict[int, set[str]] = {}
        self.tasks = load_tasks(config.tasks)
        self.train_tasks, self.test_tasks = split_tasks(self.tasks)
        if not self.train_tasks:
            raise ValueError("the tasks file has no task with split 'train'")
        self.state = self._load_state()
        self._saved_sampling = {
            name: int(self.state["sampling"].get(name) or 0) for name in _SAMPLING_COUNTS
        }
        self.budget = SamplingBudget(config.max_sample_tokens, **self._saved_sampling)
        self.executor = MultiAgentExecutor(config.agent)

    # State -----------------------------------------------------------------

    @property
    def state_path(self) -> Path:
        """The file of the run state."""
        return self.run_dir / "state.json"

    def _load_state(self) -> dict[str, Any]:
        if self.state_path.is_file():
            state: dict[str, Any] = json.loads(self.state_path.read_text(encoding="utf-8"))
            first = ModelSpec.from_dict(state["models"][0])
            if first.model != self.config.model.model:
                raise ValueError(
                    f"{self.run_dir} contains a run of {first.model}, but the configuration "
                    f"names {self.config.model.model}. Use a different run_dir."
                )
            return state
        return {"models": [self.config.model.to_dict()], "generations": [], "sampling": {}}

    def save_state(self) -> None:
        """Write the run state: the model of each cycle and the sampled tokens.

        A second process can use the same run folder, for example an
        evaluation during a run. Thus the function reads the file again before
        it writes. It adds only the tokens that this process sampled after its
        last save. It replaces the models only if this process trained one.
        """
        disk: dict[str, Any] = {}
        if self.state_path.is_file():
            disk = json.loads(self.state_path.read_text(encoding="utf-8"))
        if disk and not self._models_changed:
            self.state["models"] = disk["models"]
            self.state["generations"] = disk["generations"]
        counts = self.budget.snapshot()
        on_disk = disk.get("sampling") or {}
        sampling: dict[str, Any] = {"max_tokens": self.budget.max_tokens}
        for name in _SAMPLING_COUNTS:
            current = int(counts[name] or 0)
            sampling[name] = int(on_disk.get(name) or 0) + current - self._saved_sampling[name]
            self._saved_sampling[name] = current
        self.state["sampling"] = sampling
        self._models_changed = False
        write_json(self.state_path, self.state)

    @property
    def model_specs(self) -> list[ModelSpec]:
        """The model of each cycle: L^(0), then each trained model."""
        return [ModelSpec.from_dict(spec) for spec in self.state["models"]]

    @property
    def completed_generations(self) -> int:
        """The number of cycles that trained a model."""
        return len(self.state["models"]) - 1

    def generation_dir(self, generation: int) -> Path:
        """The folder of one cycle."""
        return self.run_dir / f"gen{generation}"

    # Models ----------------------------------------------------------------

    def _default_factory(self, spec: ModelSpec, budget: SamplingBudget) -> BackendFactory:
        if spec.platform != "tinker":
            return CamelModel(spec)
        return TinkerModel(spec, budget=budget, service_client=self._service_client)

    def model(self, spec: ModelSpec) -> BackendFactory:
        """Return the model of a spec. A spec that was used before gives the same object."""
        key = spec.key
        if key not in self._models:
            self._models[key] = self._model_factory(spec, self.budget)
        return self._models[key]

    def evaluator(self, generation: int, agent: BackendFactory) -> PairwiseEvaluator:
        """Return the self-evaluator of a cycle. Its judgments are kept in the cycle folder."""
        config = self.config
        judge = self.model(config.evaluator_model) if config.evaluator_model else agent
        return PairwiseEvaluator(
            [judge],
            seeds=config.evaluator.seeds,
            swap_positions=config.evaluator.swap_positions,
            digest_chars=config.evaluator.digest_chars,
            cache=self.generation_dir(generation) / "judgments.jsonl",
        )

    # Stages ----------------------------------------------------------------

    def search(self, generation: int) -> dict[str, SearchResult]:
        """Run Algorithm 2 for each training task with the model of the cycle."""
        config = self.config
        agent = self.model(self.model_specs[generation])
        optimizer_model = self.model(config.optimizer_model) if config.optimizer_model else agent
        initial: dict[str, Workflow] = {}
        if config.warm_start and generation > 0:
            previous = self.generation_dir(generation - 1) / "search"
            for task in self.train_tasks:
                earlier = SearchResult.load(previous / task.task_id, task.task_id)
                if earlier.iterations and earlier.improved:
                    initial[task.task_id] = earlier.best_workflow
        self._warm_started[generation] = set(initial)
        return optimize_workflows(
            self.train_tasks,
            self.generation_dir(generation) / "search",
            agent=agent,
            evaluator=self.evaluator(generation, agent),
            optimizer=WorkflowOptimizer(optimizer_model, limits=config.limits),
            executor=self.executor,
            config=config.search,
            initial=initial,
            max_workers=config.max_concurrency,
        )

    def collect(self, generation: int, searches: dict[str, SearchResult]) -> dict[str, TeacherSet]:
        """Collect and rank the teachers of each task that has a better workflow."""
        config = self.config
        agent = self.model(self.model_specs[generation])
        evaluator = self.evaluator(generation, agent)
        tasks: list[Task] = []
        for task in self.train_tasks:
            search = searches[task.task_id]
            # A warm start begins from a workflow that an earlier search optimized.
            optimized = search.improved or task.task_id in self._warm_started.get(generation, ())
            if config.require_improvement and not optimized:
                logger.info(
                    "task %s: no workflow replaced the initial workflow; no teachers",
                    task.task_id,
                )
                continue
            tasks.append(task)

        # The runs of one task go at the same time. If the limit has room for the runs of
        # more than one task, the tasks go at the same time too. The number of episodes
        # at the same time is not more than the limit.
        runs = min(config.collect.candidates, config.max_concurrency)
        tasks_at_a_time = max(1, config.max_concurrency // config.collect.candidates)
        save_lock = threading.Lock()

        def collect(task: Task) -> TeacherSet:
            teacher_set = collect_teachers(
                task,
                searches[task.task_id].best_workflow,
                self.generation_dir(generation) / "teachers" / task.task_id,
                agent=agent,
                evaluator=evaluator,
                executor=self.executor,
                config=config.collect,
                max_workers=runs,
            )
            with save_lock:
                self.save_state()
            return teacher_set

        collected = parallel_map(collect, tasks, tasks_at_a_time)
        return {
            task.task_id: teacher_set for task, teacher_set in zip(tasks, collected, strict=True)
        }

    def dataset(
        self, generation: int, teachers: dict[str, TeacherSet]
    ) -> tuple[list[Conversation], list[Conversation]]:
        """Make and save the training and validation conversations of a cycle."""
        train: list[Conversation] = []
        validation: list[Conversation] = []
        for teacher_set in teachers.values():
            for episode in teacher_set.train_episodes:
                train.extend(episode_conversations(episode))
            for episode in teacher_set.validation_episodes:
                validation.extend(episode_conversations(episode))
        folder = self.generation_dir(generation) / "sft"
        save_conversations(train, folder / "train.jsonl")
        save_conversations(validation, folder / "validation.jsonl")
        if not self.config.continue_adapter:
            # A new adapter on the base model learns from the teachers of all cycles.
            for earlier in range(generation):
                earlier_folder = self.generation_dir(earlier) / "sft"
                train.extend(load_conversations(earlier_folder / "train.jsonl"))
                validation.extend(load_conversations(earlier_folder / "validation.jsonl"))
        return train, validation

    def train(
        self,
        generation: int,
        train: list[Conversation],
        validation: list[Conversation],
        *,
        dry_run: bool = False,
    ) -> SFTResult:
        """Fine-tune the model of a cycle on its teachers."""
        config = self.config
        spec = self.model_specs[generation]
        agent: Any = self.model(spec)
        base_model = str(getattr(agent, "base_model", None) or spec.base_model or spec.model)
        # The complete settings of the renderer that sampled the teachers.
        renderer = getattr(agent, "renderer_config", None) or spec.renderer
        resume = None
        if config.continue_adapter and generation > 0:
            resume = spec.state_path or spec.model
        folder = self.generation_dir(generation) / "sft"
        folder.mkdir(parents=True, exist_ok=True)
        progress = folder / "checkpoints.jsonl"

        def on_checkpoint(entry: dict[str, Any]) -> None:
            with progress.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(entry) + "\n")

        result = train_sft(
            train,
            validation,
            config.sft_config(
                base_model,
                renderer=renderer,
                resume_from=resume,
                checkpoint_prefix=f"{config.name}-gen{generation + 1}",
            ),
            dry_run=dry_run,
            service_client=self._service_client,
            on_checkpoint=on_checkpoint,
        )
        name = "plan.json" if dry_run else "result.json"
        write_json(folder / name, result.to_dict())
        return result

    def generation(self, generation: int, *, stop_after: str | None = None) -> ModelSpec | None:
        """Run one cycle and return the trained model L^(g+1).

        Args:
            generation: The cycle g. The model L^(g) must exist.
            stop_after: Stop after this stage: ``"search"``, ``"collect"``, or
                ``"plan"``. ``"plan"`` makes the training plan and does not
                train. The function then returns ``None``.

        Raises:
            RuntimeError: If no task gave a teacher. Then there is no training
                data.
        """
        if stop_after is not None and stop_after not in STAGES:
            raise ValueError(f"stop_after must be one of {STAGES}")
        if generation > self.completed_generations:
            raise ValueError(f"cycle {generation} needs the model of cycle {generation - 1}")
        summary: dict[str, Any] = {"generation": generation}
        try:
            searches = self.search(generation)
            summary["search"] = {
                task_id: {
                    "best_index": search.best_index,
                    "best_path": search.best_path,
                    "improved": search.improved,
                }
                for task_id, search in searches.items()
            }
            self._write_summary(generation, summary)
            if stop_after == "search":
                return None

            teachers = self.collect(generation, searches)
            summary["teachers"] = {
                task_id: {
                    "eligible": len(teacher_set.eligible),
                    "train": len(teacher_set.train),
                    "validation": len(teacher_set.validation),
                }
                for task_id, teacher_set in teachers.items()
            }
            self._write_summary(generation, summary)
            if stop_after == "collect":
                return None

            train, validation = self.dataset(generation, teachers)
            if not train:
                raise RuntimeError(
                    f"cycle {generation} has no teacher data. The search found no better "
                    "workflow, or no run was an eligible teacher. Look at the search states "
                    "and the episode statuses in the run folder."
                )
            result = self.train(generation, train, validation, dry_run=stop_after == "plan")
            summary["sft"] = {
                "plan": result.plan.summary(),
                "selected_step": result.selected_step,
                "sampler_path": result.sampler_path,
                "tokens_used": result.tokens_used,
                "processed_supervised_tokens": result.processed_supervised_tokens,
            }
            self._write_summary(generation, summary)
            if result.dry_run or result.sampler_path is None:
                return None
        finally:
            self.save_state()

        spec = replace(
            self.model_specs[generation],
            model=result.sampler_path,
            base_model=result.base_model,
            renderer=result.renderer_config,
            state_path=result.state_path,
        )
        # A cycle that runs again replaces its model and removes the later models.
        self.state["models"] = [*self.state["models"][: generation + 1], spec.to_dict()]
        self.state["generations"] = [*self.state["generations"][:generation], summary]
        self._models_changed = True
        self.save_state()
        return spec

    def _write_summary(self, generation: int, summary: dict[str, Any]) -> None:
        folder = self.generation_dir(generation)
        folder.mkdir(parents=True, exist_ok=True)
        write_json(folder / "summary.json", summary)

    def run(self, *, stop_after: str | None = None) -> list[ModelSpec]:
        """Run the cycles that are not complete and return the model of each cycle.

        Args:
            stop_after: Stop the next cycle after this stage. See
                :meth:`generation`.

        Returns:
            L^(0) to L^(R), or fewer models if ``stop_after`` stopped the run.
        """
        for generation in range(self.completed_generations, self.config.generations):
            logger.info("MASS cycle %d of %d", generation + 1, self.config.generations)
            if self.generation(generation, stop_after=stop_after) is None:
                break
        return self.model_specs
