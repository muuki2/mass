"""The configuration of a MASS run, and its YAML file."""

from __future__ import annotations

import os
from collections.abc import Mapping
from dataclasses import dataclass, field, fields, is_dataclass
from pathlib import Path
from typing import Any, TypeVar

import yaml

from .collect import CollectConfig
from .executor import AgentConfig
from .models import ModelSpec, resolve_renderer
from .search import SearchConfig
from .sft import SFTConfig
from .workflow import WorkflowLimits

__all__ = ["EvaluatorConfig", "ExternalConfig", "MassConfig", "load_config"]

T = TypeVar("T")


@dataclass(frozen=True)
class EvaluatorConfig:
    """The settings of the self-evaluator in the loop.

    Attributes:
        swap_positions: Judge each pair in the two orders. A judge that prefers
            a position then gives a tie.
        seeds: The sampling seeds. Each seed gives one comparison.
        digest_chars: The largest length of the text view of one workspace.
    """

    swap_positions: bool = True
    seeds: tuple[int, ...] = (0,)
    digest_chars: int = 24_000


@dataclass(frozen=True)
class ExternalConfig:
    """The external evaluation that reports the result. It is not a part of the loop.

    Attributes:
        judges: The external judge models. The paper uses two strong models
            that are not in the loop. With no judge, ``mass evaluate`` uses the
            base model as the judge and says so in its report.
        seeds: The seeds of each judge. The paper uses 42, 43 and 44.
        swap_positions: Judge each pair in the two orders.
        rollouts: The number of bare-prompt rollouts of each model on each
            task. The paper uses 10.
        seed: Rollout ``i`` samples with the seed ``seed + i`` for each model.
        digest_chars: The largest length of the text view of one workspace.
    """

    judges: tuple[ModelSpec, ...] = ()
    seeds: tuple[int, ...] = (42, 43, 44)
    swap_positions: bool = False
    rollouts: int = 10
    seed: int = 5000
    digest_chars: int = 24_000


@dataclass(frozen=True)
class MassConfig:
    """All settings of a MASS run.

    Attributes:
        run_dir: The folder of the run. All output is in this folder.
        tasks: The YAML or JSON file of the tasks.
        model: The base model L^(0).
        sft: The settings of the fine-tuning, as the fields of
            :class:`mass.sft.SFTConfig` without ``base_model``,
            ``resume_from`` and ``renderer``. The run sets these three: the
            fine-tuning uses the renderer of ``model``. ``max_train_tokens``
            is required: it is the hard limit of each cycle.
        generations: The number of MASS cycles R.
        max_sample_tokens: A hard limit on the tokens that the run samples from
            Tinker, for all cycles together. ``None`` sets no limit.
        max_concurrency: The largest number of episodes or judgments at the
            same time.
        agent: The settings of the coding agent.
        search: The settings of the workflow search (Algorithm 2).
        limits: The guardrails of the workflows.
        collect: The settings of the teacher collection (Algorithm 3).
        evaluator: The settings of the self-evaluator.
        external: The settings of the external evaluation.
        evaluator_model: A model for the evaluator role. The default is the
            current model (homogeneous MASS). Set it only for an ablation.
        optimizer_model: A model for the optimizer role. The default is the
            current model. Set it only for an ablation.
        require_improvement: Collect teachers only for tasks in which the
            search replaced the initial workflow. This is the rule of the paper.
        warm_start: Start the search of cycle g+1 from the best workflows of
            cycle g. The paper starts each cycle from the initial workflow.
        continue_adapter: Train the adapter of the last cycle further. If not,
            each cycle trains a new adapter on the base model with the teacher
            data of all cycles.
        name: A short name for the checkpoints.
    """

    run_dir: Path
    tasks: Path
    model: ModelSpec
    sft: Mapping[str, Any]
    generations: int = 2
    max_sample_tokens: int | None = None
    max_concurrency: int = 4
    agent: AgentConfig = field(default_factory=AgentConfig)
    search: SearchConfig = field(default_factory=SearchConfig)
    limits: WorkflowLimits = field(default_factory=WorkflowLimits)
    collect: CollectConfig = field(default_factory=CollectConfig)
    evaluator: EvaluatorConfig = field(default_factory=EvaluatorConfig)
    external: ExternalConfig = field(default_factory=ExternalConfig)
    evaluator_model: ModelSpec | None = None
    optimizer_model: ModelSpec | None = None
    require_improvement: bool = True
    warm_start: bool = False
    continue_adapter: bool = True
    name: str = "mass"

    def __post_init__(self) -> None:
        if self.generations < 1:
            raise ValueError("generations must be 1 or more")
        if self.max_concurrency < 1:
            raise ValueError("max_concurrency must be 1 or more")
        if "max_train_tokens" not in self.sft:
            raise ValueError("sft.max_train_tokens is required: it is the hard limit of a cycle")
        forbidden = {"base_model", "resume_from", "renderer"} & set(self.sft)
        if forbidden:
            raise ValueError(f"the run sets sft.{sorted(forbidden)[0]} itself; remove it")
        # Fail now for a wrong setting, not after the sampling.
        self.sft_config("validate")
        specs = (self.model, self.evaluator_model, self.optimizer_model, *self.external.judges)
        for spec in specs:
            if spec is None:
                continue
            if spec.platform != "tinker":
                if spec.send_reasoning:
                    raise ValueError(
                        f"send_reasoning is for a Tinker model, not for {spec.platform}:"
                        f"{spec.model}"
                    )
                continue
            # Tinker gives the base model of a checkpoint that does not name it.
            base_model = spec.base_model or (
                None if spec.model.startswith("tinker://") else spec.model
            )
            if base_model is not None:
                resolve_renderer(base_model, spec.renderer)

    def sft_config(
        self, base_model: str, *, renderer: Mapping[str, Any] | None = None, **overrides: Any
    ) -> SFTConfig:
        """Return the fine-tuning settings for one cycle.

        Args:
            base_model: The base model of the cycle.
            renderer: The settings of the renderer that sampled the teachers.
            **overrides: Settings that replace the settings of ``sft``.
        """
        settings = {**self.sft, **overrides}
        if renderer is not None:
            settings["renderer"] = renderer
        return SFTConfig(base_model=base_model, **settings)


def _build(cls: type[T], data: Any, where: str) -> T:
    """Make a dataclass from a mapping. An unknown key is an error."""
    if data is None:
        return cls()
    if not isinstance(data, Mapping):
        raise ValueError(f"{where} must be a mapping")
    known = {f.name for f in fields(cls)} if is_dataclass(cls) else set()
    unknown = sorted(set(data) - known)
    if unknown:
        raise ValueError(f"{where}: unknown settings: {', '.join(unknown)}")
    values = {
        key: tuple(value) if isinstance(value, list) else value for key, value in data.items()
    }
    return cls(**values)


def _model(data: Any, where: str) -> ModelSpec | None:
    if data is None:
        return None
    if isinstance(data, str | Mapping):
        return ModelSpec.from_dict(data)
    raise ValueError(f"{where} must be a model name or a mapping")


def load_config(path: str | os.PathLike[str]) -> MassConfig:
    """Read a run configuration from a YAML file.

    A relative ``run_dir`` or ``tasks`` path is relative to the current
    folder. If the tasks file is not there, the function also looks next to
    the configuration file.

    Raises:
        ValueError: If a setting is unknown or has a wrong value.
    """
    source = Path(path)
    data = yaml.safe_load(source.read_text(encoding="utf-8"))
    if not isinstance(data, Mapping):
        raise ValueError(f"{source}: expected a mapping")
    known = {f.name for f in fields(MassConfig)}
    unknown = sorted(set(data) - known)
    if unknown:
        raise ValueError(f"{source}: unknown settings: {', '.join(unknown)}")
    for required in ("run_dir", "tasks", "model", "sft"):
        if required not in data:
            raise ValueError(f"{source}: '{required}' is required")

    tasks = Path(str(data["tasks"]))
    if not tasks.is_absolute() and not tasks.is_file() and (source.parent / tasks).is_file():
        tasks = source.parent / tasks
    model = _model(data["model"], "model")
    assert model is not None
    external_data = dict(data.get("external") or {})
    judges = tuple(ModelSpec.from_dict(judge) for judge in external_data.pop("judges", None) or ())
    external = _build(ExternalConfig, external_data, "external")
    external = ExternalConfig(**{**external.__dict__, "judges": judges})

    optional = {
        key: data[key]
        for key in (
            "generations",
            "max_sample_tokens",
            "max_concurrency",
            "require_improvement",
            "warm_start",
            "continue_adapter",
            "name",
        )
        if key in data
    }
    return MassConfig(
        run_dir=Path(str(data["run_dir"])),
        tasks=tasks,
        model=model,
        sft=dict(data["sft"] or {}),
        agent=_build(AgentConfig, data.get("agent"), "agent"),
        search=_build(SearchConfig, data.get("search"), "search"),
        limits=_build(WorkflowLimits, data.get("limits"), "limits"),
        collect=_build(CollectConfig, data.get("collect"), "collect"),
        evaluator=_build(EvaluatorConfig, data.get("evaluator"), "evaluator"),
        external=external,
        evaluator_model=_model(data.get("evaluator_model"), "evaluator_model"),
        optimizer_model=_model(data.get("optimizer_model"), "optimizer_model"),
        **optional,
    )
