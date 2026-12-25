"""Algorithm 3, second part: internalize the workflows by supervised fine-tuning on Tinker.

:func:`train_sft` trains a LoRA adapter on the windows of the selected teacher
trajectories. It follows the recipe of the paper (Appendix B.2):

* **Loss.** The mean cross-entropy over the supervised tokens of a window.
  Only assistant tokens are supervised.
* **Sampler.** Each draw selects a task uniformly, then the orchestrator group
  with probability 1/3 or the worker group with probability 2/3, then one
  window of that group uniformly. The draws are with replacement.
* **Schedule.** A linear warmup, then a cosine decrease to 10% of the highest
  learning rate.
* **Checkpoint selection.** The run measures the validation loss before
  training, at each evaluation step and at the end. It saves a checkpoint at
  each evaluation step. The result is the checkpoint with the lowest
  validation loss.

The function knows the cost before it calls Tinker. It draws the full sampling
schedule from the seed first. Thus the plan has the exact number of training
tokens, and ``max_train_tokens`` is a hard limit.
"""

from __future__ import annotations

import logging
import math
import random
from collections import deque
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import tinker
from camel_tinker import Conversation, TokenBudgetExceeded
from camel_tinker.rendering import Renderer, RendererConfig, describe_renderer, renderer_config
from tinker_cookbook import hyperparam_utils
from tinker_cookbook.supervised.common import compute_mean_nll

from .dataset import GROUP_ORCHESTRATOR, RenderStats, Window, render_windows
from .models import resolve_renderer

__all__ = [
    "SFTConfig",
    "SFTPlan",
    "SFTResult",
    "default_learning_rate",
    "draw_schedule",
    "learning_rate_at",
    "train_sft",
]

logger = logging.getLogger(__name__)

MIN_CHECKPOINT_TTL_SECONDS = 3600
"""The shortest checkpoint lifetime that Tinker accepts."""

FALLBACK_LEARNING_RATE = 1e-4
"""The learning rate for a base model that tinker-cookbook has no value for."""


def default_learning_rate(base_model: str) -> float:
    """Return the LoRA learning rate that tinker-cookbook gives for ``base_model``.

    tinker-cookbook calls this value a start point for a sweep. If it has no
    value for the model, the function returns :data:`FALLBACK_LEARNING_RATE`.
    """
    try:
        return float(hyperparam_utils.get_lr(base_model))
    except Exception:
        logger.warning(
            "tinker-cookbook has no learning rate for %s; using %g",
            base_model,
            FALLBACK_LEARNING_RATE,
        )
        return FALLBACK_LEARNING_RATE


@dataclass(frozen=True)
class SFTConfig:
    """The settings of :func:`train_sft`. The defaults follow the paper where Tinker permits.

    Attributes:
        base_model: The Tinker base model. It must be the base model that
            sampled the conversations.
        max_train_tokens: A hard limit on the tokens that the run sends to the
            Tinker training API: all training steps and all validation passes.
        lora_rank: The LoRA rank of a new adapter. The paper uses 64.
        learning_rate: The highest learning rate. With ``None``, the run uses
            the value of tinker-cookbook for the base model. The paper uses
            3e-5 for its own LoRA setup, which has a scaling factor that Tinker
            does not let you set.
        warmup_steps: The number of steps of the linear warmup.
        final_lr_ratio: The learning rate at the last step, as a fraction of
            the highest learning rate.
        epochs: The nominal number of epochs. It gives the number of draws:
            ``epochs`` times the number of training windows.
        steps: The number of optimizer steps. If you give it, ``epochs`` has no
            effect.
        windows_per_step: The number of windows in each optimizer step.
        orchestrator_fraction: The probability that a draw selects an
            orchestrator window.
        eval_every: The number of steps between two validation passes. A
            checkpoint follows each pass.
        eval_batch_windows: The number of windows in one validation request.
        max_window_tokens: The largest length of a window (L_max).
        context_tokens: The largest length of masked earlier text in a window.
        pack: Join examples that continue one another. See :mod:`mass.dataset`.
        renderer: The renderer. It must be the renderer of inference. The
            default is the default renderer of the base model. To use other
            settings, give a mapping of renderer settings or a renderer, as
            :func:`mass.models.resolve_renderer` takes them.
        beta1: The first Adam coefficient.
        beta2: The second Adam coefficient.
        eps: The Adam epsilon.
        weight_decay: The decoupled weight decay.
        grad_clip_norm: The largest gradient norm. 0 sets no limit.
        seed: The seed of the sampler and of the LoRA initialization.
        checkpoint_prefix: The start of the checkpoint names.
        checkpoint_ttl_seconds: The lifetime of the checkpoints in seconds.
            With ``None``, they do not expire.
        resume_from: A ``tinker://`` checkpoint to continue from. The run then
            trains the adapter of that checkpoint further.
        save_state: Also save the training state at each checkpoint. The next
            MASS cycle continues from the state of the selected checkpoint.
        pipeline_depth: The number of optimizer steps that the run sends to
            Tinker before it waits for the result of the oldest step. Tinker
            executes the requests in their sequence. A depth above 0 removes
            the wait between two steps.
    """

    base_model: str
    max_train_tokens: int
    lora_rank: int = 64
    learning_rate: float | None = None
    warmup_steps: int = 5
    final_lr_ratio: float = 0.1
    epochs: float = 2.0
    steps: int | None = None
    windows_per_step: int = 3
    orchestrator_fraction: float = 1.0 / 3.0
    eval_every: int = 150
    eval_batch_windows: int = 8
    max_window_tokens: int = 49_152
    context_tokens: int = 8_192
    pack: bool = True
    renderer: Renderer | Mapping[str, Any] | None = None
    beta1: float = 0.9
    beta2: float = 0.95
    eps: float = 1e-8
    weight_decay: float = 0.0
    grad_clip_norm: float = 0.0
    seed: int = 0
    checkpoint_prefix: str = "mass"
    checkpoint_ttl_seconds: int | None = None
    resume_from: str | None = None
    save_state: bool = True
    pipeline_depth: int = 1

    def __post_init__(self) -> None:
        positive = {
            "max_train_tokens": self.max_train_tokens,
            "lora_rank": self.lora_rank,
            "windows_per_step": self.windows_per_step,
            "eval_every": self.eval_every,
            "eval_batch_windows": self.eval_batch_windows,
        }
        for name, value in positive.items():
            if value <= 0:
                raise ValueError(f"{name} must be positive, got {value}")
        if self.learning_rate is not None and not self.learning_rate > 0:
            raise ValueError(f"learning_rate must be positive, got {self.learning_rate}")
        if self.steps is not None and self.steps <= 0:
            raise ValueError(f"steps must be positive, got {self.steps}")
        if not self.epochs > 0:
            raise ValueError(f"epochs must be positive, got {self.epochs}")
        if self.warmup_steps < 0 or self.pipeline_depth < 0:
            raise ValueError("warmup_steps and pipeline_depth must be 0 or more")
        if not 0 < self.final_lr_ratio <= 1:
            raise ValueError(f"final_lr_ratio must be in (0, 1], got {self.final_lr_ratio}")
        if not 0 <= self.orchestrator_fraction <= 1:
            raise ValueError("orchestrator_fraction must be in [0, 1]")
        ttl = self.checkpoint_ttl_seconds
        if ttl is not None and ttl < MIN_CHECKPOINT_TTL_SECONDS:
            raise ValueError(
                f"checkpoint_ttl_seconds must be at least {MIN_CHECKPOINT_TTL_SECONDS}, got {ttl}"
            )
        if self.resume_from is not None and not self.resume_from.startswith("tinker://"):
            raise ValueError(f"resume_from must be a tinker:// path, got {self.resume_from!r}")


def learning_rate_at(
    step: int, total_steps: int, peak: float, warmup_steps: int, final_ratio: float
) -> float:
    """Return the learning rate of one step.

    The rate increases linearly in the warmup steps. Then it follows a cosine
    from ``peak`` to ``final_ratio * peak`` at the last step.

    Args:
        step: The step, from 0.
        total_steps: The number of steps of the run.
        peak: The highest learning rate.
        warmup_steps: The number of warmup steps.
        final_ratio: The fraction of ``peak`` at the last step.
    """
    # A short run keeps half of its steps for the decrease.
    warmup = min(warmup_steps, max(0, (total_steps - 1) // 2))
    if step < warmup:
        return peak * (step + 1) / (warmup + 1)
    span = max(1, total_steps - 1 - warmup)
    progress = min(1.0, (step - warmup) / span)
    return peak * (final_ratio + (1 - final_ratio) * 0.5 * (1 + math.cos(math.pi * progress)))


def draw_schedule(
    windows: Sequence[Window],
    steps: int,
    windows_per_step: int,
    orchestrator_fraction: float,
    seed: int,
) -> list[list[int]]:
    """Draw the windows of each optimizer step.

    Each draw selects a task uniformly, then a group, then one window of the
    group uniformly. The draws are with replacement. A task that has only one
    group uses that group.

    Args:
        windows: The training windows.
        steps: The number of optimizer steps.
        windows_per_step: The number of windows in each step.
        orchestrator_fraction: The probability of the orchestrator group.
        seed: The seed of the draws.

    Returns:
        The window indices of each step.
    """
    by_task: dict[str, dict[bool, list[int]]] = {}
    for index, window in enumerate(windows):
        groups = by_task.setdefault(window.task_id, {})
        groups.setdefault(window.group == GROUP_ORCHESTRATOR, []).append(index)
    if not by_task:
        raise ValueError("there is no training window")
    tasks = sorted(by_task)
    rng = random.Random(f"mass-sft:{seed}")
    schedule: list[list[int]] = []
    for _ in range(steps):
        batch: list[int] = []
        for _ in range(windows_per_step):
            groups = by_task[rng.choice(tasks)]
            orchestrator = rng.random() < orchestrator_fraction
            if orchestrator not in groups:
                orchestrator = not orchestrator
            batch.append(rng.choice(groups[orchestrator]))
        schedule.append(batch)
    return schedule


@dataclass(frozen=True)
class SFTPlan:
    """The work and the cost of a training run, calculated without a call to Tinker.

    Attributes:
        base_model: The base model.
        renderer_config: The complete settings of the renderer.
        learning_rate: The highest learning rate.
        steps: The number of optimizer steps.
        windows_per_step: The number of windows in each step.
        evaluations: The number of validation passes.
        train_tokens: The model-input tokens of all training steps. This
            number is exact, because the sampling schedule is drawn before the
            run.
        validation_tokens: The model-input tokens of one validation pass.
        scheduled_supervised_tokens: The supervised targets of all training
            steps (N_processed at the end of the run).
        max_train_tokens: The limit of the run.
        train: The counts of the training windows.
        validation: The counts of the validation windows.
        resume_from: The checkpoint that the run continues from.
    """

    base_model: str
    renderer_config: RendererConfig
    learning_rate: float
    steps: int
    windows_per_step: int
    evaluations: int
    train_tokens: int
    validation_tokens: int
    scheduled_supervised_tokens: int
    max_train_tokens: int
    train: RenderStats
    validation: RenderStats
    resume_from: str | None = None

    @property
    def planned_tokens(self) -> int:
        """The tokens that the run sends to the Tinker training API."""
        return self.train_tokens + self.evaluations * self.validation_tokens

    @property
    def within_budget(self) -> bool:
        """``True`` if :attr:`planned_tokens` is not more than ``max_train_tokens``."""
        return self.planned_tokens <= self.max_train_tokens

    def summary(self) -> str:
        """Return one paragraph that describes the plan."""
        train, val = self.train, self.validation
        return (
            f"{train.conversations} train conversations -> {train.examples} turns -> "
            f"{train.windows} windows ({train.windows_by_group}; packing saves "
            f"{train.unpacked_tokens - train.tokens} of {train.unpacked_tokens} tokens; "
            f"{train.truncated_windows} windows start after the start of their sequence). "
            f"Stored supervision: {train.supervised_tokens} tokens. Validation: {val.windows} "
            f"windows, {self.validation_tokens} tokens for each of {self.evaluations} passes. "
            f"{self.steps} steps x {self.windows_per_step} windows = {self.train_tokens} train "
            f"tokens ({self.scheduled_supervised_tokens} supervised). Total "
            f"{self.planned_tokens} tokens; limit {self.max_train_tokens} "
            f"({'within' if self.within_budget else 'OVER'} budget). Learning rate "
            f"{self.learning_rate:g}, renderer {describe_renderer(self.renderer_config)}. "
            f"Compared with inference: "
            f"{train.exact_examples} of {train.examples} turns are exact, "
            f"{train.rewritten_prompt_examples} have a rewritten prompt."
            + (f" Continues from {self.resume_from}." if self.resume_from else "")
        )

    def to_dict(self) -> dict[str, Any]:
        """Return a dict that you can write as JSON."""
        data = dict(self.__dict__)
        data["train"], data["validation"] = self.train.to_dict(), self.validation.to_dict()
        data["planned_tokens"], data["within_budget"] = self.planned_tokens, self.within_budget
        data["summary"] = self.summary()
        return data


@dataclass
class SFTResult:
    """The result of :func:`train_sft`.

    Attributes:
        plan: The plan of the run.
        dry_run: ``True`` if the run sent nothing to Tinker.
        base_model: The base model.
        renderer_config: The complete settings of the renderer. Use them for
            sampling from the checkpoint.
        sampler_path: The selected checkpoint: the ``tinker://`` path with the
            lowest validation loss. It is ``None`` for a dry run.
        state_path: The training state of the selected checkpoint, if the run
            saved states.
        selected_step: The number of optimizer steps of the selected checkpoint.
        tokens_used: The tokens that the run sent to the Tinker training API.
        processed_supervised_tokens: The supervised targets of the steps up to
            the selected checkpoint (N_processed in the paper).
        checkpoints: One entry for each saved checkpoint: ``step``,
            ``sampler_path``, ``state_path`` and ``validation_nll``.
        metrics: One entry for each optimizer step.
        validation: One entry for each validation pass.
    """

    plan: SFTPlan
    dry_run: bool
    base_model: str
    renderer_config: RendererConfig
    sampler_path: str | None = None
    state_path: str | None = None
    selected_step: int | None = None
    tokens_used: int = 0
    processed_supervised_tokens: int = 0
    checkpoints: list[dict[str, Any]] = field(default_factory=list)
    metrics: list[dict[str, float]] = field(default_factory=list)
    validation: list[dict[str, float]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        """Return a dict that you can write as JSON."""
        data = dict(self.__dict__)
        data["plan"] = self.plan.to_dict()
        return data


def _evaluation_steps(total_steps: int, eval_every: int) -> list[int]:
    """The step counts after which the run validates and saves a checkpoint."""
    return sorted({*range(eval_every, total_steps + 1, eval_every), total_steps})


def _training_client(service: Any, config: SFTConfig) -> Any:
    """A new adapter on the base model, or the adapter of ``config.resume_from``."""
    if config.resume_from is None:
        return service.create_lora_training_client(
            base_model=config.base_model, rank=config.lora_rank, seed=config.seed
        ).result()
    client = service.create_training_client_from_state(config.resume_from).result()
    trained_from = client.get_info().model_data.model_name
    if trained_from and trained_from != config.base_model:
        raise ValueError(
            f"{config.resume_from} is a checkpoint of {trained_from}, but config.base_model is "
            f"{config.base_model}"
        )
    return client


def train_sft(
    train_conversations: Iterable[Conversation],
    validation_conversations: Iterable[Conversation],
    config: SFTConfig,
    *,
    dry_run: bool = False,
    service_client: Any = None,
    on_checkpoint: Callable[[dict[str, Any]], None] | None = None,
) -> SFTResult:
    """Train a LoRA adapter on teacher conversations and select a checkpoint.

    Args:
        train_conversations: The conversations of the training teachers, from
            :func:`mass.dataset.episode_conversations`.
        validation_conversations: The conversations of the validation
            teachers. If there is none, the result is the last checkpoint.
        config: The settings, with the token limit.
        dry_run: Make the windows and the plan without a call to Tinker.
        service_client: The Tinker service client to use.
        on_checkpoint: A function that gets the entry of each saved
            checkpoint. Use it to write the progress of a long run to a file.

    Returns:
        The plan, the metrics, and the selected checkpoint.

    Raises:
        TokenBudgetExceeded: If the plan is more than ``max_train_tokens``. The
            function raises it before a call to Tinker.
        ValueError: If there is no training window, or if ``resume_from`` is a
            checkpoint of a different base model.
    """
    renderer = resolve_renderer(config.base_model, config.renderer)
    settings = renderer_config(renderer)

    def render(conversations: Iterable[Conversation]) -> tuple[list[Window], RenderStats]:
        return render_windows(
            conversations,
            renderer,
            base_model=config.base_model,
            max_window_tokens=config.max_window_tokens,
            context_tokens=config.context_tokens,
            pack=config.pack,
        )

    windows, train_stats = render(train_conversations)
    val_windows, val_stats = render(validation_conversations)

    steps = config.steps or max(
        1, math.ceil(config.epochs * len(windows) / config.windows_per_step)
    )
    schedule = (
        draw_schedule(
            windows, steps, config.windows_per_step, config.orchestrator_fraction, config.seed
        )
        if windows
        else []
    )
    evaluation_steps = _evaluation_steps(steps, config.eval_every)
    learning_rate = config.learning_rate or default_learning_rate(config.base_model)
    plan = SFTPlan(
        base_model=config.base_model,
        renderer_config=settings,
        learning_rate=learning_rate,
        steps=steps,
        windows_per_step=config.windows_per_step,
        evaluations=len(evaluation_steps) + 1 if val_windows else 0,
        train_tokens=sum(windows[i].input_tokens for batch in schedule for i in batch),
        validation_tokens=sum(window.input_tokens for window in val_windows),
        scheduled_supervised_tokens=sum(windows[i].supervised for batch in schedule for i in batch),
        max_train_tokens=config.max_train_tokens,
        train=train_stats,
        validation=val_stats,
        resume_from=config.resume_from,
    )
    logger.info("SFT plan: %s", plan.summary())
    result = SFTResult(
        plan=plan, dry_run=dry_run, base_model=config.base_model, renderer_config=settings
    )
    if dry_run:
        return result
    if not windows:
        raise ValueError("no training window; check the teacher conversations")
    if not plan.within_budget:
        raise TokenBudgetExceeded(
            f"training would send {plan.planned_tokens} tokens to Tinker, over the limit of "
            f"{config.max_train_tokens}; reduce the steps or raise max_train_tokens"
        )

    service = service_client if service_client is not None else tinker.ServiceClient()
    client = _training_client(service, config)

    def spend(tokens: int) -> None:
        if result.tokens_used + tokens > config.max_train_tokens:
            raise TokenBudgetExceeded(
                f"the next request would bring the run to {result.tokens_used + tokens} tokens, "
                f"over the limit of {config.max_train_tokens}"
            )
        result.tokens_used += tokens

    def validate(step: int) -> float | None:
        if not val_windows:
            return None
        requests = []
        size = config.eval_batch_windows
        for start in range(0, len(val_windows), size):
            batch = [window.datum() for window in val_windows[start : start + size]]
            spend(sum(window.input_tokens for window in val_windows[start : start + size]))
            requests.append((batch, client.forward(batch, "cross_entropy")))
        logprobs: list[Any] = []
        weights: list[Any] = []
        for batch, future in requests:
            outputs = future.result()
            logprobs.extend(output["logprobs"] for output in outputs.loss_fn_outputs)
            weights.extend(datum.loss_fn_inputs["weights"] for datum in batch)
        nll = float(compute_mean_nll(logprobs, weights))
        result.validation.append({"step": step, "validation_nll": nll})
        logger.info("step %d: validation_nll=%.4f", step, nll)
        return nll

    pending: deque[tuple[int, list[Any], Any, Any, float, int, int]] = deque()

    def collect() -> None:
        step, batch, forward_backward, optim, rate, tokens, supervised = pending.popleft()
        outputs = forward_backward.result()
        optim.result()
        nll = compute_mean_nll(
            [output["logprobs"] for output in outputs.loss_fn_outputs],
            [datum.loss_fn_inputs["weights"] for datum in batch],
        )
        result.metrics.append(
            {
                "step": step,
                "learning_rate": rate,
                "train_nll": float(nll),
                "num_tokens": tokens,
                "supervised_tokens": supervised,
            }
        )
        logger.info("step %d/%d: train_nll=%.4f lr=%.2e", step + 1, steps, nll, rate)

    def checkpoint(step: int, validation_nll: float | None) -> None:
        name = f"{config.checkpoint_prefix}-step{step:05d}"
        ttl = config.checkpoint_ttl_seconds
        entry: dict[str, Any] = {
            "step": step,
            "validation_nll": validation_nll,
            "sampler_path": str(
                client.save_weights_for_sampler(name, ttl_seconds=ttl).result().path
            ),
            "state_path": None,
        }
        if config.save_state:
            entry["state_path"] = str(client.save_state(name, ttl_seconds=ttl).result().path)
        result.checkpoints.append(entry)
        logger.info("saved checkpoint %s", entry["sampler_path"])
        if on_checkpoint is not None:
            on_checkpoint(entry)

    try:
        validate(0)
        for step, indices in enumerate(schedule):
            batch_windows = [windows[i] for i in indices]
            batch = [window.datum() for window in batch_windows]
            tokens = sum(window.input_tokens for window in batch_windows)
            spend(tokens)
            rate = learning_rate_at(
                step, steps, learning_rate, config.warmup_steps, config.final_lr_ratio
            )
            forward_backward = client.forward_backward(batch, "cross_entropy")
            optim = client.optim_step(
                tinker.AdamParams(
                    learning_rate=rate,
                    beta1=config.beta1,
                    beta2=config.beta2,
                    eps=config.eps,
                    weight_decay=config.weight_decay,
                    grad_clip_norm=config.grad_clip_norm,
                )
            )
            supervised = sum(window.supervised for window in batch_windows)
            pending.append((step, batch, forward_backward, optim, rate, tokens, supervised))
            done = step + 1
            while len(pending) > (0 if done in evaluation_steps else config.pipeline_depth):
                collect()
            if done in evaluation_steps:
                checkpoint(done, validate(done))
    except Exception as error:
        saved = [entry["sampler_path"] for entry in result.checkpoints]
        error.add_note(
            f"The run stopped after {len(result.metrics)} of {steps} steps and "
            f"{result.tokens_used} tokens. Saved checkpoints: {saved or 'none'}."
        )
        raise

    scored = [entry for entry in result.checkpoints if entry["validation_nll"] is not None]
    best = (
        min(scored, key=lambda entry: (entry["validation_nll"], entry["step"]))
        if scored
        else result.checkpoints[-1]
    )
    result.sampler_path = best["sampler_path"]
    result.state_path = best["state_path"]
    result.selected_step = best["step"]
    result.processed_supervised_tokens = int(
        sum(metric["supervised_tokens"] for metric in result.metrics[: best["step"]])
    )
    initial = result.validation[0]["validation_nll"] if result.validation else None
    if initial is not None and best["validation_nll"] >= initial:
        logger.warning(
            "the validation loss did not decrease: %.4f before training, %.4f at the selected "
            "checkpoint",
            initial,
            best["validation_nll"],
        )
    logger.info("selected checkpoint: step %d, %s", best["step"], result.sampler_path)
    return result
