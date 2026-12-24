"""The workflow optimizer L_opt: propose the next workflow from the feedback history."""

from __future__ import annotations

import logging
from collections.abc import Iterable, Sequence
from dataclasses import dataclass

from .models import BackendFactory, SamplingBudgetExceeded, complete
from .prompts import OPTIMIZER_SYSTEM, optimization_prompt
from .tasks import Task
from .workflow import Workflow, WorkflowError, WorkflowLimits, parse_workflow

__all__ = ["Proposal", "WorkflowOptimizer"]

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class Proposal:
    """The result of one request to the optimizer.

    Attributes:
        workflow: The proposed workflow. It passed the guardrails.
        attempts: The number of model calls that the proposal needed.
        fallback: ``True`` if no response passed the guardrails. The workflow is
            then the best workflow, and the search executes it again.
    """

    workflow: Workflow
    attempts: int
    fallback: bool = False


class WorkflowOptimizer:
    """Propose workflows with a model, and keep only those that pass the guardrails.

    Args:
        model: The optimizer model. In homogeneous MASS, it is the current
            model.
        limits: The structural guardrails. A proposal must pass them.
        retries: The number of corrections that the optimizer can make. Each
            correction request gives the cause of the refusal to the model.
        max_feedback: The number of feedback texts in the prompt. The prompt
            has the newest texts.
        max_feedback_chars: The largest length of one feedback text.
    """

    def __init__(
        self,
        model: BackendFactory,
        *,
        limits: WorkflowLimits | None = None,
        retries: int = 3,
        max_feedback: int = 6,
        max_feedback_chars: int = 3000,
    ) -> None:
        self.model = model
        self.limits = limits or WorkflowLimits()
        self.retries = retries
        self.max_feedback = max_feedback
        self.max_feedback_chars = max_feedback_chars

    def propose(
        self,
        task: Task,
        *,
        previous: Workflow,
        best: Workflow,
        feedback: Sequence[str],
        seed: int | None = None,
        executed: Iterable[str] = (),
    ) -> Proposal:
        """Return the next workflow w^(i).

        This is the call L_opt(w^(i-1), w*, D_t; x_opt) of Algorithm 2.

        Args:
            task: The task.
            previous: The most recent workflow w^(i-1).
            best: The retained best workflow w*.
            feedback: The feedback history D_t.
            seed: The sampling seed.
            executed: The fingerprints of the workflows that the search
                executed. A proposal that is equal to one of them is refused.

        Raises:
            Exception: If each call of the model fails, the function raises the
                last error. A failed call is not a reason to execute the best
                workflow again.
        """
        history = [text[: self.max_feedback_chars] for text in feedback[-self.max_feedback :]]
        known = {previous.fingerprint, best.fingerprint, *executed}
        correction: str | None = None
        attempts = 0
        responses = 0
        failure: Exception | None = None
        for attempt in range(self.retries + 1):
            prompt = optimization_prompt(
                task.prompt, best, previous, history, self.limits, correction=correction
            )
            attempts += 1
            try:
                backend = self.model.backend(
                    agent_id="optimizer", seed=None if seed is None else seed + attempt
                )
                text = complete(backend, OPTIMIZER_SYSTEM, prompt)
            except SamplingBudgetExceeded:
                raise
            except Exception as exc:
                logger.warning("the optimizer call failed (attempt %d): %s", attempt + 1, exc)
                failure = exc
                continue
            responses += 1
            try:
                workflow = parse_workflow(text, self.limits)
            except WorkflowError as exc:
                correction = str(exc)
                logger.info("the optimizer proposal was refused: %s", exc)
                continue
            if workflow.fingerprint in known:
                correction = (
                    "the proposal is equal to a workflow that was executed; change the hops or "
                    "an output contract"
                )
                continue
            return Proposal(workflow, attempts)
        if responses == 0 and failure is not None:
            raise failure
        logger.warning("no proposal for task %s passed the guardrails", task.task_id)
        return Proposal(best, attempts, fallback=True)
