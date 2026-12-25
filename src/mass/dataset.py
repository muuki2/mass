"""Make the SFT data: conversations of teachers, and windows of tokens with loss masks.

The data path has two steps.

**Conversations.** camel-tinker makes one conversation for the orchestrator of
an episode and one for each worker. The orchestrator conversation starts with
the task, the workflow and the directive. :func:`episode_conversations`
replaces that first message with the bare task. Thus the model learns to
coordinate without a workflow in its prompt. The assignments of the workers do
not change.

**Windows.** camel-tinker renders each assistant turn as one example: the
prompt that the model saw, then the tokens that it sampled. Only the turn has
loss. :func:`render_windows` then makes windows from the examples:

* *Exact packing.* If the tokens of one example are the start of the next
  example, the two examples are one sequence with two loss spans. A causal
  model gives each token the same loss in the two forms. Thus the packed
  sequence gives the same gradient signal for fewer tokens. If the renderer
  changes the history, for example if it removes the reasoning of earlier
  turns, the tokens are different and the examples stay apart.
* *Window limit.* A sequence that is longer than ``max_window_tokens`` becomes
  more than one window. A later window starts with up to ``context_tokens``
  tokens of the earlier text. These tokens have no loss.
"""

from __future__ import annotations

import logging
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import tinker
import torch
from camel_tinker import Conversation, MessageTransform, build_conversations
from camel_tinker.rendering import ConversionError, Renderer, conversation_to_checked_examples
from tinker_cookbook.supervised.common import datum_from_model_input_weights

from .executor import Episode
from .prompts import ORCHESTRATOR_SYSTEM
from .tools import ORCHESTRATOR

__all__ = [
    "GROUP_ORCHESTRATOR",
    "GROUP_WORKER",
    "RenderStats",
    "Window",
    "episode_conversations",
    "pack_examples",
    "render_windows",
    "split_windows",
    "strip_workflow_transform",
]

logger = logging.getLogger(__name__)

GROUP_ORCHESTRATOR = "orchestrator"
"""The sampling group of the orchestrator conversations."""

GROUP_WORKER = "worker"
"""The sampling group of the worker conversations and of all other conversations."""


def strip_workflow_transform(prompt: str, bare_prompt: str) -> MessageTransform:
    """Return a transform that replaces the prompt of the orchestrator with the bare task.

    The prompt of the orchestrator is the task with the workflow and the
    directive. The transform replaces this text in each user message that
    contains it. Usually this is the first message of the orchestrator. If
    CAMEL replaced a long history with a summary, the text is in a later
    message too. A worker conversation does not contain the text, so it does
    not change.

    Args:
        prompt: The prompt that the orchestrator got.
        bare_prompt: The bare task prompt x_t.
    """
    target = prompt.strip()

    def transform(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
        if not target or target == bare_prompt:
            return messages
        for message in messages:
            content = message.get("content")
            if message.get("role") == "user" and isinstance(content, str) and target in content:
                message["content"] = content.replace(target, bare_prompt)
        return messages

    return transform


def _is_orchestrator(conversation: Conversation) -> bool:
    """Return ``True`` for the task-solving conversation of the orchestrator.

    If CAMEL makes a summary of a long history, the summary call uses the
    model backend of its agent, so the records have the agent ID of that
    agent. Such a call has its own system message. It is an auxiliary
    conversation and not a part of the orchestration.
    """
    if conversation.agent_id != ORCHESTRATOR or not conversation.messages:
        return False
    first = conversation.messages[0]
    return first.get("role") == "system" and first.get("content") == ORCHESTRATOR_SYSTEM


def episode_conversations(episode: Episode, *, strip_workflow: bool = True) -> list[Conversation]:
    """Return the training conversations of one episode.

    Each conversation gets this metadata: ``task_id``, ``episode_id`` and
    ``group``. The group is ``"orchestrator"`` for the conversation of the
    orchestrator, and ``"worker"`` for the conversations of the workers and for
    auxiliary conversations, for example a summary call.

    Args:
        episode: A teacher episode.
        strip_workflow: Replace the first message of the orchestrator with the
            bare task prompt.
    """
    transform = (
        strip_workflow_transform(episode.prompt, episode.bare_prompt) if strip_workflow else None
    )
    conversations = build_conversations(episode.trajectory, transform=transform)
    for conversation in conversations:
        conversation.metadata.update(
            task_id=episode.task_id,
            episode_id=episode.episode_id,
            group=GROUP_ORCHESTRATOR if _is_orchestrator(conversation) else GROUP_WORKER,
        )
    return conversations


@dataclass
class Window:
    """One training sequence with its loss mask.

    Attributes:
        tokens: The token IDs.
        weights: One value for each token. A token with a value above 0 is a
            supervised target.
        task_id: The task of the source conversation.
        group: ``"orchestrator"`` or ``"worker"``.
        episode_id: The episode of the source conversation.
        exact: ``True`` if each prompt in the window has the fingerprint that
            camel-tinker recorded at inference, and each turn is the sampled
            tokens. ``False`` if a prompt is different, as it is after the
            removal of the workflow. ``None`` if there is no data for the
            comparison.
        truncated: ``True`` if the window limit removed the start of the
            sequence.
    """

    tokens: np.ndarray
    weights: np.ndarray
    task_id: str = ""
    group: str = GROUP_WORKER
    episode_id: str = ""
    exact: bool | None = None
    truncated: bool = False

    @property
    def length(self) -> int:
        """The number of tokens of the window."""
        return int(self.tokens.size)

    @property
    def input_tokens(self) -> int:
        """The number of tokens that the datum sends to Tinker.

        Training predicts each token from the tokens before it. Thus the last
        token is a target only, and the model input has one token fewer.
        """
        return max(0, int(self.tokens.size) - 1)

    @property
    def supervised(self) -> int:
        """The number of supervised targets n(z).

        The first token of a window has no prediction, so it is not counted.
        """
        return int(np.count_nonzero(self.weights[1:] > 0))

    def datum(self) -> tinker.Datum:
        """Return the Tinker datum, with the mean loss over the supervised tokens."""
        model_input = tinker.ModelInput.from_ints(self.tokens.tolist())
        weights = torch.from_numpy(self.weights.astype(np.float32))
        return datum_from_model_input_weights(model_input, weights, reduction="mean")


@dataclass
class RenderStats:
    """The counts of :func:`render_windows`.

    Attributes:
        conversations: The conversations that gave one window or more.
        skipped_conversations: The conversations that the renderer could not
            express.
        examples: The assistant turns, which are the examples before packing.
        exact_examples: The examples that are the same as inference.
        rewritten_prompt_examples: The examples with a prompt that is different
            from the recorded prompt. The removal of the workflow causes this
            for the orchestrator.
        windows: The windows.
        truncated_windows: The windows without the start of their sequence.
        unpacked_tokens: The model-input tokens of all examples before packing.
        tokens: The model-input tokens of all windows. Tinker charges for
            model-input tokens in training.
        supervised_tokens: The supervised targets of all windows (N_stored).
        windows_by_group: The number of windows of each group.
    """

    conversations: int = 0
    skipped_conversations: int = 0
    examples: int = 0
    exact_examples: int = 0
    rewritten_prompt_examples: int = 0
    windows: int = 0
    truncated_windows: int = 0
    unpacked_tokens: int = 0
    tokens: int = 0
    supervised_tokens: int = 0
    windows_by_group: dict[str, int] = field(default_factory=dict)

    @property
    def packing_ratio(self) -> float:
        """The tokens before packing divided by the tokens after packing."""
        return self.unpacked_tokens / self.tokens if self.tokens else 1.0

    def to_dict(self) -> dict[str, Any]:
        """Return a dict that you can write as JSON."""
        return {**self.__dict__, "packing_ratio": round(self.packing_ratio, 4)}


def _combine(first: bool | None, second: bool | None) -> bool | None:
    """The exactness of two examples in one sequence."""
    if first is False or second is False:
        return False
    if first is None or second is None:
        return None
    return True


def pack_examples(
    examples: Sequence[tuple[np.ndarray, np.ndarray, bool | None]],
) -> list[tuple[np.ndarray, np.ndarray, bool | None]]:
    """Join each example with the next example that starts with its tokens.

    Args:
        examples: ``(tokens, weights, exact)`` for each assistant turn of one
            conversation, in the sequence of the turns.

    Returns:
        The sequences. A sequence has the tokens of its last example, and the
        loss spans of all its examples.
    """
    packed: list[tuple[np.ndarray, np.ndarray, bool | None]] = []
    for tokens, weights, exact in examples:
        if packed:
            last_tokens, last_weights, last_exact = packed[-1]
            size = last_tokens.size
            if tokens.size > size and np.array_equal(tokens[:size], last_tokens):
                merged = weights.copy()
                merged[:size] = np.maximum(merged[:size], last_weights)
                packed[-1] = (tokens, merged, _combine(last_exact, exact))
                continue
        packed.append((tokens, weights, exact))
    return packed


def split_windows(
    tokens: np.ndarray, weights: np.ndarray, max_window_tokens: int, context_tokens: int
) -> list[tuple[np.ndarray, np.ndarray, bool]]:
    """Cut a sequence into windows of ``max_window_tokens`` tokens or fewer.

    A sequence that is short enough is one window. For a longer sequence:

    * The first window starts at the start of the sequence.
    * Each later window starts ``context_tokens`` tokens before the first
      supervised token that no earlier window contains.
    * A supervised token has loss in one window only.

    Args:
        tokens: The token IDs.
        weights: The loss weights.
        max_window_tokens: The largest length of a window (L_max).
        context_tokens: The largest length of the earlier text at the start of
            a later window. It has no loss.

    Returns:
        ``(tokens, weights, truncated)`` for each window. ``truncated`` is
        ``True`` if the window does not start at the start of the sequence.
    """
    if max_window_tokens < 2:
        raise ValueError("max_window_tokens must be 2 or more")
    if not 0 <= context_tokens < max_window_tokens:
        raise ValueError("context_tokens must be 0 or more and less than max_window_tokens")
    total = int(tokens.size)
    if total <= max_window_tokens:
        return [(tokens, weights, False)]
    supervised = np.flatnonzero(weights > 0)
    context = max(1, context_tokens)  # The first token of a window has no prediction.
    windows: list[tuple[np.ndarray, np.ndarray, bool]] = []
    covered = 0
    while True:
        remaining = supervised[supervised >= covered]
        if remaining.size == 0:
            break
        first = int(remaining[0])
        start = 0 if not windows and first < max_window_tokens else max(0, first - context)
        end = min(total, start + max_window_tokens)
        window_weights = weights[start:end].copy()
        if covered > start:
            window_weights[: covered - start] = 0
        windows.append((tokens[start:end], window_weights, start > 0))
        covered = end
    return windows


def render_windows(
    conversations: Iterable[Conversation],
    renderer: Renderer,
    *,
    base_model: str,
    max_window_tokens: int = 49_152,
    context_tokens: int = 8_192,
    pack: bool = True,
) -> tuple[list[Window], RenderStats]:
    """Render conversations into training windows.

    Args:
        conversations: The output of :func:`episode_conversations`.
        renderer: The renderer that the model uses at inference.
        base_model: The base model that sampled the conversations. A turn uses
            its sampled tokens only if the record has this base model and the
            settings of ``renderer``.
        max_window_tokens: The largest length of a window (L_max). The paper
            uses 49,152.
        context_tokens: The largest length of the earlier text at the start of
            a later window. The paper uses 8,192.
        pack: Join examples that continue one another (exact packing).

    Returns:
        The windows and the counts.
    """
    windows: list[Window] = []
    stats = RenderStats()
    for conversation in conversations:
        try:
            checked = conversation_to_checked_examples(
                conversation.messages,
                conversation.tools,
                renderer,
                base_model=base_model,
            )
        except ConversionError as exc:
            logger.warning(
                "skipping run %r agent %r: %s", conversation.run_id, conversation.agent_id, exc
            )
            stats.skipped_conversations += 1
            continue
        examples = [
            (
                np.asarray(example.model_input.to_ints(), dtype=np.int32),
                example.weights.numpy().astype(np.float32),
                example.exact,
            )
            for example in checked
        ]
        if not examples:
            continue
        stats.conversations += 1
        stats.examples += len(examples)
        stats.exact_examples += sum(1 for _, _, exact in examples if exact is True)
        stats.rewritten_prompt_examples += sum(1 for _, _, exact in examples if exact is False)
        stats.unpacked_tokens += sum(max(0, int(tokens.size) - 1) for tokens, _, _ in examples)
        metadata = conversation.metadata
        group = str(metadata.get("group") or GROUP_WORKER)
        for tokens, weights, exact in pack_examples(examples) if pack else examples:
            for part_tokens, part_weights, truncated in split_windows(
                tokens, weights, max_window_tokens, context_tokens
            ):
                window = Window(
                    tokens=part_tokens,
                    weights=part_weights,
                    task_id=str(metadata.get("task_id") or ""),
                    group=group,
                    episode_id=str(metadata.get("episode_id") or conversation.run_id),
                    exact=exact,
                    truncated=truncated,
                )
                if window.supervised == 0:
                    continue
                windows.append(window)
                stats.windows += 1
                stats.truncated_windows += truncated
                stats.tokens += window.input_tokens
                stats.supervised_tokens += window.supervised
                stats.windows_by_group[group] = stats.windows_by_group.get(group, 0) + 1
    return windows, stats
