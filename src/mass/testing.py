"""Offline stand-ins for Tinker, for tests and for a run without cost.

With this module, the full MASS loop runs on one machine without a network
connection and without an API key:

* The renderers are the real renderers of ``tml-renderers``. Each renderer
  contains its real tokenizer. Thus the fakes need no download.
* :class:`PolicySamplingClient` is a Tinker sampling client that gets the text
  of each completion from a function (a policy).
* :class:`FakeServiceClient` makes training clients that record each call.
* :func:`team_policy` plays all roles of a MASS run: the orchestrator, the
  workers, the evaluator and the optimizer.

A policy writes each completion in the format of Qwen3. For a model that has a
different format, the sampling client changes the completion into the format
of that model. Thus one policy tests each model of :data:`MODELS`.

The fakes follow the fakes of the camel-tinker tests. They show that the code
paths are correct. They do not show that a model improves.
"""

from __future__ import annotations

import asyncio
import json
import re
import threading
from collections.abc import Callable, Generator, Mapping, Sequence
from dataclasses import dataclass, field
from functools import cache
from typing import Any, Generic, TypeVar

import numpy as np
import tinker
from camel_tinker.rendering import (
    STOP_SEQUENCE,
    ConversionError,
    Parser,
    Renderer,
    conversation_to_examples,
    parse_completion,
    render_prompt,
)

from .models import ModelSpec, SamplingBudget, TinkerModel, resolve_renderer
from .prompts import EVALUATOR_SYSTEM, OPTIMIZER_SYSTEM, WORKER_SYSTEM

__all__ = [
    "BASE_MODEL",
    "END",
    "MODELS",
    "PROPOSAL_QUALITIES",
    "FakeFuture",
    "FakeServiceClient",
    "FakeTrainingClient",
    "Policy",
    "PolicySamplingClient",
    "completion_tokens",
    "decode",
    "encode",
    "fake_model",
    "first_user_message",
    "judge_policy",
    "optimizer_policy",
    "orchestrator_policy",
    "proposal",
    "team_policy",
    "tool_call",
    "tool_results",
    "worker_policy",
]

T = TypeVar("T")

BASE_MODEL = "Qwen/Qwen3-8B"
"""The base model of the fake model. The fakes use its real renderer and tokenizer."""

MODELS = (
    "Qwen/Qwen3-8B",
    "Qwen/Qwen3.5-4B",
    "Qwen/Qwen3.8-27B",
    "Qwen/Qwen4-35B-A3B",
    "thinkingmachines/Inkling-2-Mini",
)
"""The base models that the fakes can play, each with its default renderer.

The five models write reasoning and tool calls in four different formats."""

END = "<|im_end|>"
"""The end token of a completion. A policy puts it at the end of a complete response."""

_TOOL_RESULT_MARKS = ("<tool_response>", "<|im_start|>tool\n", "<|message_tool|>")
"""The start of a tool result in a prompt: Qwen3 to Qwen3.8, then Qwen4, then Inkling 2."""

_USER_MESSAGE_MARKS = (
    ("<|im_start|>user\n", "<|im_end|>"),
    ("<|message_user|><|content_text|>", "<|end_message|>"),
)
"""The start and the end of a user message in a prompt: Qwen, then Inkling 2."""

Policy = Callable[[str, tinker.SamplingParams], str]
"""A function that gets the text of a prompt and gives the text of the completion.

The completion has the format of Qwen3: an optional ``<think>`` block, then
text, then tool calls (see :func:`tool_call`), then :data:`END`."""


@cache
def _renderer(base_model: str) -> Renderer:
    return resolve_renderer(base_model)


@cache
def _special_tokens(base_model: str) -> re.Pattern[str]:
    tokenizer: Any = _renderer(base_model).tokenizer
    specials = sorted(tokenizer.all_special_tokens, key=len, reverse=True)
    return re.compile("|".join(map(re.escape, specials)))


def encode(text: str, base_model: str = BASE_MODEL) -> list[int]:
    """Change text into token IDs as the model writes it: a special token is one ID."""
    tokenizer: Any = _renderer(base_model).tokenizer
    tokens: list[int] = []
    position = 0
    for match in _special_tokens(base_model).finditer(text):
        tokens.extend(tokenizer.encode_ordinary(text[position : match.start()]))
        tokens.append(tokenizer.encode_special(match.group()))
        position = match.end()
    tokens.extend(tokenizer.encode_ordinary(text[position:]))
    return tokens


def decode(tokens: Sequence[int], base_model: str = BASE_MODEL) -> str:
    """Change token IDs into text. The special tokens stay in the text."""
    tokenizer: Any = _renderer(base_model).tokenizer
    return str(tokenizer.decode([int(token) for token in tokens]))


@cache
def _script_parser() -> Parser:
    """A parser for the format of the policies, which is the format of Qwen3."""
    return render_prompt(_renderer(BASE_MODEL), [{"role": "user", "content": "x"}], None)[1]


def completion_tokens(
    text: str, base_model: str = BASE_MODEL, renderer: Renderer | None = None
) -> list[int]:
    """Return the tokens that a model writes for the completion of a policy.

    Args:
        text: A completion in the format of Qwen3.
        base_model: The model that writes the completion. A model of
            :data:`MODELS`.
        renderer: The renderer of the model, if it is not the default renderer
            of ``base_model``.

    Returns:
        For Qwen3 with its default renderer, the tokens of ``text``. For
        another model or another renderer, the tokens of the same reasoning,
        text and tool calls in that format. A model without reasoning writes
        no reasoning. A completion without :data:`END` is not complete. Its
        tokens are the tokens of ``text`` for each model.
    """
    if base_model == BASE_MODEL and renderer is None:
        return encode(text)
    parsed = parse_completion(_renderer(BASE_MODEL), _script_parser(), encode(text))
    if parsed.termination != STOP_SEQUENCE:
        return encode(text, base_model)
    # The renderer of the model writes the response as a training example. The
    # tokens with a weight are the tokens that the model writes.
    writer = renderer if renderer is not None else _renderer(base_model)
    message = dict(parsed.message)
    user = {"role": "user", "content": "x"}
    try:
        examples = conversation_to_examples([user, message], None, writer)
    except ConversionError:
        # The renderer has no reasoning, for example Qwen3.5 with enable_thinking off.
        message.pop("reasoning_content", None)
        examples = conversation_to_examples([user, message], None, writer)
    model_input, weights = examples[-1]
    ids = model_input.to_ints()
    return [int(token) for token, weight in zip(ids, weights.tolist(), strict=True) if weight > 0]


def tool_results(prompt: str) -> int:
    """Return the number of tool results in the text of a prompt."""
    return sum(prompt.count(mark) for mark in _TOOL_RESULT_MARKS)


class FakeFuture(Generic[T]):
    """A future that has its value from the start. It supports ``result`` and ``await``."""

    def __init__(self, value: T) -> None:
        self._value = value

    def result(self, timeout: float | None = None) -> T:
        """Return the value."""
        return self._value

    async def _get(self) -> T:
        await asyncio.sleep(0)
        return self._value

    def __await__(self) -> Generator[Any, None, T]:
        return self._get().__await__()


class PolicySamplingClient:
    """A sampling client that asks a policy for the text of each completion.

    Args:
        policy: The function that gives the completions.
        base_model: The model that the client plays. A model of :data:`MODELS`.
        renderer: The settings of the renderer of the model, as
            ``ModelSpec.renderer`` has them. The default is the default
            renderer of ``base_model``.

    Attributes:
        prompts: The text of each prompt that the client got, in sequence.
    """

    def __init__(
        self,
        policy: Policy,
        base_model: str = BASE_MODEL,
        renderer: Mapping[str, Any] | None = None,
    ) -> None:
        self.policy = policy
        self.base_model = base_model
        self._renderer = None if renderer is None else resolve_renderer(base_model, renderer)
        self.prompts: list[str] = []
        self._lock = threading.Lock()

    @property
    def calls(self) -> int:
        """The number of sampling requests."""
        return len(self.prompts)

    def sample(
        self,
        prompt: tinker.ModelInput,
        num_samples: int,
        sampling_params: tinker.SamplingParams,
        **_: Any,
    ) -> FakeFuture[tinker.SampleResponse]:
        """Return the completion of the policy. ``max_tokens`` cuts a long completion."""
        text = decode(prompt.to_ints(), self.base_model)
        with self._lock:
            self.prompts.append(text)
        completion = self.policy(text, sampling_params)
        tokens = completion_tokens(completion, self.base_model, self._renderer)
        stop_reason: Any = "stop"
        if sampling_params.max_tokens is not None and len(tokens) > sampling_params.max_tokens:
            tokens, stop_reason = tokens[: sampling_params.max_tokens], "length"
        sequences = [
            tinker.SampledSequence(
                stop_reason=stop_reason,
                sequence_id=f"seq-{i}",
                tokens_np=np.asarray(tokens, dtype=np.int32),
            )
            for i in range(num_samples)
        ]
        return FakeFuture(tinker.SampleResponse(sequences=sequences))

    def get_base_model(self) -> str:
        """Return the base model name of the fake model."""
        return self.base_model


def fake_model(
    policy: Policy,
    *,
    model: str | None = None,
    base_model: str = BASE_MODEL,
    renderer: Mapping[str, Any] | None = None,
    budget: SamplingBudget | None = None,
    max_tokens: int = 4096,
) -> TinkerModel:
    """Return a :class:`mass.models.TinkerModel` that samples from a policy.

    The model makes no Tinker client.

    Args:
        policy: The function that gives the completions.
        model: The model name, or a ``tinker://`` path for a fake checkpoint.
            The default is ``base_model``.
        base_model: The model that the fake plays. A model of :data:`MODELS`.
        renderer: The settings of the renderer, as ``ModelSpec.renderer`` has
            them. The default is the default renderer of ``base_model``.
        budget: A sampling budget.
        max_tokens: The largest length of one completion.
    """
    spec = ModelSpec(
        model=model or base_model, base_model=base_model, renderer=renderer, max_tokens=max_tokens
    )
    client = PolicySamplingClient(policy, base_model, renderer)
    return TinkerModel(spec, budget=budget, sampling_client=client)


# Training ------------------------------------------------------------------


@dataclass
class _Output:
    loss_fn_outputs: list[dict[str, tinker.TensorData]]


@dataclass
class _Saved:
    path: str


@dataclass
class _ModelData:
    model_name: str | None


@dataclass
class _Info:
    model_data: _ModelData
    lora_rank: int | None


def _default_validation_loss(steps: int) -> float:
    return 1.0 / (1 + steps)


@dataclass
class FakeTrainingClient:
    """A training client that records each call.

    Attributes:
        base_model: The base model of the adapter.
        rank: The LoRA rank.
        states: The saved checkpoints of the service, by path.
        validation_loss: A function that gives the loss of a validation pass
            from the number of optimizer steps before it. Thus a test can
            decide which checkpoint is the best.
        loaded_from: The checkpoint that the client continues from.
        forward_backward_calls: The data of each training request.
        forward_calls: The data of each validation request.
        optim_calls: The parameters of each optimizer step.
        saved: The name and the lifetime of each saved sampler checkpoint.
        saved_states: The name and the lifetime of each saved training state.
    """

    base_model: str
    rank: int
    states: dict[str, FakeTrainingClient]
    validation_loss: Callable[[int], float] = _default_validation_loss
    loaded_from: str | None = None
    forward_backward_calls: list[list[tinker.Datum]] = field(default_factory=list)
    forward_calls: list[list[tinker.Datum]] = field(default_factory=list)
    optim_calls: list[tinker.AdamParams] = field(default_factory=list)
    saved: list[tuple[str, int | None]] = field(default_factory=list)
    saved_states: list[tuple[str, int | None]] = field(default_factory=list)

    @staticmethod
    def _outputs(data: list[tinker.Datum], loss: float) -> _Output:
        outputs = []
        for datum in data:
            n = len(datum.loss_fn_inputs["target_tokens"].data)
            outputs.append(
                {"logprobs": tinker.TensorData(data=[-loss] * n, dtype="float32", shape=[n])}
            )
        return _Output(outputs)

    def forward_backward(
        self, data: list[tinker.Datum], loss_fn: str, **_: Any
    ) -> FakeFuture[_Output]:
        """Record a training request and return a loss of 0.5 for each token."""
        assert loss_fn == "cross_entropy"
        self.forward_backward_calls.append(list(data))
        return FakeFuture(self._outputs(data, 0.5))

    def forward(self, data: list[tinker.Datum], loss_fn: str, **_: Any) -> FakeFuture[_Output]:
        """Record a validation request and return the loss of ``validation_loss``."""
        assert loss_fn == "cross_entropy"
        self.forward_calls.append(list(data))
        return FakeFuture(self._outputs(data, self.validation_loss(len(self.optim_calls))))

    def optim_step(self, params: tinker.AdamParams) -> FakeFuture[None]:
        """Record an optimizer step."""
        self.optim_calls.append(params)
        return FakeFuture(None)

    def save_weights_for_sampler(
        self, name: str, ttl_seconds: int | None = None, **_: Any
    ) -> FakeFuture[_Saved]:
        """Record a sampler checkpoint and return its path."""
        self.saved.append((name, ttl_seconds))
        path = f"tinker://fake-run/sampler_weights/{name}"
        self.states[path] = self
        return FakeFuture(_Saved(path))

    def save_state(self, name: str, ttl_seconds: int | None = None, **_: Any) -> FakeFuture[_Saved]:
        """Record a training state and return its path."""
        self.saved_states.append((name, ttl_seconds))
        path = f"tinker://fake-run/weights/{name}"
        self.states[path] = self
        return FakeFuture(_Saved(path))

    def get_info(self) -> _Info:
        """Return the base model and the LoRA rank."""
        return _Info(_ModelData(self.base_model), self.rank)


class FakeServiceClient:
    """A service client that makes fake training clients.

    Args:
        validation_loss: The ``validation_loss`` of each training client.

    Attributes:
        training_clients: The training clients that the service made.
        states: The saved checkpoints, by path.
    """

    def __init__(self, validation_loss: Callable[[int], float] | None = None) -> None:
        self.training_clients: list[FakeTrainingClient] = []
        self.states: dict[str, FakeTrainingClient] = {}
        self._validation_loss = validation_loss

    def _client(self, base_model: str, rank: int, loaded_from: str | None) -> FakeTrainingClient:
        client = FakeTrainingClient(base_model, rank, self.states, loaded_from=loaded_from)
        if self._validation_loss is not None:
            client.validation_loss = self._validation_loss
        self.training_clients.append(client)
        return client

    def create_lora_training_client(
        self, base_model: str, rank: int = 32, **_: Any
    ) -> FakeFuture[FakeTrainingClient]:
        """Return a client for a new adapter."""
        return FakeFuture(self._client(base_model, rank, None))

    def create_training_client_from_state(
        self, path: str, **_: Any
    ) -> FakeFuture[FakeTrainingClient]:
        """Return a client that continues from a saved checkpoint."""
        if path not in self.states:
            raise RuntimeError(f"no checkpoint at {path}")
        source = self.states[path]
        return FakeFuture(self._client(source.base_model, source.rank, path))


# The scripted team -----------------------------------------------------------


def tool_call(name: str, **arguments: Any) -> str:
    """Return the text of one tool call, in the format of Qwen3."""
    body = json.dumps({"name": name, "arguments": arguments})
    return f"<tool_call>\n{body}\n</tool_call>{END}"


def first_user_message(prompt: str) -> str:
    """Return the first user message of a rendered prompt."""
    for start_mark, end_mark in _USER_MESSAGE_MARKS:
        if start_mark in prompt:
            start = prompt.index(start_mark) + len(start_mark)
            return prompt[start : prompt.index(end_mark, start)]
    raise ValueError("the prompt has no user message in a format of MODELS")


def _score(digest: str) -> int:
    match = re.search(r'"score":\s*(-?\d+)', digest)
    return int(match.group(1)) if match else -1


def judge_policy(prompt: str) -> str:
    """Prefer the workspace with the higher ``score`` in its metrics file."""
    body = prompt[prompt.index("# Workspace A") :]
    a, b = body.split("# Workspace B", 1)
    b = b.split("# Instructions", 1)[0]
    score_a, score_b = _score(a), _score(b)
    letter = "A" if score_a > score_b else "B" if score_b > score_a else "TIE"
    return f"A has score {score_a} and B has score {score_b}.\nVERDICT: {letter}{END}"


PROPOSAL_QUALITIES = (2, 1, 3, 3, 4, 2, 5, 5, 6, 6)
"""The quality of the proposal of each search iteration. Some proposals are worse than the best."""


def proposal(quality: int, version: int) -> dict[str, Any]:
    """Return a workflow of two subagents. The quality is in the first instruction."""
    return {
        "orchestrator": {"role": "Conductor", "instruction": f"Run version {version}."},
        "hops": ["agent_engineer", "agent_reviewer"],
        "agents": [
            {
                "agent_id": "agent_engineer",
                "role": "Engineer",
                "instruction": f"Write the solution. quality={quality}",
                "output_contract": {"files": ["src/solution.py"], "score": "int"},
            },
            {
                "agent_id": "agent_reviewer",
                "role": "Reviewer",
                "instruction": f"Review the solution of version {version}.",
                "output_contract": {"status": "PASS|FAIL"},
            },
        ],
    }


def optimizer_policy(prompt: str) -> str:
    """Propose the next workflow. Its quality comes from :data:`PROPOSAL_QUALITIES`."""
    version = len(re.findall(r"^Iteration \d+:", prompt, flags=re.MULTILINE)) + 1
    quality = PROPOSAL_QUALITIES[(version - 1) % len(PROPOSAL_QUALITIES)]
    return json.dumps(proposal(quality, version)) + END


def worker_policy(prompt: str, *, think: bool = False) -> str:
    """Do an assignment with file tools and then give a report.

    An engineer writes a solution and a metrics file with the score of its
    assignment. A reviewer reads the solution and edits it. With ``think``,
    each turn starts with reasoning, as the turns of the orchestrator do.
    """
    assignment = first_user_message(prompt)
    step = tool_results(prompt)
    thinking = f"<think>\nThis is step {step + 1} of my assignment.\n</think>\n\n" if think else ""
    if "REVIEW" in assignment:
        if step == 0:
            call = tool_call("read_file", path="src/solution.py", start_line=1, max_lines=400)
            return thinking + call
        if step == 1:
            return thinking + tool_call(
                "edit_file", path="src/solution.py", old_text="QUALITY", new_text="CHECKED_QUALITY"
            )
        return f"{thinking}Report: status PASS. I read and edited src/solution.py.{END}"
    match = re.search(r"score=(-?\d+)", assignment)
    score = int(match.group(1)) if match else 0
    if step == 0:
        content = f"QUALITY = {score}\n"
        return thinking + tool_call("write_file", path="src/solution.py", content=content)
    if step == 1:
        content = json.dumps({"score": score})
        return thinking + tool_call("write_file", path="results/metrics.json", content=content)
    report = f"Report: wrote src/solution.py and results/metrics.json. Score {score}."
    return f"{thinking}{report}{END}"


def orchestrator_policy(
    prompt: str, seed: int | None, *, bonus: int = 0, delegate: bool = True
) -> str:
    """Delegate to an engineer and to a reviewer, then give the final answer.

    The score of the workspace is ten times the quality in the workflow, plus
    a small part from the seed, plus ``bonus``. Thus a better workflow wins,
    and the runs of one workflow have a fixed ranking. Without ``delegate``,
    the orchestrator writes the metrics file itself.
    """
    task = first_user_message(prompt)
    match = re.search(r"quality=(\d+)", task)
    quality = int(match.group(1)) if match else 0
    score = 10 * quality + (seed or 0) % 5 + bonus
    step = tool_results(prompt)
    thinking = "<think>\nI follow the plan.\n</think>\n\n"
    if not delegate:
        if step == 0:
            content = json.dumps({"score": score})
            return thinking + tool_call("write_file", path="results/metrics.json", content=content)
        return f"{thinking}Done alone. Score {score}.{END}"
    if step == 0:
        return thinking + tool_call(
            "agent",
            role="Engineer",
            prompt=f"Write src/solution.py and results/metrics.json with score={score}.",
            subagent_type="general-purpose",
            run_in_background=False,
        )
    if step == 1:
        return thinking + tool_call(
            "agent",
            role="Reviewer",
            prompt="REVIEW src/solution.py and mark it as checked.",
            subagent_type="general-purpose",
            run_in_background=False,
        )
    return f"{thinking}Done. The engineer wrote the solution and the reviewer checked it.{END}"


def team_policy(*, bonus: int = 0, delegate: bool = True, workers_think: bool = False) -> Policy:
    """Return a policy that plays each role of a MASS run.

    Args:
        bonus: A number that the orchestrator adds to the score of each
            workspace. Use it for a model that is better.
        delegate: The orchestrator calls sub-agents.
        workers_think: Each turn of a worker starts with reasoning. The turns
            of the orchestrator always do. Use it to play a model that writes
            reasoning in each turn.
    """

    def policy(prompt: str, params: tinker.SamplingParams) -> str:
        if EVALUATOR_SYSTEM[:60] in prompt:
            return judge_policy(prompt)
        if OPTIMIZER_SYSTEM[:60] in prompt:
            return optimizer_policy(prompt)
        if WORKER_SYSTEM[:60] in prompt:
            return worker_policy(prompt, think=workers_think)
        return orchestrator_policy(prompt, params.seed, bonus=bonus, delegate=delegate)

    return policy
