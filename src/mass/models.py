"""The models of MASS: one Tinker model for many agents, and a limit on sampled tokens.

:class:`TinkerModel` gives CAMEL backends for one Tinker base model or one
Tinker checkpoint. All its backends use the same Tinker sampling client and
the same renderer. Thus the model loads one time, and each agent of each
episode can have its own agent ID in the records.

:class:`SamplingBudget` is a hard limit on the tokens that a run samples from
Tinker. Tinker charges for each token.
"""

from __future__ import annotations

import json
import logging
import threading
from collections.abc import Generator, Mapping
from dataclasses import dataclass, field
from typing import Any, Protocol

from camel.models import BaseModelBackend, ModelFactory
from camel_tinker import TrajectoryRecorder, create_tinker_model
from camel_tinker.rendering import Renderer, RendererConfig, load_renderer, renderer_config

__all__ = [
    "BackendFactory",
    "CamelModel",
    "ModelSpec",
    "SamplingBudget",
    "SamplingBudgetExceeded",
    "TinkerModel",
    "complete",
    "resolve_renderer",
]


logger = logging.getLogger(__name__)

CONTEXT_RESERVE_TOKENS = 2048
"""The part of the context length that stays free for the tool definitions and the template."""


def resolve_renderer(
    base_model: str, settings: Renderer | Mapping[str, Any] | None = None
) -> Renderer:
    """Return the renderer of a base model, with the settings that you give.

    The renderers come from the ``tml-renderers`` package. A renderer contains
    its tokenizer. Thus this function needs no download and no Tinker key.

    Args:
        base_model: A Tinker base model name, for example ``"Qwen/Qwen3.5-4B"``.
        settings: One of these:

            * ``None``: the function returns the default renderer of the model.
            * A mapping of renderer settings, for example
              ``{"enable_thinking": False}``. The settings that you do not give
              come from the default renderer of the model. Thus a configuration
              file names only the settings that it changes. A complete renderer
              config, as ``renderer.to_config()`` gives it, is also correct.
            * A renderer: the function returns it without a change.

    Raises:
        ValueError: If the model has no default renderer and the settings are
            not a complete renderer config, or if a setting is not correct.
        TypeError: If ``settings`` is a renderer name. mass 0.1 used names.
    """
    if not isinstance(settings, Mapping):
        return load_renderer(base_model, settings)
    try:
        default = renderer_config(load_renderer(base_model))
    except ValueError:
        default = {}
    same_class = settings.get("renderer", default.get("renderer")) == default.get("renderer")
    merged = {**default, **settings} if same_class else dict(settings)
    try:
        return load_renderer(base_model, merged)
    except ValueError as exc:
        hint = (
            f"the default renderer of the model has the settings {default}"
            if default
            else "the model has no default renderer, so give a complete renderer config"
        )
        raise ValueError(
            f"the renderer settings {dict(settings)} are not correct for {base_model}: {exc}; "
            f"{hint}"
        ) from exc


class SamplingBudgetExceeded(RuntimeError):
    """A sampling request would start after the run used its sampling budget."""


class SamplingBudget:
    """A hard limit on the tokens that a run sends to and gets from Tinker sampling.

    The count is prompt tokens plus sampled tokens, which are the two parts of
    the Tinker sampling price. A request does not start when the run is at the
    limit. A request that is in progress completes. Thus the run can exceed
    the limit by the requests that are in progress.

    Args:
        max_tokens: The limit. ``None`` gives a counter without a limit.
        prompt_tokens: The prompt tokens that an earlier part of the run used.
        completion_tokens: The sampled tokens that an earlier part of the run
            used.
        requests: The number of requests of an earlier part of the run.
    """

    def __init__(
        self,
        max_tokens: int | None = None,
        *,
        prompt_tokens: int = 0,
        completion_tokens: int = 0,
        requests: int = 0,
    ) -> None:
        if max_tokens is not None and max_tokens <= 0:
            raise ValueError(f"max_tokens must be positive, got {max_tokens}")
        self.max_tokens = max_tokens
        self._prompt = prompt_tokens
        self._completion = completion_tokens
        self._requests = requests
        self._lock = threading.Lock()

    @property
    def used(self) -> int:
        """The tokens that the run used: prompt tokens plus sampled tokens."""
        with self._lock:
            return self._prompt + self._completion

    @property
    def exhausted(self) -> bool:
        """``True`` if the run is at its limit."""
        return self.max_tokens is not None and self.used >= self.max_tokens

    def reserve(self, prompt_tokens: int) -> None:
        """Count the prompt of a request that starts now.

        Raises:
            SamplingBudgetExceeded: If the run is at its limit. The request
                must not start.
        """
        with self._lock:
            used = self._prompt + self._completion
            if self.max_tokens is not None and used + prompt_tokens > self.max_tokens:
                raise SamplingBudgetExceeded(
                    f"the run used {used} sampling tokens; a request of {prompt_tokens} prompt "
                    f"tokens would exceed the limit of {self.max_tokens}"
                )
            self._prompt += prompt_tokens
            self._requests += 1

    def add_completion(self, tokens: int) -> None:
        """Count the sampled tokens of a request that completed."""
        with self._lock:
            self._completion += tokens

    def snapshot(self) -> dict[str, int | None]:
        """Return the counts as a dict."""
        with self._lock:
            return {
                "max_tokens": self.max_tokens,
                "prompt_tokens": self._prompt,
                "completion_tokens": self._completion,
                "requests": self._requests,
            }


class _MeteredFuture:
    """The future of a sampling request. It counts the sampled tokens one time."""

    def __init__(self, future: Any, budget: SamplingBudget) -> None:
        self._future = future
        self._budget = budget
        self._counted = False
        self._lock = threading.Lock()

    def _count(self, response: Any) -> Any:
        with self._lock:
            if not self._counted:
                self._counted = True
                tokens = sum(len(sequence.tokens) for sequence in response.sequences)
                self._budget.add_completion(tokens)
        return response

    def result(self, timeout: float | None = None) -> Any:
        """Wait for the response and count its tokens."""
        if timeout is None:
            return self._count(self._future.result())
        return self._count(self._future.result(timeout=timeout))

    def __await__(self) -> Generator[Any, None, Any]:
        response = yield from self._future.__await__()
        return self._count(response)


class _MeteredSamplingClient:
    """A sampling client that applies a :class:`SamplingBudget` to each request."""

    def __init__(self, inner: Any, budget: SamplingBudget) -> None:
        self._inner = inner
        self._budget = budget

    def sample(self, prompt: Any, num_samples: int, sampling_params: Any, **kwargs: Any) -> Any:
        """Start a request, if the budget permits it."""
        self._budget.reserve(int(prompt.length) * max(1, int(num_samples)))
        future = self._inner.sample(
            prompt=prompt, num_samples=num_samples, sampling_params=sampling_params, **kwargs
        )
        return _MeteredFuture(future, self._budget)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)


class BackendFactory(Protocol):
    """An object that gives CAMEL backends for one model."""

    @property
    def name(self) -> str:
        """The name of the model in logs and in the judgment cache."""
        ...

    def backend(
        self,
        *,
        agent_id: str | None = None,
        recorder: TrajectoryRecorder | None = None,
        seed: int | None = None,
    ) -> BaseModelBackend:
        """Return a backend. With a recorder, it records the calls with ``agent_id``."""
        ...


@dataclass(frozen=True)
class ModelSpec:
    """The data that names a model and its sampling settings.

    Attributes:
        model: A Tinker base model name or a ``tinker://`` sampler checkpoint.
            For another platform, the model name of that platform.
        base_model: The base model of a checkpoint. A base model name does not
            need it.
        renderer: The settings of the renderer, for example
            ``{"enable_thinking": False}``. The default is the default
            renderer of the base model. The settings that you do not give come
            from that renderer (see :func:`resolve_renderer`). Sampling and
            training use the same renderer.
        platform: ``"tinker"``, or the name of a CAMEL model platform, for
            example ``"openai"`` or ``"anthropic"``. Use the other platforms
            only for the external judges and for ablations of the model roles.
        state_path: The Tinker training state of a checkpoint. The next cycle
            continues its training from this path.
        temperature: The sampling temperature.
        top_p: The nucleus sampling limit.
        top_k: The top-k limit. ``None`` sets no limit.
        max_tokens: The largest length of one completion.
        timeout: The time in seconds to wait for one response.
        params: Request settings for a model of another platform, as CAMEL
            takes them in ``model_config_dict``. A Tinker model does not use
            them. A model of another platform gets only these settings: the
            sampling settings above are for Tinker, and some platforms refuse
            them.
        send_seed: Send the sampling seed to a model of another platform. Set
            it only for a platform that has a ``seed`` setting. Without it, the
            seeds of a judge give repeated samples that are not fixed.
        send_reasoning: Send the reasoning of the earlier turns of an agent back
            to the model. CAMEL removes the reasoning from the history of an
            agent. With ``True``, camel-tinker puts it back, and the renderer
            decides which reasoning stays in the prompt. Then the prompt of a
            turn continues the tokens that the model sampled in the turn before
            it, and a conversation with reasoning trains as one sequence (see
            :mod:`mass.dataset`). The prompts of the sampling are longer. It
            applies to a Tinker model only.
    """

    model: str
    base_model: str | None = None
    renderer: Mapping[str, Any] | None = None
    platform: str = "tinker"
    state_path: str | None = None
    temperature: float = 0.6
    top_p: float = 0.95
    top_k: int | None = 20
    max_tokens: int = 8192
    timeout: float | None = None
    params: Mapping[str, Any] = field(default_factory=dict)
    send_seed: bool = False
    send_reasoning: bool = False

    def to_dict(self) -> dict[str, Any]:
        """Return a dict that you can write as JSON."""
        renderer = None if self.renderer is None else dict(self.renderer)
        return {**self.__dict__, "params": dict(self.params), "renderer": renderer}

    @property
    def key(self) -> str:
        """A text that is equal for two specs with equal settings."""
        return json.dumps(self.to_dict(), sort_keys=True, default=str)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any] | str) -> ModelSpec:
        """Make a spec from a dict, or from a model name."""
        if isinstance(data, str):
            return cls(model=data)
        if "renderer_name" in data:
            raise ValueError(
                "the model setting renderer_name is from mass 0.1, which used renderer names; "
                "give the settings of the renderer as renderer, for example "
                "renderer: {enable_thinking: false}"
            )
        known = {key: value for key, value in data.items() if key in cls.__dataclass_fields__}
        unknown = sorted(set(data) - set(known))
        if unknown:
            raise ValueError(f"unknown model settings: {', '.join(unknown)}")
        renderer = known.get("renderer")
        if renderer is not None and not isinstance(renderer, Mapping):
            raise ValueError(
                f"the model setting renderer must be a mapping of renderer settings, not "
                f"{renderer!r}; for example renderer: {{enable_thinking: false}}"
            )
        return cls(**known)


@dataclass
class TinkerModel:
    """One Tinker model that gives a CAMEL backend to each agent.

    The first backend makes the renderer and the Tinker sampling client. All
    later backends use them again. camel-tinker makes the backends with its
    native transport. Thus the records contain the sampled token IDs and a
    fingerprint of each prompt.

    Args:
        spec: The model and its sampling settings.
        budget: A limit on the sampled tokens. All backends count against it.
        service_client: A Tinker service client to use.
        sampling_client: A sampling client to use, so that the model makes none.
    """

    spec: ModelSpec
    budget: SamplingBudget | None = None
    service_client: Any = None
    sampling_client: Any = None
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)
    _ready: bool = field(default=False, repr=False)
    _base_model: str = field(default="", repr=False)
    _renderer: Renderer | None = field(default=None, repr=False)
    _context_known: bool = field(default=False, repr=False)
    _context_tokens: int | None = field(default=None, repr=False)

    @property
    def name(self) -> str:
        """The model name or the checkpoint path."""
        return self.spec.model

    def _ensure(self) -> None:
        with self._lock:
            if self._ready:
                return
            checkpoint = self.spec.model.startswith("tinker://")
            base_model = self.spec.base_model or (None if checkpoint else self.spec.model)
            # Made before the sampling client if possible. Thus a model without a
            # renderer stops the run before it uses Tinker.
            if base_model is not None:
                self._renderer = resolve_renderer(base_model, self.spec.renderer)
            if self.sampling_client is None:
                import tinker

                service = self.service_client or tinker.ServiceClient()
                self.service_client = service
                future = (
                    service.create_sampling_client(model_path=self.spec.model)
                    if checkpoint
                    else service.create_sampling_client(base_model=self.spec.model)
                )
                self.sampling_client = future.result()
            if base_model is None:
                base_model = str(self.sampling_client.get_base_model())
                self._renderer = resolve_renderer(base_model, self.spec.renderer)
            self._base_model = base_model
            if self.budget is not None:
                self.sampling_client = _MeteredSamplingClient(self.sampling_client, self.budget)
            self._ready = True

    @property
    def base_model(self) -> str:
        """The base model. For a checkpoint without ``spec.base_model``, Tinker gives it."""
        self._ensure()
        return self._base_model

    @property
    def renderer(self) -> Renderer:
        """The renderer that the backends use."""
        self._ensure()
        assert self._renderer is not None
        return self._renderer

    @property
    def renderer_config(self) -> RendererConfig:
        """The complete settings of the renderer. Give them to the fine-tuning."""
        return renderer_config(self.renderer)

    @property
    def context_tokens(self) -> int | None:
        """The largest context of an agent, from the context length that Tinker reports.

        The value is the context length of the base model, minus the largest
        completion, minus :data:`CONTEXT_RESERVE_TOKENS`. It is ``None`` if the
        model has no service client, or if Tinker does not list the model. The
        executor uses the value if ``agent.context_tokens`` is not set.
        """
        self._ensure()
        with self._lock:
            if not self._context_known:
                self._context_known = True
                self._context_tokens = self._lookup_context()
            return self._context_tokens

    def _lookup_context(self) -> int | None:
        if self.service_client is None:
            return None
        try:
            capabilities = self.service_client.get_server_capabilities()
            if hasattr(capabilities, "result"):
                capabilities = capabilities.result()
            lengths = {
                model.model_name: model.max_context_length
                for model in capabilities.supported_models
            }
        except Exception as exc:
            logger.warning("could not get the context length of %s: %s", self._base_model, exc)
            return None
        length = lengths.get(self._base_model)
        if not length:
            return None
        available = int(length) - self.spec.max_tokens - CONTEXT_RESERVE_TOKENS
        if available <= 0:
            logger.warning(
                "max_tokens=%d leaves no room in the context of %s (%d tokens)",
                self.spec.max_tokens,
                self._base_model,
                length,
            )
            return None
        return available

    def backend(
        self,
        *,
        agent_id: str | None = None,
        recorder: TrajectoryRecorder | None = None,
        seed: int | None = None,
    ) -> BaseModelBackend:
        """Return a CAMEL backend for one agent.

        Args:
            agent_id: The fixed agent ID of the recorded calls.
            recorder: The recorder of the episode.
            seed: The sampling seed of each request of this backend.
        """
        self._ensure()
        config: dict[str, Any] = {
            "temperature": self.spec.temperature,
            "top_p": self.spec.top_p,
            "max_tokens": self.spec.max_tokens,
        }
        if self.spec.top_k is not None:
            config["top_k"] = self.spec.top_k
        if seed is not None:
            config["seed"] = seed
        return create_tinker_model(
            self.spec.model,
            base_model=self._base_model,
            renderer=self._renderer,
            send_reasoning=self.spec.send_reasoning,
            sampling_client=self.sampling_client,
            model_config_dict=config,
            recorder=recorder,
            agent_id=agent_id,
            timeout=self.spec.timeout,
        )


@dataclass
class CamelModel:
    """A model of another CAMEL platform, for example an external judge.

    The API key comes from the environment variable of the platform, as CAMEL
    documents it. This class does not record calls and has no token budget.
    Each request has only the settings of ``spec.params``.

    Args:
        spec: The platform, the model name and the sampling settings.
    """

    spec: ModelSpec

    @property
    def name(self) -> str:
        """The platform and the model name."""
        return f"{self.spec.platform}:{self.spec.model}"

    def backend(
        self,
        *,
        agent_id: str | None = None,
        recorder: TrajectoryRecorder | None = None,
        seed: int | None = None,
    ) -> BaseModelBackend:
        """Return a CAMEL backend. ``agent_id`` and ``recorder`` have no effect."""
        config: dict[str, Any] = dict(self.spec.params)
        if seed is not None and self.spec.send_seed:
            config["seed"] = seed
        backend: BaseModelBackend = ModelFactory.create(
            model_platform=self.spec.platform,
            model_type=self.spec.model,
            model_config_dict=config,
            timeout=self.spec.timeout,
        )
        return backend


def complete(backend: BaseModelBackend, system: str, user: str) -> str:
    """Send one system message and one user message, and return the text of the response.

    The text has no reasoning: the native transport of camel-tinker puts the
    reasoning in a different field.
    """
    response: Any = backend.run(
        [{"role": "system", "content": system}, {"role": "user", "content": user}]
    )
    content = response.choices[0].message.content
    return content if isinstance(content, str) else ""
