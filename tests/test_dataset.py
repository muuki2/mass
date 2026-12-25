import json

import numpy as np
import pytest
from camel_tinker.rendering import SAMPLED_KEY, renderer_config

from mass.dataset import (
    GROUP_ORCHESTRATOR,
    GROUP_WORKER,
    Window,
    episode_conversations,
    pack_examples,
    render_windows,
    split_windows,
    strip_workflow_transform,
)
from mass.executor import AgentConfig, MultiAgentExecutor
from mass.models import ModelSpec, TinkerModel, resolve_renderer
from mass.prompts import TEACHER_DIRECTIVE
from mass.tasks import Task
from mass.testing import (
    BASE_MODEL,
    MODELS,
    PolicySamplingClient,
    decode,
    fake_model,
    proposal,
    team_policy,
)
from mass.workflow import parse_workflow

TASK = Task("demo", "Build a thing and report the score.")


@pytest.fixture(scope="module")
def episode(tmp_path_factory):
    workflow = parse_workflow(json.dumps(proposal(2, 1)))
    return MultiAgentExecutor().run(
        TASK,
        fake_model(team_policy()),
        tmp_path_factory.mktemp("episode") / "ep",
        workflow=workflow,
        directive=TEACHER_DIRECTIVE,
        seed=1,
    )


def _render(conversations, **kwargs):
    return render_windows(
        conversations, resolve_renderer(BASE_MODEL), base_model=BASE_MODEL, **kwargs
    )


def test_the_orchestrator_learns_from_the_bare_task(episode) -> None:
    conversations = episode_conversations(episode)
    by_agent = {c.agent_id: c for c in conversations}
    assert set(by_agent) == {"orchestrator", "worker-01", "worker-02"}

    orchestrator = by_agent["orchestrator"]
    assert orchestrator.messages[1] == {"role": "user", "content": TASK.prompt}
    assert "Create an agent team" not in json.dumps(orchestrator.messages)
    assert "Execution requirements" not in json.dumps(orchestrator.messages)
    assert orchestrator.metadata["group"] == GROUP_ORCHESTRATOR
    assert orchestrator.metadata["task_id"] == "demo"
    assert orchestrator.metadata["episode_id"] == episode.episode_id

    # The assignments of the workers do not change.
    worker = by_agent["worker-01"]
    assert worker.messages[1]["content"].startswith("Role: Engineer\n\nWrite src/solution.py")
    assert worker.metadata["group"] == GROUP_WORKER
    # Each assistant turn keeps the tokens that the model sampled.
    for conversation in conversations:
        turns = [m for m in conversation.messages if m["role"] == "assistant"]
        assert len(turns) == 3 and all(SAMPLED_KEY in turn for turn in turns)

    kept = episode_conversations(episode, strip_workflow=False)
    first = next(c for c in kept if c.agent_id == "orchestrator").messages[1]["content"]
    assert first == episode.prompt


def test_the_strip_transform_replaces_the_prompt_in_each_user_message() -> None:
    transform = strip_workflow_transform("TASK\n\nWORKFLOW", "TASK")
    messages = [
        {"role": "system", "content": "TASK\n\nWORKFLOW"},
        {"role": "user", "content": "TASK\n\nWORKFLOW"},
        {"role": "assistant", "content": "I read TASK\n\nWORKFLOW"},
        # CAMEL writes this message after it replaced a long history with a summary.
        {"role": "user", "content": "Based on the summary, continue: TASK\n\nWORKFLOW"},
        {"role": "user", "content": "An assignment."},
    ]
    result = transform(messages)
    assert [m["content"] for m in result] == [
        "TASK\n\nWORKFLOW",  # Only user messages change.
        "TASK",
        "I read TASK\n\nWORKFLOW",
        "Based on the summary, continue: TASK",
        "An assignment.",
    ]
    # A bare-prompt episode has nothing to remove.
    same = strip_workflow_transform("TASK", "TASK")
    assert same([{"role": "user", "content": "TASK"}]) == [{"role": "user", "content": "TASK"}]


@pytest.mark.parametrize("base_model", MODELS)
def test_a_summary_of_a_long_context_does_not_keep_the_workflow(
    tmp_path, monkeypatch, base_model
) -> None:
    monkeypatch.chdir(tmp_path)
    # With a small context limit, CAMEL replaces the history of the orchestrator with a
    # summary. The summary call and the continued conversation are recorded too.
    team = team_policy()

    def policy(prompt, params):
        if "summarizes conversations" in prompt:
            return "The engineer wrote the solution." + "<|im_end|>"
        return team(prompt, params)

    workflow = parse_workflow(json.dumps(proposal(2, 1)))
    config = AgentConfig(context_tokens=3000, summarize_threshold=50)
    episode = MultiAgentExecutor(config).run(
        TASK, fake_model(policy, base_model=base_model), tmp_path / "ep", workflow=workflow,
        directive=TEACHER_DIRECTIVE, seed=1,
    )  # fmt: skip
    assert episode.status == "completed"
    # CAMEL writes its summary files in the folder of the episode.
    assert list((episode.directory / "context" / "orchestrator").glob("*.md"))
    assert not (tmp_path / "context_files").exists()
    conversations = episode_conversations(episode)
    orchestrator = [c for c in conversations if c.agent_id == "orchestrator"]
    assert len(orchestrator) > 1  # The summary split the conversation of the orchestrator.
    summaries = [c for c in orchestrator if "summarizes" in c.messages[0]["content"]]
    assert summaries and all(c.metadata["group"] == GROUP_WORKER for c in summaries)
    solving = [c for c in orchestrator if c not in summaries]
    assert solving and all(c.metadata["group"] == GROUP_ORCHESTRATOR for c in solving)
    for conversation in orchestrator:
        for message in conversation.messages:
            if message["role"] == "user":
                assert "Create an agent team" not in message["content"]
                assert "Execution requirements" not in message["content"]
    # The renderer of each model accepts the conversations that follow a summary. They
    # start with the system message, then the summary of the assistant, then the user.
    _, stats = render_windows(conversations, resolve_renderer(base_model), base_model=base_model)
    assert stats.skipped_conversations == 0 and stats.conversations == len(conversations)


QWEN_MARKS = ("<|im_end|>", "<tool_call>", "</think>")
TURN_MARKS = {
    "thinkingmachines/Inkling-2-Mini": (
        "<|content_model_end_sampling|>",
        "<|content_invoke_tool_json|>",
        "<|content_thinking|>",
    )
}
"""One mark for each turn, each tool call and each block of reasoning that a model writes.

``QWEN_MARKS`` has the marks of the Qwen models. ``TURN_MARKS`` has the other models."""


@pytest.mark.parametrize("base_model", MODELS)
def test_each_model_format_gives_training_windows_of_its_sampled_tokens(
    tmp_path, base_model
) -> None:
    # Qwen3, Qwen3.5 and Qwen3.8, Qwen4, and Inkling 2 write reasoning and tool calls in
    # four formats.
    workflow = parse_workflow(json.dumps(proposal(2, 1)))
    model = fake_model(team_policy(), base_model=base_model)
    episode = MultiAgentExecutor().run(
        TASK, model, tmp_path / "ep", workflow=workflow, directive=TEACHER_DIRECTIVE, seed=1
    )
    assert episode.status == "completed" and episode.worker_calls == 2
    assert (tmp_path / "ep" / "workspace" / "results" / "metrics.json").is_file()

    conversations = episode_conversations(episode)
    windows, stats = render_windows(conversations, model.renderer, base_model=base_model)
    assert stats.skipped_conversations == 0 and stats.conversations == 3
    # Each turn is its sampled tokens: no turn is rendered again from its text. The
    # workers saw the recorded prompts, and the orchestrator prompt was rewritten.
    assert (stats.examples, stats.exact_examples, stats.rewritten_prompt_examples) == (9, 6, 3)
    supervised = "".join(decode(w.tokens[w.weights > 0].tolist(), base_model) for w in windows)
    turn, call, _ = TURN_MARKS.get(base_model, QWEN_MARKS)
    assert supervised.count(turn) == 9 and supervised.count(call) == 6
    assert "I follow the plan." in supervised and "Report: wrote src/solution.py" in supervised
    assert "Create an agent team" not in "".join(
        decode(w.tokens.tolist(), base_model) for w in windows
    )


@pytest.mark.parametrize(
    ("base_model", "settings"),
    [
        ("Qwen/Qwen3.5-4B", {"enable_thinking": False}),
        ("Qwen/Qwen3.8-27B", {"support_thinking": False}),
        ("Qwen/Qwen4-35B-A3B", {"support_thinking": False}),
    ],
)
def test_a_renderer_without_reasoning_packs_each_conversation_into_one_window(
    tmp_path, base_model, settings
) -> None:
    # The settings name only what they change. The other settings are the default settings.
    workflow = parse_workflow(json.dumps(proposal(2, 1)))
    model = fake_model(team_policy(), base_model=base_model, renderer=settings)
    assert model.renderer_config == {**renderer_config(resolve_renderer(base_model)), **settings}
    episode = MultiAgentExecutor().run(
        TASK, model, tmp_path / "ep", workflow=workflow, directive=TEACHER_DIRECTIVE, seed=1
    )
    assert episode.status == "completed" and episode.worker_calls == 2
    conversations = episode_conversations(episode)
    _, stats = render_windows(conversations, model.renderer, base_model=base_model)
    assert (stats.examples, stats.exact_examples, stats.rewritten_prompt_examples) == (9, 6, 3)
    # Without reasoning, each turn continues the turn before it. Thus each conversation is
    # one sequence, as in the paper.
    assert stats.windows_by_group == {GROUP_ORCHESTRATOR: 1, GROUP_WORKER: 2}
    assert stats.packing_ratio > 2.5

    # With the default renderer of these models, each turn has reasoning, and the history
    # does not keep it. Thus no turn continues the turn before it.
    default = fake_model(team_policy(), base_model=base_model)
    episode = MultiAgentExecutor().run(
        TASK, default, tmp_path / "ep2", workflow=workflow, directive=TEACHER_DIRECTIVE, seed=1
    )
    _, stats = render_windows(
        episode_conversations(episode), default.renderer, base_model=base_model
    )
    assert stats.windows_by_group[GROUP_ORCHESTRATOR] == 3


def _thinking_episode(tmp_path, base_model, *, send_reasoning, config=None, policy=None):
    """An episode of a model that writes reasoning in each turn of each agent."""
    spec = ModelSpec(model=base_model, send_reasoning=send_reasoning, max_tokens=4096)
    client = PolicySamplingClient(policy or team_policy(workers_think=True), base_model)
    model = TinkerModel(spec, sampling_client=client)
    workflow = parse_workflow(json.dumps(proposal(2, 1)))
    episode = MultiAgentExecutor(config).run(
        TASK, model, tmp_path, workflow=workflow, directive=TEACHER_DIRECTIVE, seed=1
    )
    assert episode.status == "completed"
    return episode, model, client


@pytest.mark.parametrize("base_model", MODELS)
def test_a_conversation_with_reasoning_is_one_window_if_the_reasoning_is_sent_back(
    tmp_path, base_model
) -> None:
    # CAMEL removes the reasoning from the history. Thus no turn continues the turn before it.
    episode, model, plain_client = _thinking_episode(
        tmp_path / "plain", base_model, send_reasoning=False
    )
    plain, plain_stats = render_windows(
        episode_conversations(episode), model.renderer, base_model=base_model
    )
    assert len(plain) == 9 and plain_stats.packing_ratio == 1.0

    # With send_reasoning, the model gets its reasoning back. Then the prompt of a turn
    # starts with the prompt and the sampled tokens of the turn before it.
    episode, model, client = _thinking_episode(tmp_path / "sent", base_model, send_reasoning=True)
    assert episode.worker_calls == 2
    assert any("This is step 1 of my assignment." in prompt for prompt in client.prompts)
    assert not any("This is step 1 of my assignment." in p for p in plain_client.prompts)
    conversations = episode_conversations(episode)
    windows, stats = render_windows(conversations, model.renderer, base_model=base_model)
    assert stats.skipped_conversations == 0
    # The workers train on the prompts of the records. The orchestrator prompt was rewritten.
    assert (stats.examples, stats.exact_examples, stats.rewritten_prompt_examples) == (9, 6, 3)
    assert stats.windows_by_group == {GROUP_ORCHESTRATOR: 1, GROUP_WORKER: 2}
    assert stats.packing_ratio > 2.5
    assert stats.supervised_tokens == plain_stats.supervised_tokens
    for window in windows:
        text = decode(window.tokens.tolist(), base_model)
        supervised = decode(window.tokens[window.weights > 0].tolist(), base_model)
        # A window has the three turns of its conversation, each with its reasoning.
        turn, _, reasoning = TURN_MARKS.get(base_model, QWEN_MARKS)
        assert supervised.count(turn) == 3 and supervised.count(reasoning) == 3
        assert "Create an agent team" not in text
    # The model sees more prompt tokens: the reasoning of the earlier turns.
    assert sum(len(p) for p in client.prompts) > sum(len(p) for p in plain_client.prompts)


@pytest.mark.parametrize("base_model", ["Qwen/Qwen3-8B", "Qwen/Qwen3.8-27B"])
def test_the_context_limit_counts_the_reasoning_that_is_sent_back(tmp_path, base_model) -> None:
    team = team_policy(workers_think=True)

    def policy(prompt, params):
        if "summarizes conversations" in prompt:
            return "The engineer wrote the solution." + "<|im_end|>"
        return team(prompt, params)

    config = AgentConfig(context_tokens=3000, summarize_threshold=50)
    episode, model, _ = _thinking_episode(
        tmp_path, base_model, send_reasoning=True, config=config, policy=policy
    )
    # CAMEL made a summary, and the conversations after it are training data too.
    assert list((episode.directory / "context" / "orchestrator").glob("*.md"))
    conversations = episode_conversations(episode)
    _, stats = render_windows(conversations, model.renderer, base_model=base_model)
    assert stats.skipped_conversations == 0 and stats.conversations == len(conversations)
    # Each worker turn is the prompt that the model got, with the reasoning in it.
    workers = [c for c in conversations if c.agent_id.startswith("worker-")]
    _, worker_stats = render_windows(workers, model.renderer, base_model=base_model)
    assert workers and worker_stats.exact_examples == worker_stats.examples
    assert worker_stats.windows == len(workers)


def test_windows_carry_loss_only_on_sampled_assistant_tokens(episode) -> None:
    conversations = episode_conversations(episode)
    windows, stats = _render(conversations)
    assert stats.conversations == 3 and stats.examples == 9
    # The workers saw the prompts of the records. The orchestrator prompt was rewritten.
    assert stats.exact_examples == 6 and stats.rewritten_prompt_examples == 3
    assert stats.windows == len(windows)
    assert stats.supervised_tokens == sum(w.supervised for w in windows)
    assert stats.tokens == sum(w.input_tokens for w in windows)

    worker = next(w for w in windows if w.group == GROUP_WORKER)
    assert worker.exact is True and not worker.truncated
    text = decode(worker.tokens.tolist())
    supervised = decode(worker.tokens[worker.weights > 0].tolist())
    # Three assistant turns are in one window, and only they have loss.
    assert supervised.count("<|im_end|>") == 3
    assert supervised.count("<tool_call>") == 2
    assert "Report: wrote src/solution.py" in supervised
    assert "You are a sub-agent" in text and "You are a sub-agent" not in supervised
    assert "<tool_response>" in text and "<tool_response>" not in supervised

    orchestrator = [w for w in windows if w.group == GROUP_ORCHESTRATOR]
    assert all(w.exact is False for w in orchestrator)
    assert all("Create an agent team" not in decode(w.tokens.tolist()) for w in orchestrator)


def test_exact_packing_saves_tokens_and_keeps_each_supervised_token(episode) -> None:
    conversations = episode_conversations(episode)
    packed, packed_stats = _render(conversations)
    unpacked, unpacked_stats = _render(conversations, pack=False)
    assert len(unpacked) == 9 and unpacked_stats.packing_ratio == 1.0
    assert len(packed) < len(unpacked)
    assert packed_stats.tokens < unpacked_stats.tokens
    assert packed_stats.packing_ratio > 1.3
    assert packed_stats.supervised_tokens == unpacked_stats.supervised_tokens
    # A turn with reasoning is not packed: the history has no reasoning, so the tokens differ.
    assert packed_stats.windows_by_group == {GROUP_ORCHESTRATOR: 3, GROUP_WORKER: 2}

    # The packed window gives each supervised token the same context as its own example.
    worker_examples = [w for w in unpacked if w.episode_id and w.group == GROUP_WORKER][:3]
    window = next(w for w in packed if w.group == GROUP_WORKER)
    for example in worker_examples:
        assert np.array_equal(window.tokens[: example.length], example.tokens)
        targets = np.flatnonzero(example.weights > 0)
        assert (window.weights[targets] > 0).all()


def _array(values) -> np.ndarray:
    return np.asarray(values, dtype=np.int32)


def test_pack_examples_joins_only_true_continuations() -> None:
    a = (_array([1, 2, 3, 4]), np.array([0, 0, 1, 1], dtype=np.float32), True)
    b = (_array([1, 2, 3, 4, 5, 6, 7]), np.array([0, 0, 0, 0, 0, 1, 1], dtype=np.float32), True)
    c = (_array([1, 2, 9, 4, 5, 6, 7, 8]), np.array([0] * 7 + [1], dtype=np.float32), None)
    packed = pack_examples([a, b, c])
    assert len(packed) == 2
    tokens, weights, exact = packed[0]
    assert tokens.tolist() == [1, 2, 3, 4, 5, 6, 7]
    assert weights.tolist() == [0, 0, 1, 1, 0, 1, 1]
    assert exact is True
    assert packed[1][0].tolist() == c[0].tolist() and packed[1][2] is None
    # Equal tokens are not a continuation, and exactness is the weakest of the parts.
    same = pack_examples([a, a])
    assert len(same) == 2
    mixed = pack_examples([(a[0], a[1], False), b])
    assert len(mixed) == 1 and mixed[0][2] is False


def test_a_short_sequence_is_one_window() -> None:
    tokens, weights = _array(range(10)), np.ones(10, dtype=np.float32)
    assert split_windows(tokens, weights, 10, 4) == [(tokens, weights, False)]


def test_a_long_sequence_becomes_windows_with_masked_context() -> None:
    tokens = _array(range(100))
    weights = np.zeros(100, dtype=np.float32)
    weights[[10, 11, 45, 46, 47, 90]] = 1
    windows = split_windows(tokens, weights, max_window_tokens=40, context_tokens=8)
    assert [(w[0][0], w[0][-1], w[2]) for w in windows] == [
        (0, 39, False),  # The first window starts at the start of the sequence.
        (37, 76, True),  # Eight tokens of context before token 45.
        (82, 99, True),
    ]
    assert all(w[0].size <= 40 for w in windows)
    # Each supervised token has loss in exactly one window.
    counted = [int(t) for w in windows for t in w[0][w[1] > 0]]
    assert sorted(counted) == [10, 11, 45, 46, 47, 90]


def test_a_loss_span_that_crosses_a_window_end_is_not_counted_two_times() -> None:
    tokens = _array(range(60))
    weights = np.zeros(60, dtype=np.float32)
    weights[20:50] = 1
    windows = split_windows(tokens, weights, max_window_tokens=32, context_tokens=6)
    assert [(int(w[0][0]), int(w[0][-1])) for w in windows] == [(0, 31), (26, 57)]
    second = windows[1]
    assert second[1][:6].sum() == 0  # Tokens 26 to 31 had loss in the first window.
    counted = [int(t) for w in windows for t in w[0][w[1] > 0]]
    assert counted == list(range(20, 50))


def test_a_sequence_with_a_late_first_target_does_not_start_at_zero() -> None:
    tokens = _array(range(100))
    weights = np.zeros(100, dtype=np.float32)
    weights[95:] = 1
    (window,) = split_windows(tokens, weights, max_window_tokens=30, context_tokens=10)
    assert (int(window[0][0]), int(window[0][-1]), window[2]) == (85, 99, True)


def test_split_windows_refuses_invalid_limits() -> None:
    tokens, weights = _array(range(10)), np.ones(10, dtype=np.float32)
    with pytest.raises(ValueError):
        split_windows(tokens, weights, 1, 0)
    with pytest.raises(ValueError):
        split_windows(tokens, weights, 8, 8)


def test_render_windows_applies_the_window_limit(episode) -> None:
    conversations = episode_conversations(episode)
    full, full_stats = _render(conversations)
    limit = max(w.length for w in full) // 2
    cut, cut_stats = _render(conversations, max_window_tokens=limit, context_tokens=limit // 4)
    assert all(w.length <= limit for w in cut)
    assert cut_stats.truncated_windows > 0
    assert any(w.truncated for w in cut)
    # The first token of a window has no prediction. A span that starts a window loses it.
    assert 0 <= full_stats.supervised_tokens - cut_stats.supervised_tokens <= len(cut)


def test_a_window_gives_a_datum_with_the_mean_loss(episode) -> None:
    windows, _ = _render(episode_conversations(episode))
    window = windows[0]
    datum = window.datum()
    targets = datum.loss_fn_inputs["target_tokens"].data
    weights = datum.loss_fn_inputs["weights"].data
    assert datum.model_input.to_ints() == window.tokens[:-1].tolist()
    assert datum.model_input.length == window.input_tokens
    assert list(targets) == window.tokens[1:].tolist()
    assert sum(weights) == pytest.approx(1.0)
    assert sum(1 for w in weights if w > 0) == window.supervised


def test_a_window_counts_its_supervised_targets() -> None:
    window = Window(_array([5, 6, 7, 8]), np.array([1, 0, 1, 1], dtype=np.float32))
    assert window.length == 4
    assert window.input_tokens == 3  # The last token is a target only.
    assert window.supervised == 2  # The first token has no prediction.
