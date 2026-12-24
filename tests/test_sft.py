import itertools
import json
import math
from collections import Counter

import numpy as np
import pytest
from camel_tinker import TokenBudgetExceeded

from mass.dataset import GROUP_ORCHESTRATOR, GROUP_WORKER, Window, episode_conversations
from mass.executor import MultiAgentExecutor
from mass.prompts import TEACHER_DIRECTIVE
from mass.sft import SFTConfig, default_learning_rate, draw_schedule, learning_rate_at, train_sft
from mass.tasks import Task
from mass.testing import (
    BASE_MODEL,
    RENDERER_NAME,
    FakeServiceClient,
    fake_model,
    fake_renderer,
    proposal,
    team_policy,
)
from mass.workflow import parse_workflow


@pytest.fixture(scope="module")
def conversations(tmp_path_factory):
    """Teacher conversations of two tasks: three training episodes and one for validation."""
    root = tmp_path_factory.mktemp("teachers")
    workflow = parse_workflow(json.dumps(proposal(2, 1)))
    model = fake_model(team_policy())
    executor = MultiAgentExecutor()
    train, validation = [], []
    for task_id, seeds in (("alpha", (0, 1, 2)), ("beta", (3, 4))):
        task = Task(task_id, f"Build the {task_id} thing.")
        for seed in seeds:
            episode = executor.run(
                task, model, root / f"{task_id}-{seed}", workflow=workflow,
                directive=TEACHER_DIRECTIVE, seed=seed,
            )  # fmt: skip
            (validation if seed == 2 else train).extend(episode_conversations(episode))
    return train, validation


def _config(**overrides) -> SFTConfig:
    settings = {
        "base_model": BASE_MODEL,
        "renderer_name": RENDERER_NAME,
        "max_train_tokens": 10_000_000,
        "learning_rate": 3e-5,
        "steps": 12,
        "eval_every": 4,
        "checkpoint_ttl_seconds": 3600,
    }
    return SFTConfig(**{**settings, **overrides})


def _train(conversations, service=None, **overrides):
    train, validation = conversations
    return train_sft(
        train,
        validation,
        _config(**overrides),
        service_client=service or FakeServiceClient(),
        renderer=fake_renderer(),
    )


def test_the_learning_rate_warms_up_and_follows_a_cosine_to_ten_percent() -> None:
    peak, total = 3e-5, 105
    rates = [learning_rate_at(step, total, peak, 5, 0.1) for step in range(total)]
    assert rates[:5] == pytest.approx([peak * k / 6 for k in range(1, 6)])
    assert rates[5] == pytest.approx(peak)
    assert rates[-1] == pytest.approx(0.1 * peak)
    assert all(a >= b for a, b in itertools.pairwise(rates[5:]))
    middle = learning_rate_at(5 + 49, total, peak, 5, 0.1)
    assert middle == pytest.approx(peak * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * 49 / 99))))
    # A run of one step uses the highest rate.
    assert learning_rate_at(0, 1, peak, 5, 0.1) == pytest.approx(peak)
    # A short run keeps half of its steps for the decrease, and ends at 10% too.
    short = [learning_rate_at(step, 6, peak, 5, 0.1) for step in range(6)]
    assert short[2] == pytest.approx(peak) and short[-1] == pytest.approx(0.1 * peak)
    assert short[0] < short[1] < short[2] > short[3] > short[4] > short[5]


def _window(task_id: str, group: str, length: int = 4) -> Window:
    return Window(
        np.arange(length, dtype=np.int32), np.ones(length, dtype=np.float32), task_id, group
    )


def test_the_sampler_is_uniform_over_tasks_and_weights_the_groups() -> None:
    # Task "a" has many windows and task "b" has few. Each task has many more worker windows.
    windows = (
        [_window("a", GROUP_ORCHESTRATOR)] * 2
        + [_window("a", GROUP_WORKER)] * 40
        + [_window("b", GROUP_ORCHESTRATOR)]
        + [_window("b", GROUP_WORKER)] * 3
    )
    schedule = draw_schedule(
        windows, steps=4000, windows_per_step=3, orchestrator_fraction=1 / 3, seed=0
    )
    assert len(schedule) == 4000 and all(len(batch) == 3 for batch in schedule)
    draws = [windows[i] for batch in schedule for i in batch]
    tasks = Counter(w.task_id for w in draws)
    groups = Counter(w.group for w in draws)
    assert tasks["a"] / len(draws) == pytest.approx(0.5, abs=0.02)
    assert groups[GROUP_ORCHESTRATOR] / len(draws) == pytest.approx(1 / 3, abs=0.02)
    assert draw_schedule(windows, 5, 3, 1 / 3, seed=0) == schedule[:5]
    assert draw_schedule(windows, 5, 3, 1 / 3, seed=1) != schedule[:5]


def test_a_task_with_one_group_uses_that_group() -> None:
    windows = [_window("a", GROUP_WORKER)] * 3
    schedule = draw_schedule(windows, 10, 2, orchestrator_fraction=1.0, seed=0)
    assert {i for batch in schedule for i in batch} <= {0, 1, 2}
    with pytest.raises(ValueError):
        draw_schedule([], 1, 1, 0.5, 0)


def test_a_dry_run_gives_the_exact_cost_and_calls_nothing(conversations) -> None:
    train, validation = conversations
    service = FakeServiceClient()
    result = train_sft(
        train, validation, _config(), dry_run=True, service_client=service, renderer=fake_renderer()
    )
    plan = result.plan
    assert result.dry_run and result.sampler_path is None and not service.training_clients
    assert plan.steps == 12 and plan.windows_per_step == 3
    assert plan.train.conversations == 12 and plan.validation.conversations == 3
    assert plan.train.windows_by_group == {GROUP_ORCHESTRATOR: 12, GROUP_WORKER: 8}
    # Validation before training, after steps 4, 8 and 12.
    assert plan.evaluations == 4
    assert plan.planned_tokens == plan.train_tokens + 4 * plan.validation_tokens
    assert plan.within_budget
    assert "12 steps x 3 windows" in plan.summary()
    assert result.to_dict()["plan"]["summary"] == plan.summary()
    assert json.dumps(result.to_dict())


def test_training_uses_exactly_the_planned_tokens(conversations) -> None:
    service = FakeServiceClient()
    result = _train(conversations, service)
    (client,) = service.training_clients
    assert (client.base_model, client.rank, client.loaded_from) == (BASE_MODEL, 64, None)
    assert result.tokens_used == result.plan.planned_tokens
    assert len(client.forward_backward_calls) == len(client.optim_calls) == 12
    assert all(len(batch) == 3 for batch in client.forward_backward_calls)
    # The plan counts the tokens of the model inputs, which is the number that Tinker gets.
    sent = sum(d.model_input.length for batch in client.forward_backward_calls for d in batch)
    assert sent == result.plan.train_tokens
    validated = sum(d.model_input.length for batch in client.forward_calls for d in batch)
    assert validated == result.plan.evaluations * result.plan.validation_tokens
    assert sent + validated == result.tokens_used
    # The optimizer follows the schedule of the paper.
    rates = [params.learning_rate for params in client.optim_calls]
    assert rates == pytest.approx([learning_rate_at(s, 12, 3e-5, 5, 0.1) for s in range(12)])
    assert all((p.beta1, p.beta2) == (0.9, 0.95) for p in client.optim_calls)
    assert [m["step"] for m in result.metrics] == list(range(12))
    assert (
        sum(m["supervised_tokens"] for m in result.metrics)
        == result.plan.scheduled_supervised_tokens
    )


def test_the_result_is_the_checkpoint_with_the_lowest_validation_loss(conversations) -> None:
    # The loss is lowest after 8 steps and higher at the end: the model overfits.
    losses = {0: 2.0, 4: 1.0, 8: 0.5, 12: 0.9}
    service = FakeServiceClient(validation_loss=lambda steps: losses[steps])
    seen = []
    train, validation = conversations
    result = train_sft(
        train, validation, _config(), service_client=service, renderer=fake_renderer(),
        on_checkpoint=seen.append,
    )  # fmt: skip
    assert [v["validation_nll"] for v in result.validation] == pytest.approx([2.0, 1.0, 0.5, 0.9])
    assert [c["step"] for c in result.checkpoints] == [4, 8, 12]
    assert seen == result.checkpoints
    assert result.selected_step == 8
    assert result.sampler_path == "tinker://fake-run/sampler_weights/mass-step00008"
    assert result.state_path == "tinker://fake-run/weights/mass-step00008"
    (client,) = service.training_clients
    assert client.saved == [(f"mass-step{step:05d}", 3600) for step in (4, 8, 12)]
    assert client.saved_states == client.saved
    # The processed supervision counts only the steps before the selected checkpoint.
    assert result.processed_supervised_tokens == sum(
        m["supervised_tokens"] for m in result.metrics[:8]
    )
    assert result.processed_supervised_tokens < result.plan.scheduled_supervised_tokens


def test_without_validation_data_the_result_is_the_last_checkpoint(conversations) -> None:
    train, _ = conversations
    service = FakeServiceClient()
    result = train_sft(
        train, [], _config(save_state=False), service_client=service, renderer=fake_renderer()
    )
    assert result.plan.evaluations == 0 and result.validation == []
    assert not service.training_clients[0].forward_calls
    assert result.selected_step == 12 and result.state_path is None
    assert result.sampler_path.endswith("mass-step00012")


def test_the_token_limit_stops_the_run_before_a_call_to_tinker(conversations) -> None:
    service = FakeServiceClient()
    with pytest.raises(TokenBudgetExceeded, match="over the limit of 1000"):
        _train(conversations, service, max_train_tokens=1000)
    assert not service.training_clients


def test_the_epochs_give_the_number_of_draws(conversations) -> None:
    train, validation = conversations
    result = train_sft(
        train, validation, _config(steps=None, epochs=2.0), dry_run=True, renderer=fake_renderer()
    )
    assert result.plan.steps == math.ceil(2.0 * result.plan.train.windows / 3)


def test_a_run_continues_from_the_state_of_an_earlier_run(conversations) -> None:
    service = FakeServiceClient()
    first = _train(conversations, service)
    second = _train(
        conversations, service, resume_from=first.state_path, checkpoint_prefix="second"
    )
    client = service.training_clients[1]
    assert client.loaded_from == first.state_path
    assert second.plan.resume_from == first.state_path
    assert "Continues from" in second.plan.summary()
    assert second.sampler_path.startswith("tinker://fake-run/sampler_weights/second-step")


def test_a_checkpoint_of_a_different_base_model_is_refused(conversations) -> None:
    service = FakeServiceClient()
    first = _train(conversations, service)
    service.states[first.state_path].base_model = "other/model"
    with pytest.raises(ValueError, match="is a checkpoint of other/model"):
        _train(conversations, service, resume_from=first.state_path)


def test_pipelining_does_not_change_the_result(conversations) -> None:
    results = [_train(conversations, pipeline_depth=depth) for depth in (0, 1, 4)]
    reference = results[0]
    for result in results[1:]:
        assert result.metrics == reference.metrics
        assert result.validation == reference.validation
        assert result.tokens_used == reference.tokens_used


def test_an_error_in_training_names_the_saved_checkpoints(conversations) -> None:
    service = FakeServiceClient()

    def failing(base_model, rank=32, **_):
        future = FakeServiceClient.create_lora_training_client(service, base_model, rank)
        client = future.result()
        original = client.forward_backward

        def forward_backward(data, loss_fn, **kwargs):
            if len(client.forward_backward_calls) >= 6:
                raise RuntimeError("the service is down")
            return original(data, loss_fn, **kwargs)

        client.forward_backward = forward_backward
        return future

    service.create_lora_training_client = failing
    with pytest.raises(RuntimeError, match="the service is down") as error:
        _train(conversations, service)
    note = "\n".join(error.value.__notes__)
    assert "Saved checkpoints: ['tinker://fake-run/sampler_weights/mass-step00004']" in note


def test_no_training_window_is_an_error(conversations) -> None:
    with pytest.raises(ValueError, match="no training window"):
        train_sft([], [], _config(), service_client=FakeServiceClient(), renderer=fake_renderer())


def test_the_config_refuses_wrong_values() -> None:
    for wrong in (
        {"max_train_tokens": 0},
        {"learning_rate": 0.0},
        {"steps": 0},
        {"final_lr_ratio": 0.0},
        {"orchestrator_fraction": 1.5},
        {"checkpoint_ttl_seconds": 60},
        {"resume_from": "not-a-path"},
        {"warmup_steps": -1},
    ):
        with pytest.raises(ValueError):
            _config(**wrong)


def test_the_default_learning_rate_comes_from_tinker_cookbook() -> None:
    assert default_learning_rate("Qwen/Qwen3.5-4B") > 1e-5
    assert default_learning_rate("unknown/model") == 1e-4
