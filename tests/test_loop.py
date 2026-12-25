import json

import pytest
import yaml
from camel_tinker import load_conversations
from camel_tinker.rendering import renderer_config

from mass.cli import main
from mass.config import MassConfig, load_config
from mass.evaluate import bare_rollouts, evaluate_run, head_to_head
from mass.evaluator import PairwiseEvaluator
from mass.executor import MultiAgentExecutor
from mass.loop import MassRun
from mass.models import ModelSpec, SamplingBudgetExceeded, TinkerModel, resolve_renderer
from mass.sft import FALLBACK_LEARNING_RATE, default_learning_rate
from mass.tasks import Task
from mass.testing import (
    BASE_MODEL,
    END,
    MODELS,
    FakeServiceClient,
    PolicySamplingClient,
    fake_model,
    proposal,
    team_policy,
)

TASKS = [
    {"task_id": "fin", "prompt": "Backtest a signal.", "domain": "finance"},
    {"task_id": "rob", "prompt": "Plan a path.", "domain": "robotics"},
    {"task_id": "held", "prompt": "Score a model.", "domain": "pharmacy", "split": "test"},
]


def _config_data(tmp_path, **overrides):
    tmp_path.mkdir(parents=True, exist_ok=True)
    tasks = tmp_path / "tasks.yaml"
    tasks.write_text(yaml.safe_dump({"tasks": TASKS}))
    data = {
        "run_dir": str(tmp_path / "run"),
        "tasks": str(tasks),
        "model": {"model": BASE_MODEL},
        "generations": 2,
        "max_concurrency": 3,
        "search": {"iterations": 2},
        "collect": {"candidates": 4, "selected": 3},
        "sft": {"max_train_tokens": 5_000_000, "steps": 6, "eval_every": 3, "learning_rate": 3e-5},
        "external": {"rollouts": 2, "seeds": [42, 43]},
    }
    data.update(overrides)
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(data))
    return path


class Models:
    """A model factory without the network. A trained checkpoint gets a better policy."""

    def __init__(self) -> None:
        self.clients: dict[str, PolicySamplingClient] = {}

    def __call__(self, spec: ModelSpec, budget) -> TinkerModel:
        trained = spec.model.startswith("tinker://")
        # A trained model delegates with the bare prompt and makes a better workspace.
        policy = team_policy(bonus=5 if trained else 0, delegate=True)
        if not trained:
            policy = self._base_policy()
        client = PolicySamplingClient(policy, spec.base_model or spec.model)
        self.clients[spec.model] = client
        return TinkerModel(spec, budget=budget, sampling_client=client)

    @staticmethod
    def _base_policy():
        team, alone = team_policy(), team_policy(delegate=False)

        def policy(prompt, params):
            orchestrator = "You are a coding agent." in prompt
            bare = "Execution requirements for the agent team" not in prompt
            return alone(prompt, params) if orchestrator and bare else team(prompt, params)

        return policy

    @property
    def calls(self) -> int:
        return sum(client.calls for client in self.clients.values())


def _run(tmp_path, **overrides):
    models, service = Models(), FakeServiceClient()
    config = load_config(_config_data(tmp_path, **overrides))
    return MassRun(config, service_client=service, model_factory=models), models, service


def test_two_cycles_of_mass_train_two_models(tmp_path) -> None:
    run, models, service = _run(tmp_path)
    specs = run.run()

    # L0 is the base model. Each cycle saved a checkpoint, and the next cycle uses it.
    assert [spec.model for spec in specs] == [
        BASE_MODEL,
        "tinker://fake-run/sampler_weights/mass-gen1-step00006",
        "tinker://fake-run/sampler_weights/mass-gen2-step00006",
    ]
    assert run.completed_generations == 2
    assert specs[1].base_model == BASE_MODEL
    # The checkpoint keeps the complete settings of the renderer that trained it.
    assert specs[1].renderer == renderer_config(resolve_renderer(BASE_MODEL))
    assert specs[1].state_path == "tinker://fake-run/weights/mass-gen1-step00006"
    # The second cycle sampled from the checkpoint of the first cycle, in all three roles.
    second = models.clients[specs[1].model].prompts
    assert any("You are a coding agent." in p for p in second)
    assert any("VERDICT" in p for p in second)
    assert any("# Structure emphasis" in p for p in second)
    assert specs[2].model not in models.clients  # No cycle used L2.

    # The second cycle trained the adapter of the first cycle further.
    first_client, second_client = service.training_clients
    assert first_client.loaded_from is None
    assert second_client.loaded_from == specs[1].state_path

    for generation in (0, 1):
        folder = run.generation_dir(generation)
        summary = json.loads((folder / "summary.json").read_text())
        # The search of each train task found a better workflow. The test task is not searched.
        assert set(summary["search"]) == {"fin", "rob"}
        assert all(item["improved"] for item in summary["search"].values())
        assert summary["teachers"] == {
            task: {"eligible": 4, "train": 2, "validation": 1} for task in ("fin", "rob")
        }
        assert summary["sft"]["selected_step"] == 6
        train = load_conversations(folder / "sft" / "train.jsonl")
        validation = load_conversations(folder / "sft" / "validation.jsonl")
        # Two tasks, two teachers each, three conversations for each teacher.
        assert len(train) == 12 and len(validation) == 6
        assert {c.metadata["task_id"] for c in train} == {"fin", "rob"}
        first_messages = {c.messages[1]["content"] for c in train if c.agent_id == "orchestrator"}
        assert first_messages == {"Backtest a signal.", "Plan a path."}
        result = json.loads((folder / "sft" / "result.json").read_text())
        assert result["tokens_used"] == result["plan"]["planned_tokens"]
        assert not (folder / "search" / "held").exists()

    state = json.loads(run.state_path.read_text())
    assert len(state["models"]) == 3 and len(state["generations"]) == 2
    assert state["sampling"]["requests"] == models.calls
    assert state["sampling"]["prompt_tokens"] > 0


@pytest.mark.parametrize("base_model", MODELS[1:])
def test_a_cycle_runs_with_the_format_of_each_model(tmp_path, base_model) -> None:
    # The scripted model writes reasoning and tool calls in the format of the model.
    run, _, service = _run(tmp_path, generations=1, model={"model": base_model})
    specs = run.run()
    assert run.completed_generations == 1 and specs[1].base_model == base_model
    assert specs[1].renderer == renderer_config(resolve_renderer(base_model))
    plan = json.loads((run.generation_dir(0) / "sft" / "result.json").read_text())["plan"]
    # Each training turn is the sampled tokens of a record of this renderer.
    train = plan["train"]
    assert train["skipped_conversations"] == 0 and train["examples"] > 0
    assert train["exact_examples"] + train["rewritten_prompt_examples"] == train["examples"]
    assert plan["renderer_config"] == specs[1].renderer
    assert service.training_clients[0].base_model == base_model
    # The trained model wins the evaluation of the scripted run, as with Qwen3.
    report = evaluate_run(run)
    assert report["comparisons"][0]["all"]["share"] == 1.0
    assert report["behavior"]["L0"]["delegation"] == 0 < report["behavior"]["L1"]["delegation"]


def test_a_cycle_runs_with_the_model_id_of_a_free_tier(tmp_path) -> None:
    # Tinker adds the context length and the tier to the name of a model. The renderer and
    # the learning rate are those of the model, and Tinker gets the complete ID.
    model = "thinkingmachines/Inkling-2-Mini"
    free = f"{model}:peft:65536:free"
    run, _, service = _run(tmp_path, generations=1, model={"model": free, "send_reasoning": True})
    specs = run.run()
    assert run.completed_generations == 1
    assert specs[1].base_model == free and specs[1].send_reasoning
    assert specs[1].renderer == renderer_config(resolve_renderer(model))
    assert service.training_clients[0].base_model == free
    assert default_learning_rate(free) == default_learning_rate(model) != FALLBACK_LEARNING_RATE
    train = json.loads((run.generation_dir(0) / "sft" / "result.json").read_text())["plan"]["train"]
    # Each conversation has three turns. With the reasoning in the prompt, it is one window.
    assert train["skipped_conversations"] == 0
    assert 3 * sum(train["windows_by_group"].values()) == train["examples"]


def test_the_collection_runs_tasks_at_the_same_time_in_the_limit(tmp_path, monkeypatch) -> None:
    import threading
    import time

    from mass import loop as loop_module

    collect_teachers = loop_module.collect_teachers
    lock = threading.Lock()
    active, most, workers = [0], [0], set()

    def tracked(task, workflow, directory, **settings):
        with lock:
            active[0] += 1
            most[0] = max(most[0], active[0])
            workers.add(settings["max_workers"])
        try:
            time.sleep(0.2)
            return collect_teachers(task, workflow, directory, **settings)
        finally:
            with lock:
                active[0] -= 1

    monkeypatch.setattr(loop_module, "collect_teachers", tracked)

    def tournaments(run):
        folder = run.generation_dir(0) / "teachers"
        result = {}
        for task_id in ("fin", "rob"):
            data = json.loads((folder / task_id / "tournament.json").read_text())
            result[task_id] = (data["order"], data["train"], data["validation"])
        return result

    # Each task has 4 runs. A limit of 8 has room for the runs of the two tasks.
    wide, _, _ = _run(tmp_path / "wide", generations=1, max_concurrency=8)
    wide.run()
    assert most[0] == 2 and workers == {4}

    # A limit of 3 has no room for the runs of one task: one task, and 3 runs of it.
    most[0] = 0
    workers.clear()
    narrow, _, _ = _run(tmp_path / "narrow", generations=1, max_concurrency=3)
    narrow.run()
    assert most[0] == 1 and workers == {3}

    # The teachers do not change with the number of tasks at the same time.
    assert tournaments(wide) == tournaments(narrow)
    assert wide.budget.used == narrow.budget.used > 0


def test_a_run_can_send_the_reasoning_back_to_the_model(tmp_path) -> None:
    model = {"model": "Qwen/Qwen3.8-27B"}
    plain, _, _ = _run(tmp_path / "plain", generations=1, model=model)
    plain.run()
    sent, models, _ = _run(
        tmp_path / "sent", generations=1, model={**model, "send_reasoning": True}
    )
    specs = sent.run()
    # The trained model keeps the setting, so the next cycle samples in the same way.
    assert specs[0].send_reasoning and specs[1].send_reasoning
    assert any("I follow the plan." in p for p in models.clients["Qwen/Qwen3.8-27B"].prompts)

    def train_plan(run):
        return json.loads((run.generation_dir(0) / "sft" / "result.json").read_text())["plan"]

    before, after = train_plan(plain)["train"], train_plan(sent)["train"]
    assert before["examples"] == after["examples"]
    # The turns of the orchestrator have reasoning. They are one window for each episode now.
    assert (
        before["windows_by_group"]["orchestrator"] == 3 * after["windows_by_group"]["orchestrator"]
    )
    assert after["tokens"] < before["tokens"]
    assert after["exact_examples"] + after["rewritten_prompt_examples"] == after["examples"]


def test_a_complete_run_does_not_sample_or_train_again(tmp_path) -> None:
    run, _, _ = _run(tmp_path)
    run.run()
    again, models, service = _run(tmp_path)
    specs = again.run()
    assert len(specs) == 3
    assert models.calls == 0 and not service.training_clients
    # The sampled tokens of the first run are still in the state.
    assert again.budget.used == run.budget.used > 0


def test_a_run_stops_after_a_stage_and_continues(tmp_path) -> None:
    run, models, service = _run(tmp_path)
    assert len(run.run(stop_after="search")) == 1
    assert (run.generation_dir(0) / "search" / "fin" / "state.json").is_file()
    assert not (run.generation_dir(0) / "teachers").exists()
    search_calls = models.calls

    run.run(stop_after="collect")
    assert (run.generation_dir(0) / "teachers" / "fin" / "tournament.json").is_file()
    assert not service.training_clients
    collect_calls = models.calls
    assert collect_calls > search_calls

    assert len(run.run(stop_after="plan")) == 1
    plan = json.loads((run.generation_dir(0) / "sft" / "plan.json").read_text())
    assert plan["dry_run"] and plan["plan"]["within_budget"]
    assert models.calls == collect_calls and not service.training_clients

    assert len(run.run()) == 3
    assert len(service.training_clients) == 2


def test_a_task_without_a_better_workflow_gives_no_teachers(tmp_path) -> None:
    class Stuck(Models):
        @staticmethod
        def _base_policy():
            team = team_policy()

            def policy(prompt, params):
                if "# Structure emphasis" in prompt and "Plan a path." in prompt:
                    return "I have no idea." + END  # No valid proposal for the task "rob".
                return team(prompt, params)

            return policy

    config = load_config(_config_data(tmp_path, generations=1))
    run = MassRun(config, service_client=FakeServiceClient(), model_factory=Stuck())
    run.run()
    summary = json.loads((run.generation_dir(0) / "summary.json").read_text())
    assert summary["search"]["rob"]["improved"] is False
    assert set(summary["teachers"]) == {"fin"}
    train = load_conversations(run.generation_dir(0) / "sft" / "train.jsonl")
    assert {c.metadata["task_id"] for c in train} == {"fin"}

    # Without the rule of the paper, the task gives teachers with its initial workflow.
    loose = load_config(_config_data(tmp_path / "b", generations=1, require_improvement=False))
    run = MassRun(loose, service_client=FakeServiceClient(), model_factory=Stuck())
    run.run()
    summary = json.loads((run.generation_dir(0) / "summary.json").read_text())
    assert set(summary["teachers"]) == {"fin", "rob"}


def test_a_cycle_without_teacher_data_is_an_error(tmp_path) -> None:
    class Lazy(Models):
        @staticmethod
        def _base_policy():
            return lambda prompt, params: f"I did nothing.{END}"

    config = load_config(_config_data(tmp_path, generations=1))
    run = MassRun(config, service_client=FakeServiceClient(), model_factory=Lazy())
    with pytest.raises(RuntimeError, match="has no teacher data"):
        run.run()


def test_the_sampling_limit_stops_the_run_and_a_higher_limit_continues_it(tmp_path) -> None:
    run, _, service = _run(tmp_path, max_sample_tokens=150_000, max_concurrency=1)
    with pytest.raises(SamplingBudgetExceeded):
        run.run()
    assert not service.training_clients
    used = json.loads(run.state_path.read_text())["sampling"]
    # The last request completes, so the count can pass the limit by its sampled tokens.
    assert 0 < used["prompt_tokens"] <= 150_000
    total = used["prompt_tokens"] + used["completion_tokens"]
    assert total <= 150_000 + run.config.model.max_tokens

    again, models, service = _run(tmp_path, max_sample_tokens=50_000_000, max_concurrency=1)
    assert again.budget.used == total
    assert len(again.run()) == 3
    full, reference, _ = _run(tmp_path / "reference", max_concurrency=1)
    full.run()
    # The second start did not pay again for the episodes of the first start.
    assert models.calls < reference.calls


def test_warm_start_and_a_new_adapter_for_each_cycle(tmp_path) -> None:
    run, _, service = _run(tmp_path, warm_start=True, continue_adapter=False)
    run.run()
    # Cycle 1 starts from the best workflow of cycle 0, which has hops and contracts.
    from mass.search import SearchResult

    first = SearchResult.load(run.generation_dir(0) / "search" / "fin", "fin")
    second = SearchResult.load(run.generation_dir(1) / "search" / "fin", "fin")
    assert second.iterations[0].workflow == first.best_workflow
    # Each cycle trains a new adapter. The second cycle uses the teachers of the two cycles.
    assert [client.loaded_from for client in service.training_clients] == [None, None]
    plans = [
        json.loads((run.generation_dir(g) / "sft" / "result.json").read_text())["plan"]
        for g in (0, 1)
    ]
    assert plans[1]["train"]["conversations"] > plans[0]["train"]["conversations"]


def test_a_run_folder_of_a_different_base_model_is_refused(tmp_path) -> None:
    run, _, _ = _run(tmp_path, generations=1)
    run.save_state()
    other = _config_data(tmp_path, model={"model": "Qwen/Qwen3.5-4B"})
    with pytest.raises(ValueError, match="contains a run of Qwen/Qwen3-8B"):
        MassRun(load_config(other), model_factory=Models())


def test_a_role_can_have_a_different_model(tmp_path) -> None:
    config = load_config(
        _config_data(
            tmp_path,
            generations=1,
            optimizer_model={"model": "strong/optimizer", "base_model": BASE_MODEL},
        )
    )
    models = Models()
    MassRun(config, service_client=FakeServiceClient(), model_factory=models).run()
    optimizer = models.clients["strong/optimizer"].prompts
    assert optimizer and all("# Structure emphasis" in p for p in optimizer)
    assert not any("# Structure emphasis" in p for p in models.clients[BASE_MODEL].prompts)


# The external evaluation -----------------------------------------------------


def test_the_evaluation_compares_each_model_with_the_base_model(tmp_path) -> None:
    run, models, _ = _run(tmp_path)
    run.run()
    report = evaluate_run(run, evaluator_accuracy=True)

    assert list(report["models"]) == ["L0", "L1", "L2"]
    assert report["prompt"] == "bare"
    assert report["rollouts_per_task"] == 2
    assert "No external judge" in report["note"]
    pairs = [(c["first"], c["second"]) for c in report["comparisons"]]
    assert pairs == [("L1", "L0"), ("L2", "L0"), ("L2", "L1")]
    first = report["comparisons"][0]
    # The trained model has a bonus of 5 in each workspace: it wins each judgment.
    assert first["all"] == {
        "tasks": 3, "pairs": 6, "wins": 12, "losses": 0, "ties": 0, "share": 1.0,
    }  # fmt: skip
    assert first["train"]["tasks"] == 2 and first["test"]["tasks"] == 1
    # L2 and L1 make equal workspaces: each judgment is a tie, and there is no share.
    assert report["comparisons"][2]["all"]["share"] is None
    assert report["comparisons"][2]["all"]["ties"] == 12

    # With the bare prompt, the base model does not delegate and the trained models do.
    assert report["behavior"]["L0"] == {
        "episodes": 6, "delegation": 0, "handoff": 0, "revision": 0, "main_edit": 0,
    }  # fmt: skip
    assert report["behavior"]["L1"]["delegation"] == 6
    assert report["behavior"]["L2"]["handoff"] == 6
    assert (
        report["generated_tokens_per_episode"]["L1"] > report["generated_tokens_per_episode"]["L0"]
    )
    assert report["evaluator_accuracy"] == {"L0": 1.0, "L1": 1.0, "L2": 1.0}

    markdown = (run.run_dir / "eval" / "report.md").read_text()
    assert "**L1 vs. L0**" in markdown and "| Train pooled | | 4 | 8 | 0 | 0 | 100.0% |" in markdown
    assert "| L0 | 6 | 0 | 0 | 0 | 0 |" in markdown
    assert json.loads((run.run_dir / "eval" / "report.json").read_text()) == report

    # The rollouts have the bare prompt: no workflow and no directive.
    episode = json.loads(
        (run.run_dir / "eval" / "L1" / "fin" / "rollout00" / "episode.json").read_text()
    )
    assert episode["prompt"] == "Backtest a signal." and episode["workflow"] == ""

    calls = models.calls
    assert evaluate_run(run, evaluator_accuracy=True) == report
    assert models.calls == calls  # A second evaluation uses the saved rollouts and judgments.


def test_the_generic_directive_control_gives_each_model_the_same_directive(tmp_path) -> None:
    from mass.prompts import GENERIC_DIRECTIVE

    run, _, _ = _run(tmp_path, generations=1, external={"rollouts": 1})
    run.run()
    report = evaluate_run(run, generic_directive=True)
    assert report["prompt"] == "generic directive"
    folder = run.run_dir / "eval_directive"
    assert (folder / "report.md").is_file() and not (run.run_dir / "eval").exists()
    for name in ("L0", "L1"):
        episode = json.loads((folder / name / "fin" / "rollout00" / "episode.json").read_text())
        assert episode["prompt"] == "Backtest a signal.\n\n" + GENERIC_DIRECTIVE
        assert episode["workflow"] == ""
    # With the directive, the base model delegates too.
    assert report["behavior"]["L0"]["delegation"] == report["behavior"]["L0"]["episodes"] == 3


def test_an_external_panel_judges_the_rollouts(tmp_path) -> None:
    judges = [{"model": name, "base_model": BASE_MODEL} for name in ("judge/one", "judge/two")]
    run, models, _ = _run(
        tmp_path, generations=1, external={"rollouts": 1, "seeds": [42, 43, 44], "judges": judges}
    )
    run.run()
    report = evaluate_run(run)
    assert report["note"] == "" and report["judgments_per_pair"] == 6
    assert report["comparisons"][0]["all"]["wins"] == 18  # 3 tasks, 1 pair each, 6 judgments.
    for name in ("judge/one", "judge/two"):
        prompts = models.clients[name].prompts
        assert len(prompts) == 9 and all("VERDICT" in p for p in prompts)
    # The agents of the loop never see the external judgments.
    assert not any("judge" in p for p in models.clients[BASE_MODEL].prompts)


def test_head_to_head_pairs_rollouts_by_their_index(tmp_path) -> None:
    tasks = [Task("a", "Do A."), Task("b", "Do B.", split="test")]
    executor = MultiAgentExecutor()
    strong, weak = fake_model(team_policy(bonus=7)), fake_model(team_policy())
    first = bare_rollouts(
        tasks, strong, tmp_path / "strong", executor=executor, rollouts=3, seed=10
    )
    second = bare_rollouts(tasks, weak, tmp_path / "weak", executor=executor, rollouts=2, seed=10)
    assert [ep.seed for ep in first["a"]] == [10, 11, 12]
    panel = PairwiseEvaluator([weak], swap_positions=False)
    table = head_to_head(tasks, first, second, panel, first_name="strong", second_name="weak")
    # Only the rollouts that the two models have are compared.
    assert [(row["task_id"], row["pairs"], row["wins"]) for row in table.rows] == [
        ("a", 2, 2),
        ("b", 2, 2),
    ]
    assert table.pooled()["share"] == 1.0 and table.pooled("test")["tasks"] == 1
    assert "| a | train | 2 | 2 | 0 | 0 | 100.0% |" in table.to_markdown()


# The configuration and the command -------------------------------------------


def test_the_configuration_loads_each_section(tmp_path) -> None:
    config = load_config(_config_data(tmp_path, agent={"allow_exec": True, "loop_limit": 6}))
    assert isinstance(config, MassConfig)
    assert config.model == ModelSpec(BASE_MODEL)
    assert config.search.iterations == 2 and config.collect.candidates == 4
    assert config.agent.allow_exec and config.agent.loop_limit == 6
    assert config.agent.data_dirs == ()
    with_data = _config_data(tmp_path / "data", agent={"data_dirs": ["/work/data/context"]})
    assert load_config(with_data).agent.data_dirs == ("/work/data/context",)
    assert config.external.seeds == (42, 43) and config.external.rollouts == 2
    settings = {"enable_thinking": False}
    sft = config.sft_config(BASE_MODEL, renderer=settings, resume_from="tinker://x/weights/y")
    assert (sft.steps, sft.eval_every, sft.renderer) == (6, 3, settings)
    assert sft.resume_from == "tinker://x/weights/y" and sft.lora_rank == 64


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"sft": {"steps": 3}}, "sft.max_train_tokens is required"),
        ({"sft": {"max_train_tokens": 10, "base_model": "x"}}, "the run sets sft.base_model"),
        ({"sft": {"max_train_tokens": 10, "lora_rank": 0}}, "lora_rank must be positive"),
        ({"search": {"iteration": 3}}, "search: unknown settings: iteration"),
        ({"colect": {}}, "unknown settings: colect"),
        ({"generations": 0}, "generations must be 1 or more"),
        ({"model": {"model": "m", "temprature": 1}}, "unknown model settings: temprature"),
        # The renderer settings are checked when the file loads, before a call to Tinker.
        ({"sft": {"max_train_tokens": 10, "renderer": {}}}, "the run sets sft.renderer"),
        ({"model": {"model": BASE_MODEL, "renderer_name": "qwen3"}}, "renderer_name is from"),
        ({"model": {"model": BASE_MODEL, "renderer": "qwen3"}}, "must be a mapping"),
        ({"model": {"model": BASE_MODEL, "renderer": {"thinking": 1}}}, "unknown field"),
        ({"model": {"model": "new/model"}}, "has no default renderer"),
        ({"model": {"model": "new/model", "renderer": {"renderer": "Qwen35"}}}, "complete"),
        ({"optimizer_model": {"model": "new/model"}}, "has no default renderer"),
        (
            {
                "external": {
                    "judges": [{"model": "j", "platform": "openai", "send_reasoning": True}]
                }
            },
            "send_reasoning is for a Tinker model",
        ),
    ],
)
def test_the_configuration_refuses_wrong_settings(tmp_path, overrides, message) -> None:
    with pytest.raises(ValueError, match=message):
        load_config(_config_data(tmp_path, **overrides))


def test_the_renderer_settings_of_a_model_change_its_default_renderer(tmp_path) -> None:
    settings = {"enable_thinking": False}
    model = {"model": "Qwen/Qwen3.5-4B", "renderer": settings}
    config = load_config(_config_data(tmp_path, model=model))
    assert config.model.renderer == settings
    default = renderer_config(resolve_renderer("Qwen/Qwen3.5-4B"))
    assert default["enable_thinking"] is True
    changed = renderer_config(resolve_renderer("Qwen/Qwen3.5-4B", settings))
    assert changed == {**default, "enable_thinking": False}
    # A complete config also selects a renderer for a model that has no default renderer.
    assert renderer_config(resolve_renderer("new/model", changed)) == changed
    # A model of another platform has no renderer. A checkpoint gets its base model later.
    load_config(
        _config_data(
            tmp_path,
            external={"judges": [{"model": "gpt-5.5", "platform": "openai"}]},
            evaluator_model={"model": "tinker://run/sampler_weights/x"},
        )
    )


def test_the_tasks_file_can_be_next_to_the_configuration(tmp_path, monkeypatch) -> None:
    path = _config_data(tmp_path, tasks="tasks.yaml")
    monkeypatch.chdir(tmp_path.parent)
    assert load_config(path).tasks == tmp_path / "tasks.yaml"


def test_the_status_and_audit_commands_read_a_run(tmp_path, capsys) -> None:
    run, _, _ = _run(tmp_path, generations=1)
    run.run()
    assert main(["status", str(tmp_path / "config.yaml")]) == 0
    output = capsys.readouterr().out
    assert "L1: tinker://fake-run/sampler_weights/mass-gen1-step00006" in output
    assert "Cycle 0: 2 of 2 tasks have a better workflow." in output
    assert "fin: 4 eligible runs, 2 for training, 1 for validation" in output

    assert main(["audit", str(run.generation_dir(0) / "teachers")]) == 0
    counts = json.loads(capsys.readouterr().out.split(": ", 1)[1])
    assert counts == {"episodes": 8, "delegation": 8, "handoff": 8, "revision": 8, "main_edit": 0}

    assert main(["infoflow", str(tmp_path / "config.yaml"), "--repetitions", "5"]) == 0
    output = capsys.readouterr().out
    # Two tasks with two subagents each: the best workflows of the last iteration.
    assert "iteration 2 (4 subagents):" in output
    assert set(json.loads(output.split(":\n", 1)[1])) == {"unadjusted", "adjusted"}


def test_a_proposal_fixture_is_a_valid_workflow() -> None:
    from mass.workflow import WorkflowLimits, parse_workflow

    assert parse_workflow(json.dumps(proposal(1, 1)), WorkflowLimits()).has_structure
    assert fake_model(team_policy()).name == BASE_MODEL


# Changed settings, and two processes in one run folder ------------------------


def test_a_longer_search_gives_new_teachers_for_the_new_workflow(tmp_path) -> None:
    from mass.search import SearchResult

    run, _, _ = _run(tmp_path, generations=1, search={"iterations": 1})
    run.run(stop_after="collect")
    old = SearchResult.load(run.generation_dir(0) / "search" / "fin", "fin").best_workflow

    # The search continues to iteration 3 and finds a better workflow.
    run, _, _ = _run(tmp_path, generations=1, search={"iterations": 3})
    run.run()
    new = SearchResult.load(run.generation_dir(0) / "search" / "fin", "fin").best_workflow
    assert new.fingerprint != old.fingerprint
    tournament = json.loads(
        (run.generation_dir(0) / "teachers" / "fin" / "tournament.json").read_text()
    )
    assert tournament["signature"]["workflow"] == new.fingerprint
    for index in range(4):
        episode = json.loads(
            (
                run.generation_dir(0) / "teachers" / "fin" / f"run{index:02d}" / "episode.json"
            ).read_text()
        )
        assert episode["workflow"] == new.fingerprint


def test_an_evaluation_that_the_limit_stops_keeps_the_count_of_its_tokens(tmp_path) -> None:
    run, _, _ = _run(tmp_path, generations=1)
    run.run()
    used = run.budget.used

    limited, _, _ = _run(tmp_path, generations=1, max_sample_tokens=used + 60_000)
    with pytest.raises(SamplingBudgetExceeded):
        evaluate_run(limited)
    saved = json.loads(limited.state_path.read_text())["sampling"]
    # No request starts at the limit, so the prompt tokens stay below it. A request that is
    # in progress completes. Thus the count can pass the limit by the sampled tokens of one
    # request for each thread.
    in_progress = limited.config.max_concurrency * limited.config.model.max_tokens
    assert used < saved["prompt_tokens"] + saved["completion_tokens"] <= used + 60_000 + in_progress
    assert saved["prompt_tokens"] <= used + 60_000

    again, _, _ = _run(tmp_path, generations=1, max_sample_tokens=used + 60_000)
    assert again.budget.used == saved["prompt_tokens"] + saved["completion_tokens"]


def test_a_second_process_does_not_remove_the_models_of_a_run(tmp_path) -> None:
    # A process opens the run folder before the training of the first cycle is complete.
    early, _, _ = _run(tmp_path, generations=1)
    early.save_state()
    run, _, _ = _run(tmp_path, generations=1)
    run.run()
    trained = json.loads(run.state_path.read_text())
    assert len(trained["models"]) == 2

    # The early process samples, for example for an evaluation, and saves its state.
    early.budget.reserve(1000)
    early.budget.add_completion(50)
    early.save_state()
    state = json.loads(run.state_path.read_text())
    assert state["models"] == trained["models"] and len(state["generations"]) == 1
    assert state["sampling"]["prompt_tokens"] == trained["sampling"]["prompt_tokens"] + 1000
    assert state["sampling"]["completion_tokens"] == trained["sampling"]["completion_tokens"] + 50
    assert state["sampling"]["requests"] == trained["sampling"]["requests"] + 1
    # A second save adds nothing.
    early.save_state()
    assert json.loads(run.state_path.read_text())["sampling"] == state["sampling"]
    assert early.completed_generations == 1


def test_two_specs_of_one_model_with_different_settings_are_two_models(tmp_path) -> None:
    run, _, _ = _run(tmp_path, generations=1)
    spec = run.config.model
    assert run.model(spec) is run.model(ModelSpec.from_dict(spec.to_dict()))
    colder = ModelSpec.from_dict({**spec.to_dict(), "temperature": 0.0})
    assert run.model(colder) is not run.model(spec)
    assert run.model(colder).spec.temperature == 0.0


def test_a_model_of_another_platform_gets_only_its_own_settings() -> None:
    spec = ModelSpec.from_dict(
        {"platform": "openai", "model": "judge", "params": {"max_completion_tokens": 4000}}
    )
    assert spec.params == {"max_completion_tokens": 4000} and not spec.send_seed
    assert ModelSpec.from_dict(spec.to_dict()) == spec
    assert json.loads(spec.key)["params"] == {"max_completion_tokens": 4000}
