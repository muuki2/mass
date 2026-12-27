import json

import pytest
from camel_tinker import load_records

from mass.analysis import audit_episode
from mass.executor import AgentConfig, Episode, MultiAgentExecutor
from mass.models import SamplingBudget, SamplingBudgetExceeded
from mass.prompts import ORCHESTRATOR_SYSTEM, TEACHER_DIRECTIVE, WORKER_SYSTEM
from mass.tasks import Task
from mass.testing import END, fake_model, proposal, team_policy, tool_call, tool_results
from mass.tools import EventLog
from mass.workflow import parse_workflow
from mass.workspace import Workspace

TASK = Task("demo", "Build a thing and report the score.")


def _workflow(quality: int = 2):
    return parse_workflow(json.dumps(proposal(quality, 1)))


def test_an_episode_runs_the_orchestrator_and_its_workers(tmp_path) -> None:
    model = fake_model(team_policy())
    episode = MultiAgentExecutor().run(
        TASK, model, tmp_path / "ep", workflow=_workflow(2), directive=TEACHER_DIRECTIVE, seed=3
    )
    assert episode.status == "completed"
    assert episode.worker_calls == 2
    assert episode.final_answer.startswith("Done.")
    assert episode.workflow == _workflow(2).fingerprint
    # quality 2 and seed 3 give the score 23.
    assert json.loads((episode.workspace / "results/metrics.json").read_text()) == {"score": 23}
    assert Workspace(episode.workspace).files() == ["results/metrics.json", "src/solution.py"]

    # The prompt is the task, then the workflow, then the directive.
    assert episode.bare_prompt == TASK.prompt
    assert episode.prompt.startswith(TASK.prompt + "\n\nCreate an agent team")
    assert episode.prompt.endswith(TEACHER_DIRECTIVE)

    # Each agent has its own agent ID in the records, and all use one run ID.
    records = load_records(episode.trajectory)
    assert {r["run_id"] for r in records} == {episode.episode_id}
    assert [r["agent_id"] for r in records] == (
        ["orchestrator"]
        + ["worker-01"] * 3
        + ["orchestrator"]
        + ["worker-02"] * 3
        + ["orchestrator"]
    )
    assert records[0]["messages"][0]["content"] == ORCHESTRATOR_SYSTEM
    assert records[1]["messages"][0]["content"] == WORKER_SYSTEM
    assert records[1]["messages"][1]["content"].startswith(
        "Role: Engineer\n\nWrite src/solution.py"
    )
    assert all(r["tinker"]["completion_token_ids"] for r in records)
    orchestrator_tools = {t["function"]["name"] for t in records[0]["tools"]}
    worker_tools = {t["function"]["name"] for t in records[1]["tools"]}
    assert orchestrator_tools == worker_tools | {"agent"}
    assert "run_command" not in orchestrator_tools  # allow_exec is off by default.

    assert episode.usage["orchestrator"]["requests"] == 3
    assert episode.usage["workers"]["requests"] == 6
    assert episode.generated_tokens == sum(r["usage"]["completion_tokens"] for r in records)


def test_the_event_log_shows_the_coordination(tmp_path) -> None:
    episode = MultiAgentExecutor().run(
        TASK, fake_model(team_policy()), tmp_path / "ep", workflow=_workflow(), seed=0
    )
    events = [(e["actor"], e["tool"], e["path"]) for e in EventLog.read(episode.events)]
    assert events == [
        ("worker-01", "start", ""),
        ("worker-01", "write_file", "src/solution.py"),
        ("worker-01", "write_file", "results/metrics.json"),
        ("worker-01", "return", ""),
        ("worker-02", "start", ""),
        ("worker-02", "read_file", "src/solution.py"),
        ("worker-02", "edit_file", "src/solution.py"),
        ("worker-02", "return", ""),
    ]
    behavior = audit_episode(episode)
    assert behavior.delegation and behavior.handoff and behavior.revision
    assert not behavior.main_edit
    assert behavior.worker_returns == 2


def test_a_bare_prompt_episode_has_no_workflow_and_the_same_tools(tmp_path) -> None:
    model = fake_model(team_policy(delegate=False))
    episode = MultiAgentExecutor().run(TASK, model, tmp_path / "ep", seed=1)
    assert episode.status == "completed"
    assert episode.prompt == TASK.prompt == episode.bare_prompt
    assert episode.workflow == ""
    assert episode.worker_calls == 0
    records = load_records(episode.trajectory)
    assert "agent" in {t["function"]["name"] for t in records[0]["tools"]}
    assert not audit_episode(episode).delegation


def test_a_complete_episode_is_not_executed_again(tmp_path) -> None:
    model = fake_model(team_policy())
    executor = MultiAgentExecutor()
    first = executor.run(TASK, model, tmp_path / "ep", workflow=_workflow(), seed=0)
    calls = model.sampling_client.calls
    second = executor.run(TASK, model, tmp_path / "ep", workflow=_workflow(), seed=0)
    assert model.sampling_client.calls == calls
    assert second.to_dict() == first.to_dict()
    assert Episode.load(tmp_path / "ep").to_dict() == first.to_dict()


def test_an_episode_that_failed_runs_again(tmp_path) -> None:
    state = {"fail": True}

    def policy(prompt, params):
        if state["fail"]:
            raise RuntimeError("the service is down")
        return team_policy()(prompt, params)

    model = fake_model(policy)
    executor = MultiAgentExecutor()
    failed = executor.run(TASK, model, tmp_path / "ep", seed=0)
    assert failed.status == "error"
    assert "the service is down" in failed.error
    assert Episode.load_if_final(tmp_path / "ep") is None
    state["fail"] = False
    assert executor.run(TASK, model, tmp_path / "ep", seed=0).status == "completed"


def test_the_turn_limit_ends_an_episode_that_does_not_finish(tmp_path) -> None:
    def policy(prompt, params):
        step = tool_results(prompt)
        return tool_call("write_file", path=f"f{step}.txt", content="x")

    config = AgentConfig(orchestrator_max_turns=4)
    episode = MultiAgentExecutor(config).run(TASK, fake_model(policy), tmp_path / "ep")
    assert episode.status == "max_turns"
    assert episode.usage["orchestrator"]["requests"] == 4
    assert not episode.completed


def test_a_repeated_tool_call_stops_the_episode(tmp_path) -> None:
    def policy(prompt, params):
        return tool_call("list_files", pattern="*")

    config = AgentConfig(loop_limit=2, orchestrator_max_turns=50)
    episode = MultiAgentExecutor(config).run(TASK, fake_model(policy), tmp_path / "ep")
    assert episode.status == "loop_halt"
    assert episode.usage["orchestrator"]["requests"] <= 5
    events = EventLog.read(episode.events)
    assert [e["ok"] for e in events] == [True, False, False, False]


def test_a_truncated_answer_is_not_a_completed_episode(tmp_path) -> None:
    model = fake_model(lambda prompt, params: "word " * 400 + END, max_tokens=20)
    episode = MultiAgentExecutor().run(TASK, model, tmp_path / "ep")
    assert episode.status == "truncated"


def test_the_agent_tool_refuses_background_calls_and_respects_its_limit(tmp_path) -> None:
    def policy(prompt, params):
        if WORKER_SYSTEM[:40] in prompt:
            return f"Report: done.{END}"
        step = tool_results(prompt)
        if step == 0:
            return tool_call("agent", role="A", prompt="x", run_in_background=True)
        if step == 1:
            return tool_call("agent", role="A", prompt="   ")
        if step <= 4:
            return tool_call("agent", role="A", prompt=f"Do part {step}.")
        return f"Final.{END}"

    config = AgentConfig(max_worker_calls=2)
    episode = MultiAgentExecutor(config).run(TASK, fake_model(policy), tmp_path / "ep")
    assert episode.status == "completed"
    assert episode.worker_calls == 2
    records = load_records(episode.trajectory)
    last = records[-1]["messages"]
    results = [m["content"] for m in last if m["role"] == "tool"]
    assert "background agents are not available" in results[0]
    assert "the prompt is empty" in results[1]
    assert results[2] == "Report: done."
    assert "limit of 2 sub-agent calls" in results[4]


def test_a_worker_that_gives_no_report_is_an_error_for_the_orchestrator(tmp_path) -> None:
    def policy(prompt, params):
        if WORKER_SYSTEM[:40] in prompt:
            return tool_call("list_files", pattern="*")  # The worker never gives a report.
        if tool_results(prompt):
            return f"Final.{END}"
        return tool_call("agent", role="A", prompt="Do it.")

    config = AgentConfig(worker_max_turns=2, loop_limit=0)
    episode = MultiAgentExecutor(config).run(TASK, fake_model(policy), tmp_path / "ep")
    assert episode.status == "completed"
    assert episode.worker_calls == 0
    assert not audit_episode(episode).delegation


def test_the_sampling_budget_stops_an_episode_and_the_run(tmp_path) -> None:
    budget = SamplingBudget(max_tokens=9000)
    model = fake_model(team_policy(), budget=budget)
    with pytest.raises(SamplingBudgetExceeded):
        MultiAgentExecutor().run(TASK, model, tmp_path / "ep", workflow=_workflow(), seed=0)
    assert Episode.load(tmp_path / "ep").status == "budget"
    assert Episode.load_if_final(tmp_path / "ep") is None
    snapshot = budget.snapshot()
    assert snapshot["requests"] >= 1 and snapshot["completion_tokens"] > 0
    # No request starts at the limit. The last request completes, so the count can pass
    # the limit by its sampled tokens.
    assert snapshot["prompt_tokens"] <= 9000
    assert budget.used <= 9000 + model.spec.max_tokens


def test_the_sampling_budget_counts_prompt_and_completion_tokens(tmp_path) -> None:
    budget = SamplingBudget()
    model = fake_model(team_policy(), budget=budget)
    episode = MultiAgentExecutor().run(TASK, model, tmp_path / "ep", workflow=_workflow(), seed=0)
    usage = episode.usage
    prompt_tokens = usage["orchestrator"]["prompt_tokens"] + usage["workers"]["prompt_tokens"]
    assert budget.snapshot() == {
        "max_tokens": None,
        "prompt_tokens": prompt_tokens,
        "completion_tokens": episode.generated_tokens,
        "requests": 9,
    }
    assert not budget.exhausted
    restored = SamplingBudget(10, prompt_tokens=7, completion_tokens=3, requests=2)
    assert restored.exhausted and restored.used == 10
    assert restored.snapshot()["requests"] == 2
    with pytest.raises(ValueError):
        SamplingBudget(0)


def test_the_episode_time_limit_stops_the_agents(tmp_path) -> None:
    import time

    def policy(prompt, params):
        time.sleep(0.3)
        step = tool_results(prompt)
        return tool_call("write_file", path=f"f{step}.txt", content="x")

    config = AgentConfig(episode_timeout_s=0.5, orchestrator_max_turns=100)
    episode = MultiAgentExecutor(config).run(TASK, fake_model(policy), tmp_path / "ep")
    assert episode.status == "timeout"
    assert episode.usage["orchestrator"]["requests"] < 10


def test_a_time_limit_with_a_stalled_model_call_is_a_failed_episode(tmp_path) -> None:
    import time

    state = {"stall": True}

    def policy(prompt, params):
        step = tool_results(prompt)
        if state["stall"] and step == 1:
            time.sleep(0.7)  # The service or the network stops this call.
        if step < 2:
            return tool_call("write_file", path=f"f{step}.txt", content="x")
        return f"Done.{END}"

    config = AgentConfig(episode_timeout_s=0.5, stalled_call_s=0.6, error_retries=0)
    executor = MultiAgentExecutor(config)
    stalled = executor.run(TASK, fake_model(policy), tmp_path / "ep")
    # The model did not use the time. The episode is not a result, and it runs again.
    assert stalled.status == "error" and "one model call took" in stalled.error
    assert Episode.load_if_final(tmp_path / "ep") is None
    state["stall"] = False
    assert executor.run(TASK, fake_model(policy), tmp_path / "ep").status == "completed"

    # Without the setting, the same episode is an episode at its time limit.
    state["stall"] = True
    plain = AgentConfig(episode_timeout_s=0.5, stalled_call_s=None, error_retries=0)
    episode = MultiAgentExecutor(plain).run(TASK, fake_model(policy), tmp_path / "plain")
    assert episode.status == "timeout"


# Reuse of saved episodes, and failed model calls ------------------------------


def test_a_saved_episode_of_a_different_prompt_seed_or_model_is_executed_again(tmp_path) -> None:
    model = fake_model(team_policy())
    executor = MultiAgentExecutor()
    first = executor.run(TASK, model, tmp_path / "ep", workflow=_workflow(2), seed=0)
    calls = model.sampling_client.calls

    other_workflow = executor.run(TASK, model, tmp_path / "ep", workflow=_workflow(5), seed=0)
    assert model.sampling_client.calls == 2 * calls
    assert other_workflow.workflow != first.workflow

    other_seed = executor.run(TASK, model, tmp_path / "ep", workflow=_workflow(5), seed=3)
    assert model.sampling_client.calls == 3 * calls and other_seed.seed == 3

    trained = fake_model(team_policy(), model="tinker://run/sampler_weights/x")
    other_model = executor.run(TASK, trained, tmp_path / "ep", workflow=_workflow(5), seed=3)
    assert trained.sampling_client.calls == calls
    assert other_model.model == "tinker://run/sampler_weights/x"


def test_a_folder_that_is_not_an_episode_is_refused_and_not_removed(tmp_path) -> None:
    folder = tmp_path / "project"
    folder.mkdir()
    (folder / "thesis.txt").write_text("important")
    with pytest.raises(ValueError, match="is not the folder of an episode"):
        MultiAgentExecutor().run(TASK, fake_model(team_policy()), folder)
    assert (folder / "thesis.txt").read_text() == "important"


def test_a_failed_model_call_is_tried_again_in_the_same_run(tmp_path) -> None:
    state = {"failures": 1}

    def policy(prompt, params):
        if state["failures"] > 0:
            state["failures"] -= 1
            raise RuntimeError("one bad request")
        return team_policy()(prompt, params)

    episode = MultiAgentExecutor().run(TASK, fake_model(policy), tmp_path / "ep", seed=0)
    assert episode.status == "completed" and episode.error == ""

    state["failures"] = 5
    none = MultiAgentExecutor(AgentConfig(error_retries=0)).run(
        TASK, fake_model(policy), tmp_path / "ep2", seed=0
    )
    assert none.status == "error" and state["failures"] == 4


def test_run_in_background_can_be_the_text_false(tmp_path) -> None:
    def policy(prompt, params):
        if WORKER_SYSTEM[:40] in prompt:
            return f"Report: done.{END}"
        if tool_results(prompt):
            return f"Final.{END}"
        return tool_call("agent", role="A", prompt="Do it.", run_in_background="false")

    episode = MultiAgentExecutor().run(TASK, fake_model(policy), tmp_path / "ep")
    assert episode.worker_calls == 1


def test_a_worker_that_a_limit_stopped_does_not_count_as_a_report(tmp_path) -> None:
    def policy(prompt, params):
        if WORKER_SYSTEM[:40] in prompt:
            step = tool_results(prompt)
            # The worker writes text with each tool call, and it never ends its work.
            return "I am still working.\n" + tool_call("list_files", pattern=f"*{step}")
        if tool_results(prompt):
            return f"Final.{END}"
        return tool_call("agent", role="A", prompt="Do it.")

    config = AgentConfig(worker_max_turns=3)
    episode = MultiAgentExecutor(config).run(TASK, fake_model(policy), tmp_path / "ep")
    assert episode.worker_calls == 0
    records = load_records(episode.trajectory)
    result = next(m["content"] for m in records[-1]["messages"] if m["role"] == "tool")
    assert result.startswith("ERROR: the sub-agent stopped without a report.")
    assert "I am still working." in result
    assert not audit_episode(episode).delegation


def test_a_check_after_each_delegation_is_not_a_loop(tmp_path) -> None:
    # The directive tells the orchestrator to check the work after each report.
    def policy(prompt, params):
        if WORKER_SYSTEM[:40] in prompt:
            return f"Report: done.{END}"
        step = tool_results(prompt)
        if step >= 10:
            return f"Final.{END}"
        if step % 2 == 0:
            return tool_call("agent", role="A", prompt=f"Do part {step}.")
        return tool_call("list_files", pattern="*")

    config = AgentConfig(loop_limit=2)
    episode = MultiAgentExecutor(config).run(TASK, fake_model(policy), tmp_path / "ep")
    assert episode.status == "completed" and episode.worker_calls == 5


def test_an_agent_reads_the_data_folder_of_a_task(tmp_path) -> None:
    data = tmp_path / "data"
    data.mkdir()
    (data / "manual.md").write_text("The fee is 7 euros.\n")
    manual = str(data / "manual.md")

    def policy(prompt, params):
        step = tool_results(prompt)
        if step == 0:
            return tool_call("read_file", path=manual, start_line=1, max_lines=10)
        if step == 1:
            fee = "7" if "The fee is 7 euros." in prompt else "unknown"
            return tool_call("write_file", path="answer.txt", content=fee)
        if step == 2:
            return tool_call("write_file", path=manual, content="changed")
        return f"Done.{END}"

    task = Task("fee", f"Read `{manual}` and write the fee to answer.txt.")
    config = AgentConfig(data_dirs=(str(data),))
    episode = MultiAgentExecutor(config).run(task, fake_model(policy), tmp_path / "ep")
    assert episode.status == "completed"
    assert (episode.workspace / "answer.txt").read_text() == "7"
    assert (data / "manual.md").read_text() == "The fee is 7 euros.\n"  # The data did not change.
    events = [(event["tool"], event["ok"]) for event in EventLog.read(episode.events)]
    assert events == [("read_file", True), ("write_file", True), ("write_file", False)]

    # Without the setting, the file tools stay in the workspace.
    plain = MultiAgentExecutor().run(task, fake_model(policy), tmp_path / "plain")
    assert (plain.workspace / "answer.txt").read_text() == "unknown"


def test_the_context_limit_comes_from_the_capabilities_of_tinker() -> None:
    from types import SimpleNamespace

    from mass.models import CONTEXT_RESERVE_TOKENS, ModelSpec, TinkerModel
    from mass.testing import BASE_MODEL, PolicySamplingClient

    class Service:
        def get_server_capabilities(self):
            models = [SimpleNamespace(model_name=BASE_MODEL, max_context_length=32768)]
            return SimpleNamespace(supported_models=models)

    def make(service, **spec):
        return TinkerModel(
            ModelSpec(BASE_MODEL, **spec),
            service_client=service,
            sampling_client=PolicySamplingClient(team_policy()),
        )

    assert make(Service(), max_tokens=4096).context_tokens == 32768 - 4096 - CONTEXT_RESERVE_TOKENS
    assert make(Service(), max_tokens=40000).context_tokens is None  # No room is left.
    assert make(None).context_tokens is None
    assert fake_model(team_policy()).context_tokens is None

    class Broken:
        def get_server_capabilities(self):
            raise RuntimeError("no connection")

    assert make(Broken()).context_tokens is None


def test_a_failed_model_call_of_a_worker_fails_the_episode(tmp_path) -> None:
    state = {"failures": 1}
    team = team_policy()

    def policy(prompt, params):
        if WORKER_SYSTEM[:40] in prompt and state["failures"] > 0:
            state["failures"] -= 1
            raise RuntimeError("one bad request")
        return team(prompt, params)

    # Without a new execution, the episode is an error and not a run without delegation.
    failed = MultiAgentExecutor(AgentConfig(error_retries=0)).run(
        TASK, fake_model(policy), tmp_path / "a", workflow=_workflow(), seed=0
    )
    assert failed.status == "error" and "one bad request" in failed.error
    assert Episode.load_if_final(tmp_path / "a") is None

    state["failures"] = 1
    retried = MultiAgentExecutor().run(
        TASK, fake_model(policy), tmp_path / "b", workflow=_workflow(), seed=0
    )
    assert retried.status == "completed" and retried.worker_calls == 2
