import json

import pytest
from camel_tinker import load_records

from mass.collect import CollectConfig, TeacherSet, collect_teachers, is_eligible
from mass.evaluator import PairwiseEvaluator
from mass.executor import AgentConfig, MultiAgentExecutor
from mass.optimizer import WorkflowOptimizer
from mass.prompts import TEACHER_DIRECTIVE
from mass.search import SearchConfig, SearchResult, optimize_workflow, optimize_workflows
from mass.tasks import Task
from mass.testing import END, fake_model, proposal, team_policy
from mass.workflow import parse_workflow, seed_workflow
from mass.workspace import Workspace

TASK = Task("demo", "Build a thing and report the score.")


def _search(tmp_path, model, *, iterations=3, task=TASK, **kwargs):
    return optimize_workflow(
        task,
        tmp_path / "search" / task.task_id,
        agent=model,
        evaluator=PairwiseEvaluator([model], cache=tmp_path / "judgments.jsonl"),
        optimizer=WorkflowOptimizer(model),
        executor=MultiAgentExecutor(),
        config=SearchConfig(iterations=iterations, seed=0),
        **kwargs,
    )


def test_the_search_keeps_a_proposal_only_if_the_evaluator_prefers_it(tmp_path) -> None:
    model = fake_model(team_policy())
    result = _search(tmp_path, model)

    # The proposals have the qualities 2, 1 and 3. The initial workflow has the quality 0.
    assert [it.index for it in result.iterations] == [0, 1, 2, 3]
    assert [it.accepted for it in result.iterations] == [True, True, False, True]
    assert result.best_index == 3 and result.improved
    assert result.best_path == [0, 1, 1, 3]
    assert "quality=3" in result.best_workflow.agents[0].instruction
    assert result.iterations[0].workflow == seed_workflow()
    assert result.iterations[0].comparison is None
    assert all(it.status == "completed" and it.worker_calls == 2 for it in result.iterations)

    # Each proposal is executed, also the proposal that was not kept.
    for index in range(4):
        assert (result.episode_directory(index) / "episode.json").is_file()
    rejected = result.iterations[2]
    assert rejected.comparison.preferred == "second"
    assert rejected.edit_size > 0

    # The feedback history has one text for each proposal, with the rationale.
    assert len(result.feedback) == 3
    assert result.feedback[0].startswith("Iteration 1: the proposal became the new best workflow.")
    assert "did not replace the best" in result.feedback[1]
    assert "Hops: agent_engineer -> agent_reviewer" in result.feedback[1]
    assert "A has score" in result.feedback[1]


def test_each_execution_of_the_search_has_the_workflow_and_the_directive(tmp_path) -> None:
    model = fake_model(team_policy())
    result = _search(tmp_path, model, iterations=1)
    records = load_records(result.episode_directory(1) / "trajectory.jsonl")
    prompt = records[0]["messages"][1]["content"]
    assert prompt.startswith(TASK.prompt)
    assert result.iterations[1].workflow.render() in prompt
    assert prompt.endswith(TEACHER_DIRECTIVE)


def test_the_optimizer_sees_the_best_workflow_the_last_workflow_and_the_history(tmp_path) -> None:
    model = fake_model(team_policy())
    _search(tmp_path, model)
    prompts = [p for p in model.sampling_client.prompts if "# Structure emphasis" in p]
    assert len(prompts) == 3
    # Before the third proposal: the best workflow is proposal 1, the last workflow is proposal 2.
    third = prompts[2]
    best_part = third[
        third.index("# Current best workflow") : third.index("# Most recent workflow")
    ]
    last_part = third[third.index("# Most recent workflow") : third.index("# Evaluator feedback")]
    assert "quality=2" in best_part and "quality=1" in last_part
    assert third.count("\nIteration ") == 2


def test_a_search_that_stopped_continues_without_new_calls_for_done_work(tmp_path) -> None:
    model = fake_model(team_policy())
    first = _search(tmp_path, model, iterations=2)
    calls = model.sampling_client.calls

    again = _search(tmp_path, model, iterations=2)
    assert model.sampling_client.calls == calls
    assert again.best_path == first.best_path

    longer = _search(tmp_path, model, iterations=3)
    assert longer.best_path == [0, 1, 1, 3]
    # Only iteration 3 was new: one proposal, one episode of nine calls, two judgments.
    assert model.sampling_client.calls == calls + 1 + 9 + 2
    loaded = SearchResult.load(tmp_path / "search" / "demo", "demo")
    assert loaded.best_path == longer.best_path and loaded.feedback == longer.feedback


def test_a_saved_proposal_is_executed_again_and_not_proposed_again(tmp_path) -> None:
    model = fake_model(team_policy())
    _search(tmp_path, model, iterations=1)
    folder = tmp_path / "search" / "demo"
    saved = {"workflow": parse_workflow(json.dumps(proposal(9, 7))).to_dict(), "fallback": False}
    (folder / "iter02").mkdir()
    (folder / "iter02" / "workflow.json").write_text(json.dumps(saved))
    proposals_before = sum("# Structure emphasis" in p for p in model.sampling_client.prompts)
    result = _search(tmp_path, model, iterations=2)
    proposals_after = sum("# Structure emphasis" in p for p in model.sampling_client.prompts)
    assert proposals_after == proposals_before
    assert "quality=9" in result.iterations[2].workflow.agents[0].instruction
    assert result.best_index == 2


def test_without_a_valid_proposal_the_search_executes_the_best_workflow_again(tmp_path) -> None:
    def policy(prompt, params):
        if "# Structure emphasis" in prompt:
            return "I have no idea." + END
        return team_policy()(prompt, params)

    result = _search(tmp_path, fake_model(policy), iterations=2)
    assert all(it.fallback for it in result.iterations[1:])
    assert all(it.workflow == seed_workflow() for it in result.iterations)
    # The seeds 0, 1 and 2 give the scores 0, 1 and 2. A later run has the better workspace,
    # so it becomes the best workspace. But the workflow is the same: it is not improved.
    assert result.best_index == 2
    assert not result.improved


def test_an_execution_without_files_is_not_compared(tmp_path) -> None:
    def policy(prompt, params):
        if "# Structure emphasis" in prompt:
            return json.dumps(proposal(1, prompt.count("\nIteration ") + 1)) + END
        if "quality=1" in prompt:
            return f"I did nothing.{END}"  # The proposal leads to an empty workspace.
        return team_policy()(prompt, params)

    model = fake_model(policy)
    result = _search(tmp_path, model, iterations=1)
    assert not result.iterations[1].accepted and result.iterations[1].comparison is None
    assert not result.improved
    assert "wrote no files" in result.feedback[0]
    assert not any("VERDICT" in p for p in model.sampling_client.prompts)


def test_tasks_are_searched_at_the_same_time(tmp_path) -> None:
    model = fake_model(team_policy())
    tasks = [Task(f"task{i}", f"Build thing {i}.") for i in range(3)]
    initial = {"task1": parse_workflow(json.dumps(proposal(8, 99)))}
    results = optimize_workflows(
        tasks,
        tmp_path / "search",
        agent=model,
        evaluator=PairwiseEvaluator([model]),
        optimizer=WorkflowOptimizer(model),
        executor=MultiAgentExecutor(),
        config=SearchConfig(iterations=2),
        initial=initial,
        max_workers=3,
    )
    assert set(results) == {"task0", "task1", "task2"}
    assert results["task0"].best_path == [0, 1, 1]
    # Task 1 starts from a workflow of quality 8. No proposal is better.
    assert results["task1"].best_path == [0, 0, 0] and not results["task1"].improved
    assert all((tmp_path / "search" / t.task_id / "state.json").is_file() for t in tasks)


# Algorithm 3: the collection of teachers ------------------------------------


def _collect(tmp_path, model, **settings):
    config = CollectConfig(**{"candidates": 6, "selected": 4, "seed": 1000, **settings})
    return collect_teachers(
        TASK,
        parse_workflow(json.dumps(proposal(2, 1))),
        tmp_path / "teachers",
        agent=model,
        evaluator=PairwiseEvaluator([model]),
        executor=MultiAgentExecutor(),
        config=config,
        max_workers=3,
    )


def test_teachers_are_ranked_by_bradley_terry_and_the_last_selected_is_validation(tmp_path) -> None:
    model = fake_model(team_policy())
    teachers = _collect(tmp_path, model)
    # The seeds 1000 to 1005 give the scores 20, 21, 22, 23, 24 and 20.
    scores = [
        json.loads((ep.workspace / "results/metrics.json").read_text())["score"]
        for ep in teachers.episodes
    ]
    assert scores == [20, 21, 22, 23, 24, 20]
    assert teachers.eligible == [0, 1, 2, 3, 4, 5]
    assert teachers.order == [4, 3, 2, 1, 0, 5]
    assert teachers.train == [4, 3, 2] and teachers.validation == [1]
    assert teachers.scores[4] > teachers.scores[3] > teachers.scores[1] > teachers.scores[0]
    assert teachers.scores[0] == pytest.approx(teachers.scores[5])
    assert len(teachers.outcomes) == 15  # A full round robin of six runs.
    assert [ep.seed for ep in teachers.episodes] == list(range(1000, 1006))
    assert [ep.episode_id for ep in teachers.train_episodes] == [
        "demo-teacher-04", "demo-teacher-03", "demo-teacher-02",
    ]  # fmt: skip

    # A collection that is complete is not made again.
    calls = model.sampling_client.calls
    loaded = _collect(tmp_path, model)
    assert model.sampling_client.calls == calls
    assert loaded.to_dict() == teachers.to_dict()
    assert TeacherSet.load(tmp_path / "missing") is None


def test_the_sparse_design_needs_fewer_comparisons(tmp_path) -> None:
    model = fake_model(team_policy())
    teachers = _collect(tmp_path, model, candidates=8, selected=4, design="sparse", degree=2)
    assert len(teachers.outcomes) < 28
    assert set(teachers.train) | set(teachers.validation) <= set(range(8))
    assert len(teachers.train) == 3 and len(teachers.validation) == 1
    # The best runs have the scores 24 (seed 1004) and 23 (seed 1003).
    assert teachers.order[0] in (4, 3)


def test_only_complete_runs_with_delegation_and_deliverables_are_teachers(tmp_path) -> None:
    def policy(prompt, params):
        seed = params.seed or 0
        if "sub-agent of a coding agent" not in prompt and "VERDICT" not in prompt:
            if seed == 1001:
                return team_policy(delegate=False)(prompt, params)  # No sub-agent.
            if seed == 1002:
                return f"I stop here.{END}"  # No files.
        return team_policy()(prompt, params)

    task = Task("demo", TASK.prompt, deliverables=("results/metrics.json", "src/solution.py"))
    model = fake_model(policy)
    config = CollectConfig(candidates=4, selected=4, seed=1000)
    teachers = collect_teachers(
        task,
        parse_workflow(json.dumps(proposal(2, 1))),
        tmp_path / "teachers",
        agent=model,
        evaluator=PairwiseEvaluator([model]),
        executor=MultiAgentExecutor(AgentConfig()),
        config=config,
    )
    assert teachers.eligible == [0, 3]
    assert teachers.train == [3] and teachers.validation == [0]
    assert not is_eligible(teachers.episodes[1], task, config)
    assert not is_eligible(teachers.episodes[2], task, config)
    # Without the rule for delegation, the run without a sub-agent has a coverage of 0.5.
    loose = CollectConfig(candidates=4, selected=4, require_delegation=False, min_coverage=0.5)
    assert is_eligible(teachers.episodes[1], task, loose)
    assert not is_eligible(teachers.episodes[1], task, CollectConfig(require_delegation=False))
    assert Workspace(teachers.episodes[2].workspace).files() == []


def test_one_eligible_run_is_training_data_without_a_tournament(tmp_path) -> None:
    model = fake_model(team_policy())
    teachers = _collect(tmp_path, model, candidates=1, selected=1)
    assert teachers.train == [0] and teachers.validation == [] and teachers.outcomes == []
    assert not any("VERDICT" in p for p in model.sampling_client.prompts)


def test_the_collect_config_refuses_wrong_values() -> None:
    for wrong in ({"candidates": 0}, {"selected": 0}, {"selected": 30}, {"design": "swiss"}):
        with pytest.raises(ValueError):
            CollectConfig(**wrong)


# Failed model calls and changed settings -------------------------------------


def test_an_outage_stops_the_search_and_is_not_saved_as_a_result(tmp_path) -> None:
    state = {"down": False}
    team = team_policy()

    def policy(prompt, params):
        if state["down"]:
            raise RuntimeError("the service is down")
        return team(prompt, params)

    model = fake_model(policy)
    _search(tmp_path, model, iterations=1)
    state["down"] = True
    with pytest.raises(RuntimeError, match="the service is down"):
        _search(tmp_path, model, iterations=3)
    saved = SearchResult.load(tmp_path / "search" / "demo", "demo")
    assert len(saved.iterations) == 2  # The failed iteration is not in the state.

    state["down"] = False
    result = _search(tmp_path, model, iterations=3)
    assert result.best_path == [0, 1, 1, 3]
    assert all(it.status == "completed" for it in result.iterations)


def test_an_execution_that_fails_stops_the_search(tmp_path) -> None:
    team = team_policy()

    def policy(prompt, params):
        if "quality=1" in prompt and "You are a coding agent." in prompt:
            raise RuntimeError("the prompt is too long")
        return team(prompt, params)

    with pytest.raises(RuntimeError, match="search iteration 2: the execution failed"):
        _search(tmp_path, fake_model(policy), iterations=3)
    saved = SearchResult.load(tmp_path / "search" / "demo", "demo")
    assert [it.index for it in saved.iterations] == [0, 1]
    # The proposal is saved, so the next start executes the same proposal again.
    assert (tmp_path / "search" / "demo" / "iter02" / "workflow.json").is_file()


def test_a_search_folder_of_different_settings_is_refused(tmp_path) -> None:
    model = fake_model(team_policy())
    _search(tmp_path, model, iterations=1)
    other = Task("demo", "A different task with the same ID.")
    with pytest.raises(ValueError, match="a search with a different task"):
        _search(tmp_path, model, iterations=1, task=other)
    trained = fake_model(team_policy(), model="tinker://run/sampler_weights/x")
    with pytest.raises(ValueError, match="a search with a different model"):
        _search(tmp_path, trained, iterations=1)


def test_teachers_are_collected_again_for_a_different_workflow(tmp_path) -> None:
    model = fake_model(team_policy())
    first = _collect(tmp_path, model, candidates=3, selected=2)
    calls = model.sampling_client.calls
    assert first.signature["workflow"] == parse_workflow(json.dumps(proposal(2, 1))).fingerprint

    better = parse_workflow(json.dumps(proposal(6, 4)))
    config = CollectConfig(candidates=3, selected=2, seed=1000)
    second = collect_teachers(
        TASK, better, tmp_path / "teachers", agent=model,
        evaluator=PairwiseEvaluator([model]), executor=MultiAgentExecutor(), config=config,
    )  # fmt: skip
    assert model.sampling_client.calls > calls
    assert all(episode.workflow == better.fingerprint for episode in second.episodes)
    scores = [
        json.loads((ep.workspace / "results/metrics.json").read_text())["score"]
        for ep in second.episodes
    ]
    assert scores == [60, 61, 62]


def test_a_different_selection_uses_the_saved_runs_and_judgments(tmp_path) -> None:
    model = fake_model(team_policy())
    evaluator = PairwiseEvaluator([model], cache=tmp_path / "judgments.jsonl")
    workflow = parse_workflow(json.dumps(proposal(2, 1)))

    def collect(selected: int):
        return collect_teachers(
            TASK, workflow, tmp_path / "teachers", agent=model, evaluator=evaluator,
            executor=MultiAgentExecutor(), config=CollectConfig(candidates=4, selected=selected),
        )  # fmt: skip

    first = collect(4)
    calls = model.sampling_client.calls
    second = collect(2)
    assert model.sampling_client.calls == calls  # No new run and no new judgment.
    assert (len(first.train), len(second.train)) == (3, 1)
    assert second.train == first.train[:1] and second.validation == first.train[1:2]


def test_runs_that_failed_are_executed_again_by_the_next_collection(tmp_path) -> None:
    state = {"down": True}
    team = team_policy()

    def policy(prompt, params):
        orchestrator = "You are a coding agent." in prompt
        if state["down"] and orchestrator and params.seed in (1001, 1003):
            raise RuntimeError("the service is down")
        return team(prompt, params)

    model = fake_model(policy)
    # A failed model call is not a result of the workflow. The collection stops, and it
    # saves no tournament with fewer runs.
    with pytest.raises(RuntimeError, match="2 of 4 teacher runs failed"):
        _collect(tmp_path, model, candidates=4, selected=4)
    assert TeacherSet.load(tmp_path / "teachers") is None

    state["down"] = False
    calls = model.sampling_client.calls
    second = _collect(tmp_path, model, candidates=4, selected=4)
    assert [episode.status for episode in second.episodes] == ["completed"] * 4
    assert second.eligible == [0, 1, 2, 3]
    assert TeacherSet.load(tmp_path / "teachers") is not None
    # The two complete runs were not executed again: only two runs and the judgments.
    again = fake_model(team_policy())
    _collect(tmp_path / "all", again, candidates=4, selected=4)
    assert 0 < model.sampling_client.calls - calls < again.sampling_client.calls
