import json

import pytest

from mass.evaluator import (
    Comparison,
    Judgment,
    PairwiseEvaluator,
    agreement,
    parse_verdict,
    win_share,
)
from mass.optimizer import WorkflowOptimizer
from mass.prompts import OPTIMIZER_SYSTEM
from mass.tasks import Task
from mass.testing import END, fake_model, proposal, team_policy
from mass.workflow import parse_workflow, seed_workflow
from mass.workspace import Workspace

TASK = Task("demo", "Build a thing.")


def _workspace(tmp_path, name: str, score: int):
    Workspace(tmp_path / name).write("results/metrics.json", json.dumps({"score": score}))
    return tmp_path / name


def test_parse_verdict_reads_the_last_verdict_line() -> None:
    assert parse_verdict("Reason.\nVERDICT: A") == ("A", "Reason.\n")
    assert parse_verdict("verdict = b")[0] == "B"
    assert parse_verdict("**VERDICT: tie**")[0] == "TIE"
    assert parse_verdict("First VERDICT: A, but no.\nVERDICT: B")[0] == "B"
    assert parse_verdict("I cannot decide.") == (None, "I cannot decide.")


def test_the_evaluator_prefers_the_better_workspace_in_the_two_orders(tmp_path) -> None:
    good, bad = _workspace(tmp_path, "good", 9), _workspace(tmp_path, "bad", 2)
    model = fake_model(team_policy())
    evaluator = PairwiseEvaluator([model])
    assert evaluator.judgments_per_pair == 2

    comparison = evaluator.compare(TASK, good, bad)
    assert (comparison.wins, comparison.losses, comparison.ties) == (2, 0, 0)
    assert comparison.preferred == "first" and comparison.unanimous
    assert [j.swapped for j in comparison.judgments] == [False, True]
    # In the swapped prompt, the first workspace is shown as "B".
    prompts = model.sampling_client.prompts
    assert prompts[0].index('"score": 9') < prompts[0].index('"score": 2')
    assert prompts[1].index('"score": 2') < prompts[1].index('"score": 9')

    reverse = evaluator.compare(TASK, bad, good)
    assert reverse.preferred == "second" and not reverse.unanimous
    assert evaluator.compare(TASK, good, good).preferred == "tie"


def test_a_judge_that_prefers_a_position_gives_a_tie(tmp_path) -> None:
    good, bad = _workspace(tmp_path, "good", 9), _workspace(tmp_path, "bad", 2)
    always_a = fake_model(lambda prompt, params: f"A looks fine.\nVERDICT: A{END}")
    comparison = PairwiseEvaluator([always_a]).compare(TASK, good, bad)
    assert (comparison.wins, comparison.losses) == (1, 1)
    assert comparison.preferred == "tie"
    # Without the swap, the same judge would decide the comparison.
    biased = PairwiseEvaluator([always_a], swap_positions=False).compare(TASK, bad, good)
    assert biased.preferred == "first"


def test_a_response_without_a_verdict_is_asked_again_and_then_counts_as_a_tie(tmp_path) -> None:
    good, bad = _workspace(tmp_path, "good", 9), _workspace(tmp_path, "bad", 2)
    answers = iter(["I am not sure." + END, "Now I know.\nVERDICT: A" + END])
    model = fake_model(lambda prompt, params: next(answers))
    comparison = PairwiseEvaluator([model], swap_positions=False).compare(TASK, good, bad)
    assert comparison.wins == 1 and comparison.judgments[0].valid
    assert model.sampling_client.calls == 2

    silent = fake_model(lambda prompt, params: "No decision." + END)
    evaluator = PairwiseEvaluator([silent], swap_positions=False, retries=1)
    comparison = evaluator.compare(TASK, good, bad)
    assert comparison.preferred == "tie" and not comparison.judgments[0].valid
    assert silent.sampling_client.calls == 2


def test_a_panel_has_one_judgment_for_each_judge_and_each_seed(tmp_path) -> None:
    good, bad = _workspace(tmp_path, "good", 9), _workspace(tmp_path, "bad", 2)
    judges = [
        fake_model(team_policy(), model="judge-a"),
        fake_model(team_policy(), model="judge-b"),
    ]
    panel = PairwiseEvaluator(judges, seeds=(42, 43, 44), swap_positions=False)
    assert panel.judgments_per_pair == 6
    comparison = panel.compare(TASK, good, bad)
    assert comparison.unanimous and comparison.wins == 6
    assert [(j.judge, j.seed) for j in comparison.judgments] == [
        ("judge-a", 42), ("judge-a", 43), ("judge-a", 44),
        ("judge-b", 42), ("judge-b", 43), ("judge-b", 44),
    ]  # fmt: skip


def test_the_cache_keeps_judgments_between_runs(tmp_path) -> None:
    good, bad = _workspace(tmp_path, "good", 9), _workspace(tmp_path, "bad", 2)
    cache = tmp_path / "judgments.jsonl"
    model = fake_model(team_policy())
    first = PairwiseEvaluator([model], cache=cache).compare(TASK, good, bad)
    assert model.sampling_client.calls == 2

    other = fake_model(team_policy())
    evaluator = PairwiseEvaluator([other], cache=cache)
    assert evaluator.compare(TASK, good, bad) == first
    assert other.sampling_client.calls == 0
    # A workspace that changed is a new comparison.
    Workspace(bad).write("results/metrics.json", json.dumps({"score": 99}))
    assert evaluator.compare(TASK, good, bad).preferred == "second"
    assert other.sampling_client.calls == 2


def test_feedback_names_the_workspaces_of_each_judgment() -> None:
    comparison = Comparison(
        (
            Judgment("first", "The new one has real metrics.", "j"),
            Judgment("second", "The best one is complete.", "j", swapped=True),
        )
    )
    text = comparison.feedback()
    new, best = "the new workspace", "the best workspace"
    assert f"[Workspace A = {new}; Workspace B = {best}; preferred: {new}]" in text
    assert f"[Workspace A = {best}; Workspace B = {new}; preferred: {best}]" in text
    assert Comparison.from_dict(comparison.to_dict()) == comparison


def test_win_share_ignores_ties_and_agreement_ignores_undecided_references() -> None:
    def comparison(*winners: str) -> Comparison:
        return Comparison(tuple(Judgment(w, "", "j") for w in winners))

    wins, losses, ties, share = win_share(
        [comparison("first", "first", "tie"), comparison("second", "first")]
    )
    assert (wins, losses, ties) == (3, 1, 1)
    assert share == 0.75
    assert win_share([comparison("tie")])[3] != win_share([comparison("tie")])[3]  # nan

    own = [comparison("first"), comparison("second"), comparison("first"), comparison("first")]
    reference = [comparison("first"), comparison("first"), comparison("tie"), comparison("first")]
    assert agreement(own, reference) == pytest.approx(2 / 3)
    with pytest.raises(ValueError):
        agreement(own, reference[:2])


def test_the_evaluator_needs_a_judge_and_a_seed() -> None:
    with pytest.raises(ValueError):
        PairwiseEvaluator([])
    with pytest.raises(ValueError):
        PairwiseEvaluator([fake_model(team_policy())], seeds=())


# The optimizer ---------------------------------------------------------------


def test_the_optimizer_returns_a_proposal_that_passes_the_guardrails() -> None:
    model = fake_model(team_policy())
    seed = seed_workflow()
    result = WorkflowOptimizer(model).propose(TASK, previous=seed, best=seed, feedback=[])
    assert not result.fallback and result.attempts == 1
    assert result.workflow.has_structure
    assert "quality=2" in result.workflow.agents[0].instruction  # The first proposal.
    prompt = model.sampling_client.prompts[0]
    assert OPTIMIZER_SYSTEM in prompt
    assert "# Structure emphasis" in prompt and "No feedback yet." in prompt


def test_the_optimizer_gets_the_cause_of_a_refusal_and_corrects_it() -> None:
    broken = proposal(1, 1)
    broken["hops"] = ["agent_engineer"]  # The reviewer is not in the hops.
    answers = iter(
        ["I think this is good." + END, json.dumps(broken) + END, json.dumps(proposal(1, 1)) + END]
    )
    model = fake_model(lambda prompt, params: next(answers))
    seed = seed_workflow()
    result = WorkflowOptimizer(model).propose(TASK, previous=seed, best=seed, feedback=[])
    assert result.attempts == 3 and not result.fallback
    prompts = model.sampling_client.prompts
    assert "# Correction" not in prompts[0]
    assert "the response contains no JSON object" in prompts[1]
    assert "hops does not contain: agent_reviewer" in prompts[2]


def test_the_optimizer_refuses_a_workflow_that_was_executed() -> None:
    best = parse_workflow(json.dumps(proposal(1, 1)))
    answers = iter([json.dumps(proposal(1, 1)) + END, json.dumps(proposal(4, 2)) + END])
    model = fake_model(lambda prompt, params: next(answers))
    result = WorkflowOptimizer(model).propose(TASK, previous=best, best=best, feedback=[])
    assert result.attempts == 2
    assert result.workflow.fingerprint != best.fingerprint
    assert "equal to a workflow that was executed" in model.sampling_client.prompts[1]


def test_the_optimizer_falls_back_to_the_best_workflow() -> None:
    model = fake_model(lambda prompt, params: "no workflow" + END)
    best = parse_workflow(json.dumps(proposal(1, 1)))
    optimizer = WorkflowOptimizer(model, retries=1)
    result = optimizer.propose(TASK, previous=seed_workflow(), best=best, feedback=[])
    assert result.fallback and result.workflow == best and result.attempts == 2


def test_the_optimizer_prompt_has_only_the_newest_feedback() -> None:
    model = fake_model(team_policy())
    feedback = [f"Iteration {i}: note {i}. " + "x" * 5000 for i in range(1, 10)]
    optimizer = WorkflowOptimizer(model, max_feedback=3, max_feedback_chars=100)
    seed = seed_workflow()
    optimizer.propose(TASK, previous=seed, best=seed, feedback=feedback)
    prompt = model.sampling_client.prompts[0]
    assert "note 9" in prompt and "note 7" in prompt and "note 6" not in prompt
    assert "x" * 200 not in prompt


# Verdict lines, failed calls and the cache file ------------------------------


def test_a_verdict_is_the_last_thing_on_its_line() -> None:
    assert parse_verdict("Verdict: a tie between the two.")[0] is None
    assert parse_verdict("VERDICT: A is better than B")[0] is None
    assert parse_verdict("Reason.\nVERDICT: A.")[0] == "A"
    assert parse_verdict("Reason.\n`VERDICT: B`\n")[0] == "B"
    assert parse_verdict("VERDICT: TIE  \nSome later text.")[0] == "TIE"


def test_a_judge_that_cannot_be_reached_raises_and_leaves_no_result(tmp_path) -> None:
    good, bad = _workspace(tmp_path, "good", 9), _workspace(tmp_path, "bad", 2)
    state = {"down": True}

    def policy(prompt, params):
        if state["down"]:
            raise RuntimeError("the service is down")
        return team_policy()(prompt, params)

    cache = tmp_path / "judgments.jsonl"
    model = fake_model(policy)
    with pytest.raises(RuntimeError, match="the service is down"):
        PairwiseEvaluator([model], cache=cache).compare(TASK, good, bad)
    assert not cache.exists()  # A failed call is not saved as a tie.

    state["down"] = False
    comparison = PairwiseEvaluator([model], cache=cache).compare(TASK, good, bad)
    assert comparison.preferred == "first"


def test_a_cache_file_with_a_line_that_is_not_complete_is_read(tmp_path) -> None:
    good, bad = _workspace(tmp_path, "good", 9), _workspace(tmp_path, "bad", 2)
    cache = tmp_path / "judgments.jsonl"
    model = fake_model(team_policy())
    first = PairwiseEvaluator([model], cache=cache).compare(TASK, good, bad)
    with cache.open("a") as handle:
        handle.write('{"key": "x", "comparis')  # A process stopped during a write.
    other = fake_model(team_policy())
    assert PairwiseEvaluator([other], cache=cache).compare(TASK, good, bad) == first
    assert other.sampling_client.calls == 0


def test_an_optimizer_that_cannot_be_reached_raises() -> None:
    def policy(prompt, params):
        raise RuntimeError("the service is down")

    seed = seed_workflow()
    with pytest.raises(RuntimeError, match="the service is down"):
        WorkflowOptimizer(fake_model(policy)).propose(TASK, previous=seed, best=seed, feedback=[])


def test_the_optimizer_refuses_each_workflow_that_the_search_executed() -> None:
    old = parse_workflow(json.dumps(proposal(7, 3)))
    answers = iter([json.dumps(proposal(7, 3)) + END, json.dumps(proposal(4, 9)) + END])
    model = fake_model(lambda prompt, params: next(answers))
    seed = seed_workflow()
    result = WorkflowOptimizer(model).propose(
        TASK, previous=seed, best=seed, feedback=[], executed=[old.fingerprint]
    )
    assert result.attempts == 2 and "version 9" in result.workflow.orchestrator_instruction
