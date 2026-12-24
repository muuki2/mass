import json

import pytest

from mass.prompts import (
    GENERIC_DIRECTIVE,
    TEACHER_DIRECTIVE,
    compose_prompt,
    evaluation_prompt,
    optimization_prompt,
)
from mass.tasks import Task, load_tasks, split_tasks
from mass.testing import proposal
from mass.workflow import (
    ORCHESTRATOR_ID,
    Subagent,
    Workflow,
    WorkflowError,
    WorkflowLimits,
    edit_size,
    extract_json,
    parse_workflow,
    seed_workflow,
    workflow_diff,
)

LIMITS = WorkflowLimits()


def test_a_proposal_parses_and_keeps_its_structure() -> None:
    workflow = parse_workflow(json.dumps(proposal(3, 1)), LIMITS)
    assert workflow.hops == ("agent_engineer", "agent_reviewer")
    assert [agent.agent_id for agent in workflow.agents] == ["agent_engineer", "agent_reviewer"]
    assert workflow.orchestrator_role == "Conductor"
    assert workflow.has_structure
    # A contract that is a JSON object stays a JSON object in the output.
    assert workflow.to_dict()["agents"][0]["output_contract"]["score"] == "int"
    assert Workflow.from_dict(workflow.to_dict(), LIMITS) == workflow


def test_the_list_form_of_the_paper_parses() -> None:
    text = """Here is the team:
```json
[
  {"agent_id": "agent_orchestrator", "role": "DAG Conductor", "instruction": "Run the spine.",
   "hops": "agent_data -> agent_model -> agent_data"},
  {"agent_id": "agent_data", "role": "Data", "instruction": "Get data.",
   "output_contract": {"status": "success|failed"}},
  {"agent_id": "agent_model", "role": "Model", "instruction": "Train.",
   "output_contract": "metrics.json with auroc"}
]
```
"""
    workflow = parse_workflow(text, LIMITS)
    assert workflow.orchestrator_role == "DAG Conductor"
    assert workflow.hops == ("agent_data", "agent_model", "agent_data")
    assert workflow.agents[1].output_contract == "metrics.json with auroc"


def test_the_rendered_workflow_has_the_header_and_the_orchestrator_first() -> None:
    workflow = parse_workflow(json.dumps(proposal(1, 1)))
    rendered = workflow.render()
    header, body = rendered.split("\n", 1)
    assert header.startswith("Create an agent team")
    entries = json.loads(body)
    assert entries[0]["agent_id"] == ORCHESTRATOR_ID
    assert entries[0]["hops"] == ["agent_engineer", "agent_reviewer"]
    assert entries[1]["output_contract"] == {"files": ["src/solution.py"], "score": "int"}


def test_the_seed_workflow_has_no_structure_and_passes_only_loose_limits() -> None:
    seed = seed_workflow()
    assert not seed.has_structure
    assert ORCHESTRATOR_ID not in seed.render()
    with pytest.raises(WorkflowError, match="output_contract"):
        seed.validate(LIMITS)
    seed.validate(WorkflowLimits(require_contracts=False, require_hops=False))


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (lambda d: d["agents"].clear(), "0 subagents"),
        (lambda d: d["agents"][0].update(agent_id="Bad Id"), "snake_case"),
        (lambda d: d["agents"][1].update(agent_id="agent_engineer"), "unique"),
        (lambda d: d["agents"][0].update(role=""), "no role"),
        (lambda d: d["agents"][0].update(instruction=""), "no instruction"),
        (lambda d: d["agents"][0].pop("output_contract"), "no output_contract"),
        (lambda d: d.update(hops=["agent_engineer", "agent_ghost"]), "unknown agents"),
        (lambda d: d.update(hops=["agent_engineer"]), "does not contain: agent_reviewer"),
        (lambda d: d.update(hops=[]), "hops is empty"),
        (lambda d: d["agents"][0].update(instruction="x" * 5000), "too long"),
    ],
)
def test_the_guardrails_refuse_a_broken_proposal(change, message) -> None:
    data = proposal(1, 1)
    change(data)
    with pytest.raises(WorkflowError, match=message):
        Workflow.from_dict(data, LIMITS)


def test_the_guardrails_limit_the_number_of_agents_and_hops() -> None:
    agents = tuple(Subagent(f"agent_{i}", "Role", "Do it.", "result") for i in range(9))
    workflow = Workflow(agents=agents, hops=tuple(a.agent_id for a in agents))
    with pytest.raises(WorkflowError, match="9 subagents"):
        workflow.validate(LIMITS)
    long = Workflow(agents=agents[:2], hops=("agent_0", "agent_1") * 20)
    with pytest.raises(WorkflowError, match="40 entries"):
        long.validate(LIMITS)


def test_extract_json_reads_text_around_the_json() -> None:
    assert extract_json('Sure. {"a": 1} Hope it helps.') == {"a": 1}
    assert extract_json('x [1] then {"agents": []} then [{"agent_id": "a"}]') == [1]
    with pytest.raises(WorkflowError):
        extract_json("no json here {broken")


def test_edit_size_is_zero_for_equal_workflows_and_grows_with_the_change() -> None:
    a = parse_workflow(json.dumps(proposal(1, 1)))
    b = parse_workflow(json.dumps(proposal(1, 2)))
    assert edit_size(a, a) == 0.0
    assert 0.0 < edit_size(a, b) < 0.2
    assert edit_size(seed_workflow(), a) > 0.5
    assert a.fingerprint != b.fingerprint
    assert "version 2" in workflow_diff(a, b)


def test_compose_prompt_joins_task_workflow_and_directive() -> None:
    workflow = parse_workflow(json.dumps(proposal(1, 1)))
    assert compose_prompt(" Task. ", None, None) == "Task."
    full = compose_prompt("Task.", workflow, TEACHER_DIRECTIVE)
    assert full.startswith("Task.\n\nCreate an agent team")
    assert full.endswith("status, and what you verified.")


def test_the_teacher_directive_is_the_text_of_the_paper() -> None:
    assert TEACHER_DIRECTIVE.startswith(
        "## Execution requirements for the agent team (mandatory)\n\n1. Run the team for real."
    )
    for number in range(1, 8):
        assert f"\n{number}. " in TEACHER_DIRECTIVE
    assert 'through the `agent` tool (subagent_type "general-purpose")' in TEACHER_DIRECTIVE
    assert "`run_in_background: false`" in TEACHER_DIRECTIVE
    # The generic directive has the same rules 2 to 7 and its own first rule.
    assert GENERIC_DIRECTIVE.split("\n2. ", 1)[1] == TEACHER_DIRECTIVE.split("\n2. ", 1)[1]
    assert "Choose three to six specialist roles" in GENERIC_DIRECTIVE


def test_the_optimization_prompt_has_the_parts_of_x_opt() -> None:
    best = parse_workflow(json.dumps(proposal(2, 1)))
    prompt = optimization_prompt("Find a signal.", best, best, ["Iteration 1: kept."], LIMITS)
    for heading in (
        "# Task",
        "# Current best workflow",
        "# Most recent workflow",
        "# Evaluator feedback history",
        "# Structure emphasis",
        "# Guardrails",
        "# Output",
    ):
        assert heading in prompt
    assert "The most recent workflow is the current best workflow." in prompt
    assert "Iteration 1: kept." in prompt
    assert "# Correction" not in prompt
    corrected = optimization_prompt("T", best, seed_workflow(), [], LIMITS, correction="no hops")
    assert "Your last response was refused: no hops" in corrected
    assert "No feedback yet." in corrected


def test_the_evaluation_prompt_shows_the_two_workspaces_in_their_order() -> None:
    prompt = evaluation_prompt("Task text", "DIGEST-ONE", "DIGEST-TWO")
    assert prompt.index("# Workspace A") < prompt.index("DIGEST-ONE") < prompt.index("DIGEST-TWO")
    assert prompt.rstrip().endswith("VERDICT: TIE")


def test_tasks_load_from_yaml_and_split(tmp_path) -> None:
    path = tmp_path / "tasks.yaml"
    path.write_text(
        "tasks:\n"
        "  - task_id: a\n    prompt: Do A.\n    deliverables: [report.md, results/m.json]\n"
        "  - task_id: b\n    prompt: Do B.\n    split: test\n    domain: finance\n"
    )
    tasks = load_tasks(path)
    train, test = split_tasks(tasks)
    assert [t.task_id for t in train] == ["a"]
    assert [t.task_id for t in test] == ["b"]
    assert Task.from_dict(tasks[0].to_dict()) == tasks[0]

    workspace = tmp_path / "ws"
    (workspace / "results").mkdir(parents=True)
    assert tasks[0].coverage(workspace) == 0.0
    (workspace / "report.md").write_text("x")
    assert tasks[0].coverage(workspace) == 0.5
    assert tasks[1].coverage(workspace) == 1.0


def test_tasks_refuse_duplicates_and_bad_names(tmp_path) -> None:
    path = tmp_path / "tasks.json"
    path.write_text(json.dumps([{"task_id": "a", "prompt": "x"}, {"task_id": "a", "prompt": "y"}]))
    with pytest.raises(ValueError, match="duplicate"):
        load_tasks(path)
    with pytest.raises(ValueError, match="without spaces"):
        Task("a b", "x")
    with pytest.raises(ValueError, match="split"):
        Task("a", "x", split="dev")
