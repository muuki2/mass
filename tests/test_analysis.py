import json

import numpy as np
import pytest

from mass.analysis import (
    COMPONENTS,
    Behavior,
    audit_events,
    embed_workflows,
    hashing_embedder,
    information_report,
    task_information,
    total_correlation,
)
from mass.analysis.infoflow import permutation_adjusted, whiten
from mass.testing import proposal
from mass.workflow import Subagent, Workflow, parse_workflow, seed_workflow


def _events(*rows):
    return [
        {"seq": seq, "actor": actor, "tool": tool, "path": path, "ok": ok}
        for seq, (actor, tool, path, ok) in enumerate(rows)
    ]


def test_a_handoff_needs_a_writer_that_returned_and_a_different_reader() -> None:
    behavior = audit_events(
        _events(
            ("worker-01", "write_file", "src/env.py", True),
            ("worker-01", "return", "", True),
            ("worker-02", "read_file", "./src/env.py", True),
            ("worker-02", "return", "", True),
        )
    )
    assert behavior == Behavior(delegation=True, handoff=True, worker_returns=2)


def test_reads_that_are_not_handoffs() -> None:
    # The writer did not return. The reader is the writer. The reader is the orchestrator.
    # The file is not Python code. The read failed.
    for rows in (
        [("worker-01", "write_file", "a.py", True), ("worker-02", "read_file", "a.py", True)],
        [("worker-01", "write_file", "a.py", True), ("worker-01", "return", "", True),
         ("worker-01", "read_file", "a.py", True)],
        [("worker-01", "write_file", "a.py", True), ("worker-01", "return", "", True),
         ("orchestrator", "read_file", "a.py", True)],
        [("worker-01", "write_file", "a.json", True), ("worker-01", "return", "", True),
         ("worker-02", "read_file", "a.json", True)],
        [("worker-01", "write_file", "a.py", True), ("worker-01", "return", "", True),
         ("worker-02", "read_file", "a.py", False)],
    ):  # fmt: skip
        assert not audit_events(_events(*rows)).handoff


def test_the_producer_must_be_the_last_writer_of_the_file() -> None:
    behavior = audit_events(
        _events(
            ("worker-01", "write_file", "a.py", True),
            ("worker-01", "return", "", True),
            ("orchestrator", "edit_file", "a.py", True),
            ("worker-02", "read_file", "a.py", True),
        )
    )
    # The orchestrator changed the code of the worker: a main edit, and no handoff after it.
    assert behavior.main_edit and not behavior.handoff and not behavior.revision


def test_a_revision_is_a_change_of_the_code_of_a_worker_that_returned() -> None:
    behavior = audit_events(
        _events(
            ("worker-01", "write_file", "a.py", True),
            ("worker-01", "return", "", True),
            ("worker-02", "edit_file", "a.py", True),
            ("worker-02", "return", "", True),
            ("worker-03", "read_file", "a.py", True),
        )
    )
    assert behavior.revision and behavior.handoff and not behavior.main_edit
    own = audit_events(
        _events(("worker-01", "write_file", "a.py", True), ("worker-01", "edit_file", "a.py", True))
    )
    assert own == Behavior()


def test_a_worker_without_a_report_is_not_a_delegation() -> None:
    assert not audit_events(_events(("worker-01", "return", "", False))).delegation
    assert audit_events([]) == Behavior()


# Workflow information --------------------------------------------------------


def test_the_hashing_embedder_gives_unit_rows_that_depend_on_the_text() -> None:
    embed = hashing_embedder(64)
    rows = embed(["train a model", "train a model", "write the report", ""])
    assert rows.shape == (4, 64)
    assert np.allclose(np.linalg.norm(rows[:3], axis=1), 1.0)
    assert np.array_equal(rows[0], rows[1]) and not np.allclose(rows[0], rows[2])
    assert not rows[3].any()


def test_whiten_gives_uncorrelated_columns_with_unit_variance() -> None:
    rng = np.random.default_rng(0)
    data = rng.normal(size=(200, 6)) @ rng.normal(size=(6, 30))
    white = whiten(data, dim=10)
    assert white.shape == (200, 6)  # The data has six directions with variance.
    assert np.allclose(np.cov(white, rowvar=False), np.eye(6), atol=1e-8)
    assert whiten(np.ones((5, 3)), dim=2).shape == (5, 0)


def test_task_information_is_high_for_a_component_that_depends_on_the_task() -> None:
    rng = np.random.default_rng(1)
    task = rng.normal(size=(400, 4))
    dependent = task @ rng.normal(size=(4, 4)) + 0.1 * rng.normal(size=(400, 4))
    independent = rng.normal(size=(400, 4))
    assert task_information(dependent, task) > 1.0  # The shrinkage limits the estimate.
    assert task_information(independent, task) < 0.1
    assert task_information(dependent, task) == pytest.approx(task_information(task, dependent))
    assert task_information(np.zeros((10, 0)), task[:10]) == 0.0


def test_task_information_agrees_with_the_canonical_correlations() -> None:
    rng = np.random.default_rng(2)
    task = rng.normal(size=(5000, 1))
    rho = 0.8
    component = rho * task + np.sqrt(1 - rho**2) * rng.normal(size=(5000, 1))
    expected = -0.5 * np.log(1 - rho**2)
    assert task_information(component, task, shrinkage=0.0) == pytest.approx(expected, abs=0.03)


def test_total_correlation_measures_the_overlap_of_the_components() -> None:
    rng = np.random.default_rng(3)
    blocks = [rng.normal(size=(500, 3)) for _ in range(4)]
    assert total_correlation(blocks) < 0.1
    shared = rng.normal(size=(500, 3))
    redundant = [shared + 0.2 * rng.normal(size=(500, 3)) for _ in range(4)]
    assert total_correlation(redundant) > 5.0
    assert total_correlation(blocks[:1]) == 0.0


def test_the_permutation_adjustment_removes_the_estimate_of_independent_data() -> None:
    rng = np.random.default_rng(4)
    task = rng.normal(size=(60, 3))
    component = rng.normal(size=(60, 3))

    def estimate(generator, rows, shuffled):
        chosen = task[rows]
        if shuffled:
            chosen = chosen[generator.permutation(len(rows))]
        return task_information(component[rows], chosen)

    adjusted = permutation_adjusted(estimate, 60, sample_size=50, repetitions=100)
    assert abs(adjusted) < 0.05


def _workflows(count: int = 8) -> tuple[dict[str, Workflow], dict[str, str]]:
    topics = ["bond yields", "protein folding", "robot arms", "weather maps", "chess openings",
              "sound waves", "graph search", "image noise"]  # fmt: skip
    workflows, prompts = {}, {}
    for index, topic in enumerate(topics[:count]):
        task_id = f"task{index}"
        prompts[task_id] = f"Study {topic} and write a report about {topic}."
        agents = tuple(
            Subagent(
                agent_id=f"agent_{name}",
                role=f"{name.title()} Specialist",  # The roles are general.
                instruction=f"Do the {name} step with care.",
                output_contract=json.dumps({f"{topic} {name} result": "float", "status": "str"}),
            )
            for name in ("data", "model", "report")
        )
        hops = ("agent_data", "agent_model", "agent_report", "agent_model")[: 3 + index % 2]
        workflows[task_id] = Workflow(agents, hops)
    return workflows, prompts


def test_embed_workflows_has_one_row_for_each_subagent_with_structure() -> None:
    workflows, prompts = _workflows()
    workflows["seed"] = seed_workflow()  # No hops and no contracts: not in the analysis.
    prompts["seed"] = "A task."
    embeddings = embed_workflows(workflows, prompts, hashing_embedder(32), hop_anchors=4)
    assert embeddings.agents == 24 and "seed" not in embeddings.task_ids
    assert set(embeddings.components) == set(COMPONENTS)
    assert embeddings.components["role"].shape == (24, 32)
    assert embeddings.components["hop"].shape == (24, 4 * 32)
    # The subagents of one workflow have the same hop embedding and the same task embedding.
    assert np.array_equal(embeddings.components["hop"][0], embeddings.components["hop"][2])
    assert np.array_equal(embeddings.task[0], embeddings.task[1])
    assert not np.array_equal(embeddings.task[0], embeddings.task[3])


def test_the_report_finds_the_task_in_the_contracts_and_not_in_the_roles() -> None:
    workflows, prompts = _workflows()
    embeddings = embed_workflows(workflows, prompts, hashing_embedder(128))
    report = information_report(embeddings, dim=4, repetitions=20, seed=0)
    assert set(report) == {"unadjusted", "adjusted"}
    for part in report.values():
        assert set(part) == {*COMPONENTS, "tc", "tc_centered"}
        assert all(np.isfinite(value) for value in part.values())
    # The contracts name the topic of the task. The roles are the same for each task.
    assert report["unadjusted"]["contract"] > report["unadjusted"]["role"] + 0.5
    assert report["adjusted"]["contract"] > report["adjusted"]["role"]
    assert report["unadjusted"]["tc"] >= 0


def test_the_report_needs_four_subagents() -> None:
    workflows = {"a": parse_workflow(json.dumps(proposal(1, 1)))}
    embeddings = embed_workflows(workflows, {"a": "Task."}, hashing_embedder(16))
    assert embeddings.agents == 2
    with pytest.raises(ValueError, match="4 subagents"):
        information_report(embeddings)
