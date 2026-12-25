import json
import re

import pytest
import yaml

from mass import cli
from mass.benchmark import (
    NO_ANSWER,
    NOT_RUN,
    exact_scorer,
    load_references,
    load_task_scores,
    read_answer,
    run_benchmark,
)
from mass.config import load_config
from mass.loop import MassRun
from mass.models import ModelSpec, TinkerModel
from mass.tasks import Task
from mass.testing import (
    BASE_MODEL,
    END,
    FakeServiceClient,
    PolicySamplingClient,
    first_user_message,
    team_policy,
    tool_call,
    tool_results,
)

# Two training tasks for the MASS round, and four held-out tasks with a short answer.
TASKS = [
    {"task_id": "fin", "prompt": "Backtest a signal.", "domain": "finance"},
    {"task_id": "rob", "prompt": "Plan a path.", "domain": "robotics"},
    {"task_id": "q1", "prompt": "QUIZ: add 1 and 10.", "split": "test", "domain": "easy"},
    {"task_id": "q2", "prompt": "QUIZ: add 2 and 10.", "split": "test", "domain": "easy"},
    {"task_id": "q3", "prompt": "QUIZ: add 3 and 10.", "split": "test", "domain": "hard"},
    {"task_id": "q9", "prompt": "QUIZ: add 9 and 10.", "split": "test", "domain": "hard"},
]
SEED = 5000  # external.seed: trial i samples with the seed 5000 + i - 1.
REFERENCES = {"q1": ["11"], "q2": ["12"], "q3": ["13"], "q9": ["19"]}


def _base_is_wrong(number: int, seed: int) -> bool:
    return (number + seed) % 2 == 1


def quiz_policy(prompt, params, *, trained: bool) -> str:
    """Answer a quiz task. The base model is wrong for some seeds, and it writes more text."""
    first, second = map(int, re.search(r"add (\d+) and (\d+)", first_user_message(prompt)).groups())
    if tool_results(prompt):
        return f"Done.{END}" if trained else f"{'I checked the sum again. ' * 12}Done.{END}"
    if first == 9 and not trained:
        return f"I cannot do this task.{END}"  # The base model writes no answer file.
    answer = first + second + (1 if not trained and _base_is_wrong(first, params.seed) else 0)
    return tool_call("write_file", path="answer.txt", content=f"{answer}\n")


class Models:
    """A model factory without the network. The trained model answers each quiz task."""

    def __init__(self) -> None:
        self.clients: dict[str, PolicySamplingClient] = {}

    def __call__(self, spec: ModelSpec, budget) -> TinkerModel:
        trained = spec.model.startswith("tinker://")
        team = team_policy(bonus=5 if trained else 0)

        def policy(prompt, params):
            if "QUIZ" in prompt:
                return quiz_policy(prompt, params, trained=trained)
            return team(prompt, params)

        client = PolicySamplingClient(policy, spec.base_model or spec.model)
        self.clients[spec.model] = client
        return TinkerModel(spec, budget=budget, sampling_client=client)

    @property
    def calls(self) -> int:
        return sum(client.calls for client in self.clients.values())


def _config_path(tmp_path):
    tmp_path.mkdir(parents=True, exist_ok=True)
    tasks = tmp_path / "tasks.yaml"
    tasks.write_text(yaml.safe_dump({"tasks": TASKS}))
    data = {
        "run_dir": str(tmp_path / "run"),
        "tasks": str(tasks),
        "model": {"model": BASE_MODEL},
        "generations": 1,
        "max_concurrency": 3,
        "search": {"iterations": 2},
        "collect": {"candidates": 4, "selected": 3},
        "sft": {"max_train_tokens": 5_000_000, "steps": 6, "eval_every": 3, "learning_rate": 3e-5},
    }
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(data))
    return path


@pytest.fixture(scope="module")
def trained(tmp_path_factory):
    """A run with the base model L0 and one trained model L1."""
    models = Models()
    config = load_config(_config_path(tmp_path_factory.mktemp("benchmark")))
    run = MassRun(config, service_client=FakeServiceClient(), model_factory=models)
    assert len(run.run()) == 2
    return run, models


def test_each_model_answers_the_held_out_tasks_with_matched_seeds(trained) -> None:
    run, models = trained
    report = run_benchmark(run, trials=3, references=REFERENCES)
    folder = run.run_dir / "benchmark"
    assert json.loads((folder / "report.json").read_text()) == report
    assert report["tasks"] == 4 and report["trials"] == 3 and report["unscored_tasks"] == 0
    assert report["groups"] == {"easy": 2, "hard": 2} and report["score_sources"] == ["exact"]
    assert list(report["models"]) == ["L0", "L1"] and report["seed"] == SEED

    rows = [json.loads(line) for line in (folder / "answers.jsonl").open()]
    assert len(rows) == 2 * 3 * 4
    # Trial i has the same seed for the two models.
    assert {(row["trial"], row["seed"]) for row in rows} == {
        (1, SEED),
        (2, SEED + 1),
        (3, SEED + 2),
    }
    for row in rows:
        number = int(row["task_id"][1:])
        if row["model"] == "L1":
            assert row["agent_answer"] == str(number + 10) and row["correct"] is True
        elif number == 9:
            # No answer file is a wrong answer, and the episode stays in the result.
            assert (row["answered"], row["correct"], row["status"]) == (False, False, "completed")
        else:
            wrong = _base_is_wrong(number, row["seed"])
            assert row["agent_answer"] == str(number + 10 + wrong) and row["correct"] is not wrong

    base, new = report["results"]["all"]["L0"], report["results"]["all"]["L1"]
    # L0: q1 and q3 are correct in trial 2, q2 is correct in trials 1 and 3, q9 is never correct.
    assert base["accuracy"]["trials"] == [0.25, 0.5, 0.25]
    assert base["accuracy"]["mean"] == pytest.approx(1 / 3)
    assert base["accuracy"]["std"] == pytest.approx(0.1443, abs=1e-4)
    assert new["accuracy"] == {"trials": [1.0, 1.0, 1.0], "mean": 1.0, "std": 0.0}
    assert (base["answered"], base["episodes"]) == (9, 12) and new["answered"] == 12
    # No episode got to its time limit. The report has a column for this number.
    assert base["timeouts"] == 0 and new["timeouts"] == 0
    # The trained model writes fewer tokens, so its score for each output token is higher.
    assert new["output_tokens_per_task"]["mean"] < base["output_tokens_per_task"]["mean"]
    ratio = (1.0 / new["output_tokens_per_task"]["mean"]) / (
        base["accuracy"]["mean"] / base["output_tokens_per_task"]["mean"]
    )
    assert new["score_per_output_token_vs_base"] == pytest.approx(ratio) and ratio > 3
    assert base["score_per_output_token_vs_base"] == pytest.approx(1.0)
    assert base["accuracy_vs_base"] is None
    difference = new["accuracy_vs_base"]
    assert difference["tasks"] == 4 and difference["difference"] == pytest.approx(2 / 3)
    assert 0 < difference["low"] <= difference["difference"] <= difference["high"] <= 1

    # The groups of the tasks have their own tables.
    assert report["results"]["easy"]["L0"]["accuracy"]["trials"] == [0.5, 0.5, 0.5]
    assert report["results"]["hard"]["L0"]["accuracy"]["trials"] == [0.0, 0.5, 0.0]
    text = (folder / "report.md").read_text()
    assert "| L0 | 33.3 ± 14.4 |" in text and "| L1 | 100.0 ± 0.0 |" in text
    assert "+66.7" in text and "## hard (2 tasks, 2 with a score)" in text
    assert "| Answered | Timeouts |" in text and "| 9/12 | 0 |" in text

    # A second call does not sample again.
    calls = models.calls
    assert run_benchmark(run, trials=3, references=REFERENCES) == report
    assert models.calls == calls


def test_the_files_of_answers_are_for_a_leaderboard(trained) -> None:
    run, _ = trained
    # Only one task has a public answer. The other tasks have no local score.
    all_ids = ["q0", "q1", "q2", "q3", "q9", "q10"]
    report = run_benchmark(run, trials=3, references={"q2": ["12"]}, all_task_ids=all_ids)
    assert report["unscored_tasks"] == 3
    assert report["results"]["all"]["L0"]["scored_tasks"] == 1
    assert report["results"]["all"]["L0"]["accuracy"]["trials"] == [1.0, 0.0, 1.0]
    assert "**3 tasks have no score.**" in (run.run_dir / "benchmark" / "report.md").read_text()

    folder = run.run_dir / "benchmark" / "submissions"
    assert sorted(p.name for p in folder.iterdir()) == [
        f"L{model}-trial{trial}.jsonl" for model in (0, 1) for trial in (1, 2, 3)
    ]
    rows = [json.loads(line) for line in (folder / "L0-trial2.jsonl").open()]
    assert all(set(row) == {"task_id", "agent_answer"} for row in rows)
    answers = {row["task_id"]: row["agent_answer"] for row in rows}
    # A row for each task of the benchmark: the tasks of the run, and the other tasks.
    assert answers == {
        "q1": "11", "q2": "13", "q3": "13", "q9": NO_ANSWER, "q0": NOT_RUN, "q10": NOT_RUN,
    }  # fmt: skip
    assert all(isinstance(value, str) and value for value in answers.values())

    # The leaderboard gives a score for each task of one file. It has priority.
    scores = {"L0-trial2": {"q1": False, "q2": True, "q3": False, "q9": False}}
    report = run_benchmark(run, trials=3, references={"q2": ["12"]}, task_scores=scores)
    assert report["score_sources"] == ["exact", "leaderboard"]
    assert report["results"]["all"]["L0"]["accuracy"]["trials"] == [1.0, 0.25, 1.0]
    assert report["results"]["all"]["L0"]["scored_tasks"] == 4


def test_the_benchmark_can_run_other_tasks_with_another_scorer(trained) -> None:
    run, _ = trained
    tasks = [Task("d1", "QUIZ: add 4 and 10.", split="test", domain="dev")]
    references = {"d1": ["The answer is 14 EUR.", "fourteen"]}
    report = run_benchmark(
        run, tasks=tasks, trials=1, name="dev", scorer="dabstep", references=references
    )
    assert (run.run_dir / "dev" / "L1" / "d1" / "rollout00" / "workspace" / "answer.txt").is_file()
    assert report["tasks"] == 1 and list(report["results"]) == ["all"]
    # The scorer of DABstep reads the number in a text. The exact scorer does not.
    assert report["results"]["all"]["L1"]["accuracy"] == {"trials": [1.0], "mean": 1.0, "std": None}
    exact = run_benchmark(run, tasks=tasks, trials=1, name="dev", references=references)
    assert exact["results"]["all"]["L1"]["accuracy"]["mean"] == 0.0

    with pytest.raises(ValueError, match="unknown scorer"):
        run_benchmark(run, scorer="fuzzy")
    with pytest.raises(ValueError, match="trials must be 1 or more"):
        run_benchmark(run, trials=0)
    with pytest.raises(ValueError, match="no task to run"):
        run_benchmark(run, tasks=[])


def test_an_episode_with_a_failed_model_call_is_not_a_wrong_answer(trained) -> None:
    run, models = trained
    tasks = [
        Task("e1", "QUIZ: add 5 and 10.", split="test"),
        Task("e2", "QUIZ: add 6 and 10.", split="test"),
    ]
    references = {"e1": ["15"], "e2": ["16"]}
    client = models.clients[run.model_specs[1].model]
    working = client.policy

    def outage(prompt, params):
        if "add 6 and 10" in prompt:
            raise ConnectionError("the service is not available")
        return working(prompt, params)

    client.policy = outage
    try:
        report = run_benchmark(run, tasks=tasks, trials=1, name="outage", references=references)
    finally:
        client.policy = working
    # The failed episode has no score. It is not a wrong answer of the trained model.
    assert report["failed_episodes"] == 1 and report["unscored_tasks"] == 0
    summary = report["results"]["all"]["L1"]
    assert (summary["errors"], summary["scored_tasks"]) == (1, 1)
    assert summary["accuracy"]["trials"] == [1.0]
    text = (run.run_dir / "outage" / "report.md").read_text()
    assert "**The measurement is not complete: 1 episodes ended with an error" in text
    rows = [json.loads(line) for line in (run.run_dir / "outage" / "answers.jsonl").open()]
    failed = [row for row in rows if row["status"] == "error"]
    assert len(failed) == 1
    assert (failed[0]["model"], failed[0]["task_id"], failed[0]["correct"]) == ("L1", "e2", None)

    # The next call executes only the failed episode again.
    calls = models.calls
    report = run_benchmark(run, tasks=tasks, trials=1, name="outage", references=references)
    assert report["failed_episodes"] == 0 and models.calls == calls + 2
    assert report["results"]["all"]["L1"]["accuracy"]["trials"] == [1.0]
    assert report["results"]["all"]["L1"]["scored_tasks"] == 2
    assert "not complete" not in (run.run_dir / "outage" / "report.md").read_text()


def test_answers_and_references_are_read_from_files(tmp_path) -> None:
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    assert read_answer(workspace) == ""
    (workspace / "answer.txt").write_text("  NL \n")
    assert read_answer(workspace) == "NL"
    (workspace / "result.txt").write_text("x" * 9000)
    assert len(read_answer(workspace, "result.txt")) == 4000
    # A link is not an answer: it can go to a file that is not in the workspace.
    (tmp_path / "secret.txt").write_text("42")
    (workspace / "link.txt").symlink_to(tmp_path / "secret.txt")
    assert read_answer(workspace, "link.txt") == ""

    assert exact_scorer(" Not  Applicable ", "not applicable") and not exact_scorer("11", "11.0")

    references = tmp_path / "references.jsonl"
    references.write_text(
        '{"task_id": 5, "answer": "NL"}\n{"task_id": "5", "answer": "nl"}\n'
        '{"task_id": "70", "answer": ""}\n'
    )
    assert load_references([references]) == {"5": ["NL", "nl"], "70": [""]}
    scores = tmp_path / "scores.jsonl"
    scores.write_text(
        '{"submission_id": "a", "task_id": "5", "score": true, "level": "easy"}\n'
        '{"submission_id": "a", "task_id": "70", "score": false, "level": "easy"}\n'
    )
    assert load_task_scores(scores) == {"5": True, "70": False}
    with pytest.raises(FileNotFoundError, match="does not exist"):
        load_references([tmp_path / "missing.jsonl"])
    with pytest.raises(FileNotFoundError, match="does not exist"):
        load_task_scores(tmp_path / "missing.jsonl")


def test_the_benchmark_command_scores_a_run(tmp_path, monkeypatch, capsys) -> None:
    models = Models()
    config_path = _config_path(tmp_path)

    def make_run(config):
        return MassRun(config, service_client=FakeServiceClient(), model_factory=models)

    monkeypatch.setattr(cli, "MassRun", make_run)
    make_run(load_config(config_path)).run()

    dev = tmp_path / "dev.yaml"
    dev.write_text(
        yaml.safe_dump(
            {"tasks": [{"task_id": "d2", "prompt": "QUIZ: add 2 and 5.", "split": "test"}]}
        )
    )
    references = tmp_path / "references.jsonl"
    references.write_text('{"task_id": "d2", "answer": "7"}\n')
    arguments = [
        "benchmark", str(config_path), "--tasks", str(dev), "--name", "dev", "--trials", "2",
        "--references", str(references), "--scorer", "dabstep",
    ]  # fmt: skip
    assert cli.main(arguments) == 0
    output = capsys.readouterr().out
    assert "# Benchmark report" in output and "| L1 | 100.0 ± 0.0 |" in output
    assert "| L0 | 50.0 ± 70.7 |" in output  # Seed 5000 is correct and seed 5001 is wrong.

    # The scores of the leaderboard for one file of answers, and all task IDs.
    scores = tmp_path / "scores.jsonl"
    scores.write_text('{"task_id": "d2", "score": false}\n')
    ids = tmp_path / "ids.txt"
    ids.write_text("d1\nd2\nd3\n")
    more = ["--task-scores", f"L1-trial1={scores}", "--all-task-ids", str(ids)]
    assert cli.main([*arguments, *more]) == 0
    assert "| L1 | 50.0 ± 70.7 |" in capsys.readouterr().out
    submission = tmp_path / "run" / "dev" / "submissions" / "L1-trial1.jsonl"
    assert [json.loads(line)["task_id"] for line in submission.open()] == ["d2", "d1", "d3"]
    assert cli.main([*arguments, "--task-scores", "no-file"]) == 1
    assert "--task-scores needs NAME=FILE" in capsys.readouterr().err
