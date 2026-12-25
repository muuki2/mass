import hashlib
import json

import pytest

from mass.benchmarks import dabstep
from mass.benchmarks.dabstep import Question
from mass.benchmarks.dabstep_scorer import question_scorer
from mass.tasks import load_tasks

# The test cases of the scorer of the DABstep leaderboard
# (dabstep_benchmark/tests/test_scorer.py, CC BY 4.0, Egg et al. 2025).
OFFICIAL_CASES = [
    # Numbers.
    ("42", "42", True),
    ("$42.00", "42", True),
    ("43", "42", False),
    ("10,765", "10765", True),
    ("22520", "22520", True),
    # Strings.
    ("hello world", "Hello World", True),
    (" sea  gull ", "seagull", True),
    ("hello", "world", False),
    ("Other", "Other", True),
    ("", "Inditex", False),
    (" ", "Inditex", False),
    ("The average transaction amount is 91.85 EUR.", "91.852", True),
    ("The top 2 merchants account for approx 59.96% of all transactions.", "0.5996", False),
    ("Netherlands", "NL", False),
    ("", "", True),
    # Lists.
    ("1, 2, 3", "1,2,3", True),
    ("apple; banana; cherry", "apple;banana;cherry", True),
    ("1, 2", "1, 2, 3", False),
    ("apple; banana", "apple; banana; cherry", False),
    ("uber, spotify, nike, netflix, inditex", "Nike, Netflix, Uber, Inditex, Spotify", True),
    ("a, b, c", "['a', 'b', 'c']", True),
    (
        "C: 69.36, F: 77.90, B: 86.22, A: 87.79, D: 94.34, G: 115.23",
        "[C: 69.36, F: 77.9, B: 86.22, A: 87.79, D: 94.34, G: 115.23]",
        True,
    ),
    (
        "[BE: 85.3, IT: 93.82, FR: 98.57, NL: 99.87, LU: 111.42, SE: 114.36, ES: 134.41, "
        "GR: 169.92, ]",
        "BE: 85.3, IT: 93.82, FR: 98.57, NL: 99.87, LU: 111.42, SE: 114.36, ES: 134.41, GR: 169.92",
        True,
    ),
    ("42, hello", "42, hello", True),
    ("42, world", "42, hello", False),
    ("64", "64, 53, 454, 231, 473, 381", False),
    # Numbers that are near.
    ("3.14", "3.1483", False),
    ("3.14", "3.20", False),
    ("1", "1.0", True),
    ("1.0", "1", True),
    ("0.731495413640441", "0.731495", True),
    ("C", "C) both ip_address and email_address", True),
    ("0.36706256984345176", "0.3670625698434518", True),
    ("$0.10", "$0.10 per retry", True),
    ("D", "D) Apples", True),
    ("D", "A) Oranges", False),
    ("25.0", "0.250", False),
    ("5.760000", "5.715872", False),
    ("8.68000000000000", "8.66999999999916", False),
    # Percentages.
    ("73.15%", "73.1495", True),
    ("42%", "42", True),
    ("30%", "30.1", False),
    ("25", "25%", True),
    ("100%", "100", True),
    ("0.1%", "0.1", True),
    ("73%", "74", False),
    ("90%", "89.99971063977545", True),
    ("7.79%", "7.787407043027865", True),
]


@pytest.mark.parametrize(("answer", "reference", "expected"), OFFICIAL_CASES)
def test_the_scorer_gives_the_results_of_the_leaderboard(answer, reference, expected) -> None:
    assert question_scorer(answer, reference) is expected


def test_the_scorer_accepts_the_public_answers_of_the_developer_set() -> None:
    # Three answers of the developer set, in the form of the guidelines and in a near form.
    assert question_scorer("nl", "NL")
    assert question_scorer("B. BE", "B. BE") and not question_scorer("A. NL", "B. BE")
    assert question_scorer("0.12013", "0.120132") and not question_scorer("0.13", "0.120132")
    assert question_scorer("2, 1, 5", "1, 2, 5") and not question_scorer("1, 2", "1, 2, 5")
    assert question_scorer("E:13.57", "E:13.57") and not question_scorer("E:14.57", "E:13.57")


# The split ---------------------------------------------------------------------

MERCHANTS = ["Belles_cookbook_store", "Rafa_AI", "Crossfit_Hanna", "Golfclub_Baron_Friso"]
MONTHS = ["January", "March", "June", "October", "December"]
CORE = [
    "What are the total fees (in euros) that {merchant} paid in {month} 2023?",
    "What are the total fees (in euros) that {merchant} paid in 2023?",
    "What is the fee ID or IDs that apply to account_type = {letter} and aci = {letter}?",
    "For a credit transaction of {number} euros on NexPay, what would be the most expensive "
    "Authorization Characteristics Indicator (ACI)?",
    "In {month} 2023 what delta would {merchant} pay if the relative fee of the fee with "
    "ID={number} changed to 99?",
    "During 2023, imagine if the Fee with ID {number} was only applied to account type "
    "{letter}, which merchants would have been affected by this change?",
    "Which card scheme has the highest average fraud rate in {month} for {merchant}?",
    "What is the most expensive MCC for a transaction of {number} euros, in general?",
]


def _questions() -> list[Question]:
    questions = []
    number = 1000
    for core in CORE:
        for merchant in MERCHANTS:
            for month in MONTHS:
                number += 1
                text = core.format(
                    merchant=merchant, month=month, letter="DRHFS"[number % 5], number=number
                )
                questions.append(Question(str(number), text, "Answer must be a number.", "hard"))
    for index in range(40):
        text = f"Easy question {index}: which column is number {index * 7 % 13}?"
        questions.append(Question(str(index + 1), text, "Answer must be a name.", "easy"))
    return questions


def test_a_template_has_no_parameters() -> None:
    first = dabstep.template("What are the total fees (in euros) that Rafa_AI paid in March 2023?")
    second = dabstep.template(
        "What are the total fees (in euros) that Belles_cookbook_store paid in June 2022?"
    )
    assert first == second
    assert first == "what are the total fees (in euros) that <merchant> paid in <month> <n>?"
    other = dabstep.template("What is the fee ID that applies to account_type = R and aci = B?")
    assert other == "what is the fee id that applies to account_type = <a> and aci = <a>?"


def test_the_questions_of_one_core_question_are_one_family() -> None:
    groups = dabstep.families(_questions()[: 20 * len(CORE)])
    # The question for a month and the question for a year are one family.
    assert len(groups) == len(CORE) - 1
    assert sorted(len(ids) for ids in groups.values()) == [20] * (len(CORE) - 2) + [40]
    assert sum(len(ids) for ids in groups.values()) == 20 * len(CORE)


def test_the_split_keeps_families_out_of_the_training_tasks() -> None:
    questions = _questions()
    dev = ["1003", "5"]
    sizes = {"train": 12, "easy": 10, "hard_seen": 8, "hard_unseen": 9}
    split = dabstep.make_split(questions, dev, seed=3, **sizes)
    assert split == dabstep.make_split(questions, dev, seed=3, **sizes)  # The same seed.
    assert split.train != dabstep.make_split(questions, dev, seed=4, **sizes).train

    groups = {"train": split.train, **split.held_out}
    assert {name: len(ids) for name, ids in groups.items()} == sizes
    everything = [task_id for ids in groups.values() for task_id in ids]
    assert len(everything) == len(set(everything))  # No task is in two groups.
    assert not set(everything) & set(dev) and split.dev == ("5", "1003")

    level = {item.task_id: item.level for item in questions}
    assert {level[i] for i in split.held_out["easy"]} == {"easy"}
    assert {level[i] for i in (*split.train, *split.held_out["hard_seen"])} == {"hard"}

    hard = dabstep.families(item for item in questions if item.level == "hard")
    family = {task_id: key for key, ids in hard.items() for task_id in ids}
    training = {family[task_id] for task_id in split.train}
    assert {family[task_id] for task_id in split.held_out["hard_seen"]} <= training
    assert not {family[task_id] for task_id in split.held_out["hard_unseen"]} & training
    pools = {key: value["pool"] for key, value in split.family_pools.items()}
    assert {key for key, pool in pools.items() if pool == "train"} >= training
    # Each training family gives approximately the same number of training tasks.
    counts = [sum(1 for t in split.train if family[t] == key) for key in training]
    assert max(counts) - min(counts) <= 1

    with pytest.raises(ValueError, match="easy tasks"):
        dabstep.make_split(questions, train=4, easy=99, hard_seen=2, hard_unseen=2)
    with pytest.raises(ValueError, match="hard tasks in the training families"):
        dabstep.make_split(questions, train=500, easy=1, hard_seen=2, hard_unseen=2)


# The files -------------------------------------------------------------------


def _fetch(files):
    requested = []

    def fetch(url: str) -> bytes:
        requested.append(url)
        return files[url.rsplit("/", 1)[-1]]

    return fetch, requested


def _dataset_files() -> dict[str, bytes]:
    questions = _questions()
    all_rows = [
        {"task_id": q.task_id, "question": q.question, "guidelines": q.guidelines,
         "level": q.level, "answer": ""}
        for q in questions
    ]  # fmt: skip
    dev_rows = [
        {**all_rows[0], "answer": "SECRET-ANSWER-1"},
        {"task_id": "9001", "question": "A developer question?", "guidelines": "A word.",
         "level": "easy", "answer": "SECRET-ANSWER-2"},
    ]  # fmt: skip
    files = {name: f"content of {name}\n".encode() for name in dabstep.CONTEXT_FILES}
    files["all.jsonl"] = "".join(json.dumps(row) + "\n" for row in all_rows).encode()
    files["dev.jsonl"] = "".join(json.dumps(row) + "\n" for row in dev_rows).encode()
    return files


def test_prepare_writes_the_tasks_without_the_answers(tmp_path) -> None:
    fetch, requested = _fetch(_dataset_files())
    sizes = {"train": 12, "easy": 10, "hard_seen": 8, "hard_unseen": 9}
    split = dabstep.prepare(
        tmp_path, context_dir="/work/data/context", revision="test", fetch=fetch, seed=1, **sizes
    )
    assert len(requested) == 9 and all("/resolve/test/data/" in url for url in requested)
    assert (tmp_path / "context" / "manual.md").read_text() == "content of manual.md\n"

    tasks = load_tasks(tmp_path / "tasks.yaml")
    assert [t.task_id for t in tasks if t.split == "train"] == list(split.train)
    assert {t.domain for t in tasks} == {"hard_train", "easy", "hard_seen", "hard_unseen"}
    assert sum(1 for t in tasks if t.split == "test") == 27
    task = tasks[0]
    assert task.deliverables == ("answer.txt",)
    assert "data directory: `/work/data/context`" in task.prompt
    assert "Here is the question you need to answer: " in task.prompt
    assert "guidelines you MUST follow" in task.prompt and "Answer must be a number." in task.prompt
    assert "manual.md, merchant_category_codes.csv" in task.prompt
    assert "to the file `answer.txt` in your workspace" in task.prompt

    # The developer set has public answers. They are in the references file only.
    dev = load_tasks(tmp_path / "dev.yaml")
    assert [(t.task_id, t.split, t.domain) for t in dev] == [
        ("9001", "test", "dev_easy"),
        ("1001", "test", "dev_hard"),
    ]
    references = [json.loads(line) for line in (tmp_path / "dev_references.jsonl").open()]
    assert references == [
        {"task_id": "1001", "answer": "SECRET-ANSWER-1"},
        {"task_id": "9001", "answer": "SECRET-ANSWER-2"},
    ]
    for name in ("tasks.yaml", "dev.yaml", "split.json", "task_ids.txt"):
        assert "SECRET-ANSWER" not in (tmp_path / name).read_text()
    # A task of the developer set is not a training task and not a held-out task.
    assert "1001" not in {t.task_id for t in tasks}
    assert len((tmp_path / "task_ids.txt").read_text().split()) == 200
    saved = json.loads((tmp_path / "split.json").read_text())
    assert saved["train"] == list(split.train) and saved["revision"] == "test"
    assert saved["context_dir"] == "/work/data/context" and saved["dev"] == ["1001", "9001"]


def test_download_compares_each_file_with_its_checksum(tmp_path, monkeypatch) -> None:
    files = _dataset_files()
    fetch, requested = _fetch(files)
    # The files of the fixed revision have fixed checksums. Other content is an error.
    with pytest.raises(ValueError, match="has the SHA-256"):
        dabstep.download(tmp_path / "wrong", fetch=fetch)
    assert not (tmp_path / "wrong" / "tasks" / "all.jsonl").exists()

    checksums = {
        name: hashlib.sha256(files[name.rsplit("/", 1)[-1]]).hexdigest() for name in dabstep._SHA256
    }
    monkeypatch.setattr(dabstep, "_SHA256", checksums)
    requested.clear()
    assert dabstep.download(tmp_path / "data", fetch=fetch) == checksums
    assert len(requested) == 9
    # A file with the correct checksum is not downloaded again. A changed file is.
    (tmp_path / "data" / "context" / "manual.md").write_text("changed")
    requested.clear()
    dabstep.download(tmp_path / "data", fetch=fetch)
    assert [url.rsplit("/", 1)[-1] for url in requested] == ["manual.md"]
    assert (tmp_path / "data" / "context" / "manual.md").read_bytes() == files["manual.md"]
