"""DABstep: tasks for a MASS experiment on a public data-analysis benchmark.

DABstep (Data Agent Benchmark for Multi-step Reasoning, Egg et al., 2025,
arXiv:2506.23719) has 450 questions about the payments data of Adyen. An agent
answers a question with code on seven data files and with their documentation.
Each answer is a short fact that a function can check
(:func:`mass.benchmarks.dabstep_scorer.question_scorer`). The benchmark is not
one of the benchmarks of the MASS paper.

This module prepares the benchmark for a MASS run:

* :func:`download` gets the questions and the data files from Hugging Face, at
  a fixed revision, and compares each file with its checksum.
* :func:`make_split` selects the training tasks and the held-out tasks. Most
  hard questions are the same core question with different parameters, for
  example a different merchant or month. Thus the function makes families of
  questions, and it keeps a part of the families out of the training tasks.
* :func:`build_tasks` makes the tasks of a run. The prompt is the task prompt
  of the benchmark, with the path of the data folder.

The answers of the 450 questions are not public. The leaderboard of the
benchmark scores a file of answers. Only the 10 questions of the developer set
have public answers. A MASS run needs no answers: it trains on its own
judgments. The answers are necessary only to score the held-out tasks.

The data of the benchmark has the license CC BY 4.0. This repository does not
contain it: :func:`prepare` downloads it.
"""

from __future__ import annotations

import hashlib
import json
import os
import random
import re
import urllib.parse
import urllib.request
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any

import yaml

from ..files import write_json
from ..tasks import Task

__all__ = [
    "ANSWER_FILE",
    "CONTEXT_FILES",
    "DATASET",
    "REVISION",
    "Question",
    "Split",
    "build_tasks",
    "download",
    "families",
    "load_questions",
    "make_split",
    "prepare",
    "task_prompt",
    "template",
]

DATASET = "adyen/DABstep"
"""The dataset on Hugging Face."""

REVISION = "b4527b66d576cadefafbc3cad7c97088320d3f3c"
"""The commit of the dataset that :func:`download` gets (2026-12-25)."""

ANSWER_FILE = "answer.txt"
"""The file in the workspace that has the final answer of the agent."""

CONTEXT_FILES = (
    "acquirer_countries.csv",
    "fees.json",
    "manual.md",
    "merchant_category_codes.csv",
    "merchant_data.json",
    "payments-readme.md",
    "payments.csv",
)
"""The data files and the documentation of the benchmark."""

_SHA256 = {
    "data/tasks/all.jsonl": "d776385abe09ff89ed3263bd47c90fa0f060680c0d2ef04a83485fa4b6f2512c",
    "data/tasks/dev.jsonl": "c1da755a6fe9cb538fc84719f51e1db0bff0190a1d6905767ac18c755e66a07b",
    "data/context/acquirer_countries.csv": (
        "6744cf1962e4b5086342821e627f4557c32f06c3c58e8b0ff3b449dcc634f37f"
    ),
    "data/context/fees.json": "9a833666ae9be5a8e756dd1fe076c72e7c502d64161315ffa8fee9e5bf2599dc",
    "data/context/manual.md": "bb7f4ca6fdc759af1f480702b3a3b12e17e9293b0d38a1dbfbbc8ffc1e572d2c",
    "data/context/merchant_category_codes.csv": (
        "83247d79f5ddcdd180e02f184b644f4912731942a2fc58d91f2a06b911d04b41"
    ),
    "data/context/merchant_data.json": (
        "f158e834de27ee8407e99d9c32da690357981d2770958fd302a9bb79ced83581"
    ),
    "data/context/payments-readme.md": (
        "8754b92d0b3127856ff72266ea482995d2a1f6a34d0a12732f7c26f527f2c4a5"
    ),
    "data/context/payments.csv": "5fbb26210a45427d7a6560cfab3a362a08e4067f27cd03695f211a51c47ffc25",
}

# The task prompt of the baseline agent of the benchmark for a chat model
# (`chat_llm_task_prompt` in baseline/prompts.py of the leaderboard, CC BY 4.0).
_BENCHMARK_PROMPT = """\
You are an expert data analyst and you will answer factoid questions by referencing files in \
the data directory: `{context_dir}`
Don't forget to reference any documentation in the data dir before answering a question.

Here is the question you need to answer: {question}

Here are the guidelines you MUST follow when answering the question above: {guidelines}

Before answering the question, reference any documentation in the data dir and leverage its \
information in your reasoning / planning."""

# What the agent of MASS must know in addition: the files, and where the answer goes.
_SCAFFOLD_PROMPT = """\
The data directory is read-only. It has these files: {files}.
Write your final answer, and only the final answer, to the file `{answer_file}` in your \
workspace. The text of the file must follow the guidelines above."""

_MONTHS = "january|february|march|april|may|june|july|august|september|october|november|december"
_SCHEMES = "NexPay|GlobalCard|SwiftCharge|TransactPlus"

Fetch = Callable[[str], bytes]
"""A function that gets the bytes of a URL."""


@dataclass(frozen=True)
class Question:
    """One question of the benchmark.

    Attributes:
        task_id: The ID of the benchmark, for example ``"1712"``.
        question: The question.
        guidelines: The format that the answer must have.
        level: ``"easy"`` or ``"hard"``.
        answer: The correct answer. It is empty for the 450 questions of the
            main set, whose answers are not public.
    """

    task_id: str
    question: str
    guidelines: str
    level: str
    answer: str = ""


def _fetch(url: str) -> bytes:
    request = urllib.request.Request(url, headers={"User-Agent": "mass-rsi"})
    with urllib.request.urlopen(request, timeout=120) as response:
        return bytes(response.read())


def download(
    directory: str | os.PathLike[str], *, revision: str = REVISION, fetch: Fetch | None = None
) -> dict[str, str]:
    """Get the questions and the data files of the benchmark.

    A file that the folder has already, with the correct checksum, is not
    downloaded again.

    Args:
        directory: The folder for the files. The questions go to ``tasks``, and
            the data files go to ``context``.
        revision: The commit of the dataset. Only :data:`REVISION` has
            checksums. For another revision, the function does not compare.
        fetch: A function that gets the bytes of a URL. The default uses the
            network.

    Returns:
        The SHA-256 of each file, by its path in the dataset.

    Raises:
        ValueError: If a file does not have its checksum.
    """
    root = Path(directory)
    get = fetch or _fetch
    digests: dict[str, str] = {}
    for name in _SHA256:
        target = root / name.removeprefix("data/")
        expected = _SHA256[name] if revision == REVISION else None
        if target.is_file() and expected is not None:
            digest = hashlib.sha256(target.read_bytes()).hexdigest()
            if digest == expected:
                digests[name] = digest
                continue
        url = (
            f"https://huggingface.co/datasets/{DATASET}/resolve/{revision}/"
            f"{urllib.parse.quote(name)}"
        )
        content = get(url)
        digest = hashlib.sha256(content).hexdigest()
        if expected is not None and digest != expected:
            raise ValueError(
                f"{name} of revision {revision} has the SHA-256 {digest}, not {expected}"
            )
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(content)
        digests[name] = digest
    return digests


def load_questions(path: str | os.PathLike[str]) -> list[Question]:
    """Read the questions of a JSONL file of the benchmark."""
    questions = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        questions.append(
            Question(
                task_id=str(row["task_id"]),
                question=str(row["question"]),
                guidelines=str(row.get("guidelines") or ""),
                level=str(row.get("level") or ""),
                answer=str(row.get("answer") or ""),
            )
        )
    return questions


def template(question: str) -> str:
    """Return a question without its parameters.

    The function replaces merchant names, months, card schemes, numbers and
    codes of one letter with markers. Two questions that are the same core
    question with different parameters get the same template.
    """
    text = re.sub(r"\b[A-Z][A-Za-z]+(?:_[A-Za-z0-9]+)+\b", "<merchant>", question)
    text = re.sub(rf"\b({_MONTHS})\b", "<month>", text, flags=re.IGNORECASE)
    text = re.sub(rf"\b({_SCHEMES})\b", "<scheme>", text)
    text = re.sub(r"\b\d+(?:st|nd|rd|th)\b", "<n>", text)
    text = re.sub(r"\d+(?:[.,]\d+)*", "<n>", text)
    text = re.sub(r"(account[ _]type(?: =)?) [A-Z]\b", r"\1 <a>", text)
    text = re.sub(r"(aci =) [A-Z]\b", r"\1 <a>", text)
    text = re.sub(r"MCC description: .*?, what", "MCC description: <mcc>, what", text)
    text = re.sub(r"grouped by \w+", "grouped by <column>", text)
    return re.sub(r"\s+", " ", text).strip().lower()


def _same_family(first: str, second: str) -> bool:
    """Return ``True`` if two templates are variants of one core question."""
    matcher = SequenceMatcher(None, first, second, autojunk=False)
    if matcher.ratio() >= 0.8:
        return True
    # Two wordings of one question have a long part in common, for example the
    # question for a month and the question for a year.
    longest = matcher.find_longest_match(0, len(first), 0, len(second))
    return longest.size >= 60


def families(questions: Iterable[Question]) -> dict[str, list[str]]:
    """Group questions into families of the same core question.

    Args:
        questions: The questions.

    Returns:
        The task IDs of each family, by the first template of the family in
        alphabetical sequence. The groups come from the text of the questions.
        They are an estimate: the benchmark does not publish its core
        questions.
    """
    items = list(questions)
    templates = sorted({template(item.question) for item in items})
    parent = {name: name for name in templates}

    def find(name: str) -> str:
        while parent[name] != name:
            parent[name] = parent[parent[name]]
            name = parent[name]
        return name

    for index, first in enumerate(templates):
        for second in templates[index + 1 :]:
            if _same_family(first, second):
                parent[find(second)] = find(first)

    groups: dict[str, list[str]] = {}
    for item in items:
        groups.setdefault(find(template(item.question)), []).append(item.task_id)
    return {key: groups[key] for key in sorted(groups)}


@dataclass(frozen=True)
class Split:
    """The tasks of an experiment.

    Attributes:
        seed: The seed of the selection.
        train: The hard tasks for the MASS round.
        held_out: The tasks for the measurement, by group:

            * ``"easy"``: easy tasks.
            * ``"hard_seen"``: hard tasks of the families that have training
              tasks. Each has parameters that no training task has.
            * ``"hard_unseen"``: hard tasks of the families that have no
              training task.
        dev: The tasks of the developer set, which have public answers. They
            are not in ``train`` and not in ``held_out``.
        family_pools: For each family of hard tasks: ``"train"`` or
            ``"held_out"``, and the number of its tasks.
    """

    seed: int
    train: tuple[str, ...]
    held_out: Mapping[str, tuple[str, ...]]
    dev: tuple[str, ...]
    family_pools: Mapping[str, Mapping[str, Any]] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Return a dict that you can write as JSON."""
        return {
            "dataset": DATASET,
            "revision": REVISION,
            "seed": self.seed,
            "train": list(self.train),
            "held_out": {group: list(ids) for group, ids in self.held_out.items()},
            "dev": list(self.dev),
            "family_pools": {key: dict(value) for key, value in self.family_pools.items()},
        }


def _round_robin(groups: Sequence[list[str]], count: int, what: str) -> list[str]:
    """Take ``count`` IDs from the groups, one from each group in turn."""
    selected: list[str] = []
    while len(selected) < count:
        took = False
        for group in groups:
            if group and len(selected) < count:
                selected.append(group.pop())
                took = True
        if not took:
            raise ValueError(f"the benchmark has only {len(selected)} {what}, not {count}")
    return selected


def make_split(
    questions: Iterable[Question],
    dev_ids: Iterable[str] = (),
    *,
    train: int = 40,
    easy: int = 30,
    hard_seen: int = 30,
    hard_unseen: int = 40,
    seed: int = 0,
) -> Split:
    """Select the training tasks and the held-out tasks.

    The function divides the families of hard questions into two pools of
    approximately the same size. The training tasks and the ``hard_seen``
    tasks come from the first pool. The ``hard_unseen`` tasks come from the
    second pool. In a pool, the function takes one task from each family in
    turn. Thus each family of a pool has approximately the same number of
    tasks.

    Args:
        questions: The 450 questions of the main set.
        dev_ids: The task IDs of the developer set. Their answers are public,
            so they are not in the split.
        train: The number of training tasks. They are hard tasks.
        easy: The number of held-out easy tasks.
        hard_seen: The number of held-out hard tasks of the training families.
        hard_unseen: The number of held-out hard tasks of the other families.
        seed: The seed of the selection.

    Raises:
        ValueError: If the benchmark does not have enough tasks of a group.
    """
    excluded = set(dev_ids)
    items = [item for item in questions if item.task_id not in excluded]
    rng = random.Random(seed)

    hard = families(item for item in items if item.level == "hard")
    keys = list(hard)
    rng.shuffle(keys)
    pools: dict[str, list[str]] = {"train": [], "held_out": []}
    sizes = {"train": 0, "held_out": 0}
    for key in keys:
        pool = "train" if sizes["train"] <= sizes["held_out"] else "held_out"
        pools[pool].append(key)
        sizes[pool] += len(hard[key])

    def shuffled(key: str) -> list[str]:
        ids = sorted(hard[key], key=_numeric_id)
        rng.shuffle(ids)
        return ids

    train_groups = [shuffled(key) for key in pools["train"]]
    unseen_groups = [shuffled(key) for key in pools["held_out"]]
    train_ids = _round_robin(train_groups, train, "hard tasks in the training families")
    seen_ids = _round_robin(train_groups, hard_seen, "hard tasks in the training families")
    unseen_ids = _round_robin(unseen_groups, hard_unseen, "hard tasks in the other families")

    easy_ids = sorted((item.task_id for item in items if item.level == "easy"), key=_numeric_id)
    rng.shuffle(easy_ids)
    if len(easy_ids) < easy:
        raise ValueError(f"the benchmark has only {len(easy_ids)} easy tasks, not {easy}")

    def ordered(ids: Iterable[str]) -> tuple[str, ...]:
        return tuple(sorted(ids, key=_numeric_id))

    return Split(
        seed=seed,
        train=ordered(train_ids),
        held_out={
            "easy": ordered(easy_ids[:easy]),
            "hard_seen": ordered(seen_ids),
            "hard_unseen": ordered(unseen_ids),
        },
        dev=ordered(excluded),
        family_pools={
            key: {"pool": pool, "tasks": len(hard[key])}
            for pool, pool_keys in pools.items()
            for key in sorted(pool_keys)
        },
    )


def _numeric_id(task_id: str) -> tuple[int, str]:
    return (int(task_id), task_id) if task_id.isdigit() else (10**9, task_id)


def task_prompt(question: Question, context_dir: str) -> str:
    """Return the prompt of a task.

    The first part is the task prompt of the baseline agent of the benchmark.
    The second part names the data files and the file for the answer.

    Args:
        question: The question.
        context_dir: The path of the data folder, as the agent sees it.
    """
    benchmark = _BENCHMARK_PROMPT.format(
        context_dir=context_dir, question=question.question, guidelines=question.guidelines
    )
    scaffold = _SCAFFOLD_PROMPT.format(files=", ".join(CONTEXT_FILES), answer_file=ANSWER_FILE)
    return f"{benchmark}\n\n{scaffold}"


def build_tasks(
    questions: Iterable[Question], groups: Mapping[str, Iterable[str]], context_dir: str
) -> list[Task]:
    """Make the tasks of a run.

    Args:
        questions: The questions that have the task IDs of ``groups``.
        groups: The task IDs of each group. The tasks of the group ``"train"``
            get the split ``"train"``. The tasks of the other groups get the
            split ``"test"``, and the group is their domain.
        context_dir: The path of the data folder, as the agent sees it.

    Returns:
        The tasks, in the sequence of the groups. A task has the ID of the
        benchmark, and the answer file is its deliverable.
    """
    by_id = {item.task_id: item for item in questions}
    tasks = []
    for group, ids in groups.items():
        for task_id in ids:
            item = by_id[task_id]
            tasks.append(
                Task(
                    task_id=task_id,
                    prompt=task_prompt(item, context_dir),
                    split="train" if group == "train" else "test",
                    domain="hard_train" if group == "train" else group,
                    title=item.question[:80],
                    deliverables=(ANSWER_FILE,),
                )
            )
    return tasks


def _write_tasks(path: Path, tasks: Sequence[Task]) -> None:
    header = (
        "# Tasks of the DABstep benchmark (arXiv:2506.23719, CC BY 4.0), for a MASS run.\n"
        "# `mass dabstep prepare` made this file. Do not edit it.\n"
    )
    body = yaml.safe_dump(
        {"tasks": [task.to_dict() for task in tasks]}, sort_keys=False, allow_unicode=True
    )
    path.write_text(header + body, encoding="utf-8")


def prepare(
    directory: str | os.PathLike[str],
    *,
    context_dir: str | None = None,
    train: int = 40,
    easy: int = 30,
    hard_seen: int = 30,
    hard_unseen: int = 40,
    seed: int = 0,
    pilot_train: int = 4,
    revision: str = REVISION,
    fetch: Fetch | None = None,
) -> Split:
    """Download the benchmark and write the files of an experiment.

    The function writes these files to ``directory``:

    * ``tasks/`` and ``context/``: the files of the benchmark.
    * ``tasks.yaml``: the training tasks and the held-out tasks of a MASS run.
    * ``dev.yaml``: the tasks of the developer set.
    * ``pilot.yaml``: a small run for a first test: ``pilot_train`` training
      tasks of ``tasks.yaml``, and the developer set as the test tasks.
    * ``dev_references.jsonl``: the public answers of the developer set, as
      ``task_id`` and ``answer``. No prompt contains them.
    * ``task_ids.txt``: the IDs of the 450 tasks. A file of answers for the
      leaderboard must have a row for each of them.
    * ``split.json``: the split, with the families of the hard tasks.

    Args:
        directory: The folder of the benchmark files.
        context_dir: The path of the data folder, as the agent sees it. The
            default is the absolute path of ``directory/context``. For a run in
            the container, give the path in the container.
        train: The number of training tasks.
        easy: The number of held-out easy tasks.
        hard_seen: The number of held-out hard tasks of the training families.
        hard_unseen: The number of held-out hard tasks of the other families.
        seed: The seed of the split.
        pilot_train: The number of training tasks of the pilot run.
        revision: The commit of the dataset (see :func:`download`).
        fetch: A function that gets the bytes of a URL.

    Returns:
        The split.
    """
    root = Path(directory)
    download(root, revision=revision, fetch=fetch)
    questions = load_questions(root / "tasks" / "all.jsonl")
    dev = load_questions(root / "tasks" / "dev.jsonl")
    split = make_split(
        questions,
        (item.task_id for item in dev),
        train=train,
        easy=easy,
        hard_seen=hard_seen,
        hard_unseen=hard_unseen,
        seed=seed,
    )
    data_path = context_dir or str((root / "context").resolve())
    _write_tasks(
        root / "tasks.yaml",
        build_tasks(questions, {"train": split.train, **split.held_out}, data_path),
    )
    dev_groups = {
        f"dev_{level}": [item.task_id for item in dev if item.level == level]
        for level in ("easy", "hard")
    }
    dev_tasks = build_tasks(dev, dev_groups, data_path)
    _write_tasks(root / "dev.yaml", dev_tasks)
    # The training tasks are in the sequence of their IDs. One of each `step` tasks
    # gives the pilot tasks of different families.
    step = max(1, len(split.train) // max(1, pilot_train))
    pilot_ids = split.train[::step][:pilot_train]
    pilot = build_tasks(questions, {"train": pilot_ids}, data_path)
    _write_tasks(root / "pilot.yaml", [*pilot, *dev_tasks])
    references = "".join(
        json.dumps({"task_id": item.task_id, "answer": item.answer}) + "\n" for item in dev
    )
    (root / "dev_references.jsonl").write_text(references, encoding="utf-8")
    ids = sorted((item.task_id for item in questions), key=_numeric_id)
    (root / "task_ids.txt").write_text("\n".join(ids) + "\n", encoding="utf-8")
    write_json(
        root / "split.json", {**split.to_dict(), "revision": revision, "context_dir": data_path}
    )
    return split
