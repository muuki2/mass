"""Tasks: the prompts x_t that the agent solves, with a train and test split."""

from __future__ import annotations

import json
import os
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

__all__ = ["Task", "load_tasks", "split_tasks"]


@dataclass(frozen=True)
class Task:
    """One task of the benchmark.

    Attributes:
        task_id: A short unique name. It becomes a folder name.
        prompt: The bare task prompt x_t. The agent gets this text. Workflow
            search adds a workflow to it.
        split: ``"train"`` or ``"test"``. Only train tasks give training data.
        domain: A label, for example ``"finance"``.
        title: A short description for tables.
        deliverables: Paths of the files that a complete workspace contains.
            The fraction that exists is the deliverable coverage.
    """

    task_id: str
    prompt: str
    split: str = "train"
    domain: str = ""
    title: str = ""
    deliverables: tuple[str, ...] = field(default_factory=tuple)

    def __post_init__(self) -> None:
        if not self.task_id or any(c in self.task_id for c in "/\\ \t\n"):
            raise ValueError(f"task_id must be a name without spaces or slashes: {self.task_id!r}")
        if not self.prompt.strip():
            raise ValueError(f"task {self.task_id!r} has an empty prompt")
        if self.split not in ("train", "test"):
            raise ValueError(f"task {self.task_id!r}: split must be 'train' or 'test'")

    def coverage(self, workspace: str | os.PathLike[str]) -> float:
        """Return the fraction of the deliverables that exist in ``workspace``.

        A task without a list of deliverables has a coverage of 1.
        """
        if not self.deliverables:
            return 1.0
        root = Path(workspace)
        present = sum(1 for path in self.deliverables if (root / path).is_file())
        return present / len(self.deliverables)

    def to_dict(self) -> dict[str, Any]:
        """Return a dict that you can write as JSON."""
        return {
            "task_id": self.task_id,
            "prompt": self.prompt,
            "split": self.split,
            "domain": self.domain,
            "title": self.title,
            "deliverables": list(self.deliverables),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> Task:
        """Make a task from the output of :meth:`to_dict`."""
        return cls(
            task_id=str(data["task_id"]),
            prompt=str(data["prompt"]),
            split=str(data.get("split", "train")),
            domain=str(data.get("domain", "")),
            title=str(data.get("title", "")),
            deliverables=tuple(str(p) for p in data.get("deliverables") or ()),
        )


def load_tasks(path: str | os.PathLike[str]) -> list[Task]:
    """Read tasks from a YAML or JSON file.

    The file contains a list of tasks, or a mapping with a ``tasks`` list. Each
    task has ``task_id`` and ``prompt``. The other fields of :class:`Task` are
    optional.

    Raises:
        ValueError: If the file has no task, or if two tasks have the same ID.
    """
    source = Path(path)
    text = source.read_text(encoding="utf-8")
    data = json.loads(text) if source.suffix == ".json" else yaml.safe_load(text)
    rows = data.get("tasks") if isinstance(data, Mapping) else data
    if not isinstance(rows, list) or not rows:
        raise ValueError(f"{source}: expected a list of tasks")
    tasks = [Task.from_dict(row) for row in rows]
    seen: set[str] = set()
    for task in tasks:
        if task.task_id in seen:
            raise ValueError(f"{source}: duplicate task_id {task.task_id!r}")
        seen.add(task.task_id)
    return tasks


def split_tasks(tasks: Iterable[Task]) -> tuple[list[Task], list[Task]]:
    """Return ``(train, test)``."""
    items = list(tasks)
    return (
        [t for t in items if t.split == "train"],
        [t for t in items if t.split == "test"],
    )
