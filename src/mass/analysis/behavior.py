"""The behavioral audit: does an episode show coordination between agents?

The audit reads the event log of an episode and looks for four events
(paper, Appendix G.1). Each event needs successful, explicit tool calls:

1. **Delegation**: a worker call returns a report without a tool error.
2. **Code handoff**: a worker writes a Python file and returns. Then a
   different worker reads that file. The first worker must be the last writer
   of the file.
3. **Subagent revision**: a later worker writes or edits Python code of a
   different worker that has returned.
4. **Main edit**: the orchestrator writes or edits Python code of a worker
   after that worker has returned.

Reads through an import or through a shell command are not counted. Thus the
counts are lower limits.
"""

from __future__ import annotations

import posixpath
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ..executor import Episode
from ..tools import ORCHESTRATOR, EventLog

__all__ = ["Behavior", "audit_episode", "audit_episodes", "audit_events"]

_WRITE_TOOLS = frozenset({"write_file", "edit_file"})


@dataclass(frozen=True)
class Behavior:
    """The coordination events of one episode.

    Attributes:
        delegation: A worker returned a report.
        handoff: A worker read Python code that a different worker wrote.
        revision: A worker changed Python code of a different worker.
        main_edit: The orchestrator changed Python code of a worker.
        worker_returns: The number of workers that returned a report.
    """

    delegation: bool = False
    handoff: bool = False
    revision: bool = False
    main_edit: bool = False
    worker_returns: int = 0


def audit_events(events: Sequence[Mapping[str, Any]]) -> Behavior:
    """Find the coordination events in the tool calls of one episode."""
    returned: set[str] = set()
    last_writer: dict[str, str] = {}
    handoff = revision = main_edit = False
    for event in sorted(events, key=lambda e: int(e.get("seq", 0))):
        if not event.get("ok"):
            continue
        actor, tool = str(event.get("actor")), str(event.get("tool"))
        if tool == "return" and actor != ORCHESTRATOR:
            returned.add(actor)
            continue
        path = posixpath.normpath(str(event.get("path") or ""))
        if not path.endswith(".py"):
            continue
        writer = last_writer.get(path)
        from_other_worker = (
            writer is not None and writer != actor and writer != ORCHESTRATOR and writer in returned
        )
        if tool == "read_file" and actor != ORCHESTRATOR and from_other_worker:
            handoff = True
        if tool in _WRITE_TOOLS:
            if from_other_worker:
                if actor == ORCHESTRATOR:
                    main_edit = True
                else:
                    revision = True
            last_writer[path] = actor
    return Behavior(
        delegation=bool(returned),
        handoff=handoff,
        revision=revision,
        main_edit=main_edit,
        worker_returns=len(returned),
    )


def audit_episode(episode: Episode | str | Path) -> Behavior:
    """Audit one episode, or the folder of one episode."""
    folder = episode.directory if isinstance(episode, Episode) else Path(episode)
    return audit_events(EventLog.read(folder / "events.jsonl"))


def audit_episodes(episodes: Iterable[Episode | str | Path]) -> dict[str, int]:
    """Count the episodes that show each behavior (Table 2a of the paper).

    Returns:
        ``episodes``, ``delegation``, ``handoff``, ``revision`` and
        ``main_edit``: the number of episodes with each behavior.
    """
    counts = {"episodes": 0, "delegation": 0, "handoff": 0, "revision": 0, "main_edit": 0}
    for episode in episodes:
        behavior = audit_episode(episode)
        counts["episodes"] += 1
        counts["delegation"] += behavior.delegation
        counts["handoff"] += behavior.handoff
        counts["revision"] += behavior.revision
        counts["main_edit"] += behavior.main_edit
    return counts
