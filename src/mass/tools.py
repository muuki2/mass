"""The tools of the coding agent: files, commands, and the event log of an episode.

Each tool returns text. If an operation fails, the text starts with ``ERROR:``.
The model then sees the cause and can correct the call.

Each tool call adds one event to the event log of the episode. The behavioral
audit reads this log (see :mod:`mass.analysis.behavior`).
"""

from __future__ import annotations

import json
import threading
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from camel.toolkits import FunctionTool

from .files import read_jsonl
from .workspace import Workspace, WorkspaceError

__all__ = ["ERROR_PREFIX", "EventLog", "LoopGuard", "file_tools", "is_error"]

ERROR_PREFIX = "ERROR:"
"""The start of each tool result that reports a failed operation."""

ORCHESTRATOR = "orchestrator"
"""The actor name and the agent ID of the orchestrator."""


def is_error(result: str) -> bool:
    """Return ``True`` if a tool result reports a failed operation."""
    return result.startswith(ERROR_PREFIX)


class EventLog:
    """The sequence of the tool calls of one episode, in a JSONL file.

    An event has these fields: ``seq``, ``actor`` (``"orchestrator"`` or the ID
    of a worker), ``role``, ``tool``, ``path``, ``ok``, and ``detail``.
    """

    def __init__(self, path: Path) -> None:
        self.path = path
        self._lock = threading.Lock()
        self._seq = 0
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def add(
        self, actor: str, role: str, tool: str, *, path: str = "", ok: bool = True, detail: str = ""
    ) -> None:
        """Add one event to the file."""
        with self._lock:
            event = {
                "seq": self._seq,
                "actor": actor,
                "role": role,
                "tool": tool,
                "path": path,
                "ok": ok,
                "detail": detail[:500],
            }
            self._seq += 1
            with self.path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(event, ensure_ascii=False) + "\n")

    @staticmethod
    def read(path: Path) -> list[dict[str, Any]]:
        """Read the events of a file. A file that does not exist has no events."""
        return read_jsonl(path)


@dataclass
class LoopGuard:
    """Stop an episode in which an agent repeats one tool call without a change.

    The paper reports such loops: an agent polls the same log with the same
    arguments until the harness stops it. The guard counts the calls of one
    actor that are identical and follow one another. At ``limit`` calls, the
    tool returns an error. At two times ``limit``, the guard stops the episode.

    Attributes:
        limit: The number of identical calls that the guard permits.
        stop: The event that stops the agents of the episode.
    """

    limit: int
    stop: threading.Event
    tripped: bool = False
    _last: dict[str, tuple[str, int]] = field(default_factory=dict)
    _lock: threading.Lock = field(default_factory=threading.Lock)

    def reset(self, actor: str) -> None:
        """Forget the last call of an actor. Its next call starts a new count."""
        with self._lock:
            self._last.pop(actor, None)

    def check(self, actor: str, tool: str, arguments: dict[str, Any]) -> str | None:
        """Count a call. Return an error text if the actor repeats itself."""
        key = tool + json.dumps(arguments, sort_keys=True, default=str)
        with self._lock:
            previous, count = self._last.get(actor, ("", 0))
            count = count + 1 if key == previous else 1
            self._last[actor] = (key, count)
            if self.limit <= 0 or count < self.limit:
                return None
            if count >= 2 * self.limit:
                self.tripped = True
                self.stop.set()
        return (
            f"{ERROR_PREFIX} you made the same `{tool}` call {count} times. Change the "
            "arguments or use a different method."
        )


def file_tools(
    workspace: Workspace,
    *,
    actor: str,
    role: str,
    log: EventLog,
    guard: LoopGuard,
    allow_exec: bool,
    command_timeout_s: float,
    max_command_timeout_s: float,
) -> list[FunctionTool]:
    """Return the file tools and the command tool of one agent.

    Args:
        workspace: The workspace of the episode.
        actor: The name of the agent in the event log.
        role: The role of the agent in the event log.
        log: The event log of the episode.
        guard: The loop guard of the episode.
        allow_exec: Give the agent the ``run_command`` tool.
        command_timeout_s: The time limit of a command that sets none.
        max_command_timeout_s: The largest time limit that a command can set.
    """

    def call(tool: str, path: str, arguments: dict[str, Any], action: Callable[[], str]) -> str:
        repeated = guard.check(actor, tool, arguments)
        if repeated is not None:
            log.add(actor, role, tool, path=path, ok=False, detail="repeated call")
            return repeated
        try:
            result = action()
        except (WorkspaceError, OSError) as exc:
            log.add(actor, role, tool, path=path, ok=False, detail=str(exc))
            return f"{ERROR_PREFIX} {exc}"
        log.add(actor, role, tool, path=path, ok=True)
        return result

    def write_file(path: str, content: str) -> str:
        """Write a text file in the workspace. This replaces a file that exists.

        Args:
            path (str): The path of the file, relative to the workspace root.
            content (str): The full text of the file.

        Returns:
            str: A status line.
        """
        return call(
            "write_file",
            path,
            {"path": path, "content": content},
            lambda: f"wrote {workspace.write(path, content)} ({len(content)} characters)",
        )

    def read_file(path: str, start_line: int = 1, max_lines: int = 400) -> str:
        """Read a text file in the workspace, or in the data directory of the task.

        Args:
            path (str): The path of the file, relative to the workspace root. For a
                file of the data directory of the task, the absolute path.
            start_line (int): The first line to return. The first line is 1.
            max_lines (int): The largest number of lines to return.

        Returns:
            str: The lines, after one line that gives the range.
        """
        first, count = start_line or 1, max_lines or 400
        return call(
            "read_file",
            path,
            {"path": path, "start_line": first, "max_lines": count},
            lambda: workspace.read(path, first, count),
        )

    def edit_file(path: str, old_text: str, new_text: str) -> str:
        """Replace one part of a text file in the workspace.

        Args:
            path (str): The path of the file, relative to the workspace root.
            old_text (str): The text to replace. It must occur exactly one time.
            new_text (str): The new text.

        Returns:
            str: A status line.
        """
        return call(
            "edit_file",
            path,
            {"path": path, "old_text": old_text, "new_text": new_text},
            lambda: f"edited {workspace.edit(path, old_text, new_text)}",
        )

    def list_files(pattern: str = "*") -> str:
        """List the files in the workspace.

        Args:
            pattern (str): A pattern for the paths, for example `*.py` or `results/*`.

        Returns:
            str: One path on each line.
        """
        chosen = pattern or "*"

        def action() -> str:
            paths = workspace.files(chosen)
            return "\n".join(paths[:500]) if paths else "(no files)"

        return call("list_files", "", {"pattern": chosen}, action)

    def run_command(command: str, timeout_s: int = 0) -> str:
        """Run a shell command in the workspace root and return its output.

        Args:
            command (str): The command.
            timeout_s (int): The time limit in seconds. With 0, the default applies.

        Returns:
            str: The exit code, then the standard output and the standard error.
        """
        limit = min(float(timeout_s or command_timeout_s), max_command_timeout_s)

        def action() -> str:
            result = workspace.run(command, limit)
            if result.timed_out:
                return f"{ERROR_PREFIX} the command exceeded {limit:.0f} seconds\n{result.output}"
            return f"exit code {result.exit_code}\n{result.output}"

        return call("run_command", "", {"command": command}, action)

    tools: list[Callable[..., str]] = [write_file, read_file, edit_file, list_files]
    if allow_exec:
        tools.append(run_command)
    return [FunctionTool(tool) for tool in tools]
