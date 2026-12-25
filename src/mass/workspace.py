"""The workspace y_t: the folder in which an agent team makes its deliverables.

A :class:`Workspace` keeps file operations in one folder and runs commands
there. :func:`workspace_digest` makes the text that an evaluator reads when it
compares two workspaces.

A workspace is not a security boundary. A command that a model writes can read
and change files outside the folder. Run the executor in a container or in a
virtual machine if you do not trust the model.
"""

from __future__ import annotations

import contextlib
import ctypes
import fnmatch
import hashlib
import os
import signal
import subprocess
import sys
import threading
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

__all__ = [
    "CommandResult",
    "Workspace",
    "WorkspaceError",
    "protect_process",
    "workspace_digest",
    "workspace_fingerprint",
]

# Environment variables that a command gets. All other variables stay out,
# and thus API keys in the environment of the parent process stay out too.
_ENV_ALLOWLIST = ("PATH", "LANG", "LC_ALL", "LC_CTYPE", "TERM", "TMPDIR", "TZ", "SHELL")

_STOP_GROUP_S = 1.0
"""The longest time to stop the processes that a command leaves, in seconds."""

_READ_OUTPUT_S = 5.0
"""The longest time to read the rest of the output after a command ended, in seconds."""

_PR_SET_DUMPABLE = 4
"""The ``prctl`` option that sets if other processes of the user can read a process."""

_SKIP_DIRS = frozenset(
    {".git", ".home", ".venv", "venv", "__pycache__", "node_modules", ".mypy_cache", ".cache"}
)
_TEXT_SUFFIXES = frozenset(
    {
        ".md", ".txt", ".json", ".jsonl", ".csv", ".tsv", ".yaml", ".yml", ".toml", ".cfg",
        ".ini", ".py", ".sh", ".log", ".tex", ".rst", ".html",
    }
)  # fmt: skip
# Files that tell a reviewer the most come first in a digest.
_PRIORITY = (
    ("research_report.md", 0),
    ("report.md", 0),
    ("readme.md", 1),
    ("metrics.json", 1),
    ("index.json", 2),
)


class WorkspaceError(ValueError):
    """A path is outside the workspace, or a file operation is not possible."""


@dataclass(frozen=True)
class CommandResult:
    """The result of a command.

    Attributes:
        exit_code: The exit code. It is ``None`` if the time limit stopped the
            command.
        output: The standard output and the standard error, in one text.
        timed_out: ``True`` if the time limit stopped the command.
    """

    exit_code: int | None
    output: str
    timed_out: bool = False

    @property
    def ok(self) -> bool:
        """``True`` if the command ended with exit code 0."""
        return self.exit_code == 0 and not self.timed_out


def _clip(text: str, limit: int) -> str:
    """Keep the start and the end of a long text."""
    if len(text) <= limit:
        return text
    head = limit * 2 // 3
    tail = limit - head
    return f"{text[:head]}\n... [{len(text) - limit} characters removed] ...\n{text[-tail:]}"


class Workspace:
    """A folder for the files of one episode.

    Args:
        root: The folder. The constructor makes it.
        max_file_chars: The largest file that :meth:`write` accepts and that
            :meth:`read` returns, in characters.
        max_output_chars: The largest command output that :meth:`run` returns.
        isolate_home: Give commands a ``HOME`` in the workspace (``.home``).
            Then a command does not read the configuration of the user, for
            example stored credentials, through ``~``.
        data_dirs: Folders with the data of a task, which are not in the
            workspace. :meth:`read` also reads a file of these folders, by its
            absolute path. No method writes to them.
    """

    def __init__(
        self,
        root: str | os.PathLike[str],
        *,
        max_file_chars: int = 200_000,
        max_output_chars: int = 12_000,
        isolate_home: bool = True,
        data_dirs: Sequence[str | os.PathLike[str]] = (),
    ) -> None:
        self.root = Path(os.path.realpath(root))
        self.root.mkdir(parents=True, exist_ok=True)
        self.max_file_chars = max_file_chars
        self.max_output_chars = max_output_chars
        self.isolate_home = isolate_home
        self.data_dirs = tuple(Path(os.path.realpath(folder)) for folder in data_dirs)

    def resolve(self, path: str) -> Path:
        """Return the absolute path of ``path`` and make sure that it is in the workspace.

        Raises:
            WorkspaceError: If the path is empty or leaves the workspace.
        """
        if not isinstance(path, str) or not path.strip():
            raise WorkspaceError("the path is empty")
        candidate = Path(path.strip())
        if not candidate.is_absolute():
            candidate = self.root / candidate
        resolved = Path(os.path.realpath(candidate))
        if resolved != self.root and self.root not in resolved.parents:
            raise WorkspaceError(f"{path!r} is outside the workspace")
        return resolved

    def relative(self, path: Path) -> str:
        """Return ``path`` relative to the workspace root, with forward slashes."""
        return path.relative_to(self.root).as_posix()

    def write(self, path: str, content: str) -> str:
        """Write a text file and return its relative path. Parent folders are made."""
        if len(content) > self.max_file_chars:
            raise WorkspaceError(
                f"the content has {len(content)} characters; the limit is {self.max_file_chars}"
            )
        target = self.resolve(path)
        if target == self.root or target.is_dir():
            raise WorkspaceError(f"{path!r} is a folder")
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
        return self.relative(target)

    def _data_file(self, path: str) -> Path | None:
        """Return the absolute path of a file in a data folder, or ``None``."""
        if not self.data_dirs or not isinstance(path, str) or not path.strip():
            return None
        candidate = Path(path.strip())
        if not candidate.is_absolute():
            return None
        resolved = Path(os.path.realpath(candidate))
        if any(folder == resolved or folder in resolved.parents for folder in self.data_dirs):
            return resolved
        return None

    def read(self, path: str, start_line: int = 1, max_lines: int = 400) -> str:
        """Return lines of a text file, with the line range in the first line.

        The file is in the workspace, or in a data folder (``data_dirs``). A file
        of a data folder needs its absolute path. The function reads a large
        file line by line, so the range can be in a file of many megabytes.
        """
        data_file = self._data_file(path)
        target = data_file if data_file is not None else self.resolve(path)
        if not target.is_file():
            raise WorkspaceError(f"{path!r} is not a file")
        first = max(1, start_line)
        count = max(1, max_lines)
        selected: list[str] = []
        total = 0
        try:
            with target.open(encoding="utf-8") as handle:
                for total, line in enumerate(handle, start=1):
                    if first <= total < first + count:
                        selected.append(line.rstrip("\n"))
        except UnicodeDecodeError as exc:
            raise WorkspaceError(f"{path!r} is not a text file") from exc
        last = min(total, first + count - 1)
        body = _clip("\n".join(selected), self.max_file_chars)
        name = str(target) if data_file is not None else self.relative(target)
        return f"[{name} lines {first}-{last} of {total}]\n{body}"

    def edit(self, path: str, old_text: str, new_text: str) -> str:
        """Replace one occurrence of ``old_text`` in a file.

        Raises:
            WorkspaceError: If ``old_text`` does not occur exactly one time.
        """
        target = self.resolve(path)
        if not target.is_file():
            raise WorkspaceError(f"{path!r} is not a file")
        text = target.read_text(encoding="utf-8")
        count = text.count(old_text) if old_text else 0
        if count != 1:
            raise WorkspaceError(
                f"old_text occurs {count} times in {path!r}; it must occur exactly one time"
            )
        target.write_text(text.replace(old_text, new_text, 1), encoding="utf-8")
        return self.relative(target)

    def files(self, pattern: str = "*") -> list[str]:
        """Return the relative paths of the files that agree with ``pattern``, sorted.

        The pattern applies to the full relative path. ``*`` also agrees with
        ``/``. Thus ``*.py`` finds the Python files of all folders. Symbolic
        links are not in the result.
        """
        found: list[str] = []
        for directory, names, filenames in os.walk(self.root):
            names[:] = sorted(n for n in names if n not in _SKIP_DIRS)
            for name in sorted(filenames):
                path = Path(directory) / name
                # A link can go out of the workspace, and a broken link has no content.
                if path.is_symlink() or not path.is_file():
                    continue
                relative = self.relative(path)
                if fnmatch.fnmatch(relative, pattern) or fnmatch.fnmatch(name, pattern):
                    found.append(relative)
        return sorted(found)

    def _environment(self) -> dict[str, str]:
        env = {key: os.environ[key] for key in _ENV_ALLOWLIST if key in os.environ}
        home = self.root / ".home" if self.isolate_home else Path.home()
        home.mkdir(parents=True, exist_ok=True)
        env["HOME"] = str(home)
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        return env

    def run(self, command: str, timeout_s: float = 120.0) -> CommandResult:
        """Run a shell command in the workspace root.

        The command gets a small environment: ``PATH`` and the locale, but no
        other variable of the parent process. Thus it does not get API keys
        from the environment. The time limit stops the command and the
        processes that it started. When the command ends, the function also
        stops the processes that the command left in the background. Thus a
        command that starts a process in the background returns when its
        shell ends, with the output up to that time.
        """
        if not command.strip():
            raise WorkspaceError("the command is empty")
        process = subprocess.Popen(
            command,
            shell=True,
            cwd=self.root,
            env=self._environment(),
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        assert process.stdout is not None
        descriptor = process.stdout.fileno()
        chunks: list[bytes] = []

        def read_output() -> None:
            # A thread reads the output, so that the command does not wait for a full pipe.
            with contextlib.suppress(OSError, ValueError):
                while chunk := os.read(descriptor, 65536):
                    chunks.append(chunk)

        reader = threading.Thread(target=read_output, daemon=True)
        reader.start()

        def stop_group() -> None:
            # Stop the processes that the command left in the background. A process that
            # is in a fork when the signal arrives can survive it. Thus the function sends
            # the signal again until the group has no process, for one second at most.
            deadline = time.monotonic() + _STOP_GROUP_S
            with contextlib.suppress(ProcessLookupError, PermissionError):
                while True:
                    os.killpg(process.pid, signal.SIGKILL)
                    # If this process is the first process of a container, the stopped
                    # processes become its children. They stay in the group until it
                    # collects them.
                    with contextlib.suppress(ChildProcessError):
                        while os.waitpid(-process.pid, os.WNOHANG)[0]:
                            pass
                    if time.monotonic() >= deadline:
                        return
                    time.sleep(0.002)

        # The function waits for the shell, not for the end of the output. A process in
        # the background can hold the output open after the shell ended.
        timed_out = False
        try:
            process.wait(timeout=timeout_s)
        except subprocess.TimeoutExpired:
            timed_out = True
            with contextlib.suppress(ProcessLookupError, PermissionError):
                os.killpg(process.pid, signal.SIGKILL)
            process.wait()
        stop_group()
        # The output ends when the last process of the group ended. A process that left
        # the group holds the output open: do not wait for it.
        reader.join(timeout=_READ_OUTPUT_S)
        if not reader.is_alive():
            process.stdout.close()
        output = _clip(b"".join(chunks).decode("utf-8", "replace"), self.max_output_chars)
        if timed_out:
            return CommandResult(None, output, timed_out=True)
        return CommandResult(process.returncode, output)


def protect_process() -> bool:
    """Keep the environment and the memory of this process from the commands of the agents.

    On Linux, a process can read the environment of each process of its user in
    ``/proc``. The Tinker API key is in the environment of the MASS process.
    Thus a command of an agent could read the key there, although
    :meth:`Workspace.run` does not give the key to the command.

    The function makes this process not dumpable (``prctl(PR_SET_DUMPABLE, 0)``).
    Then only the root user can read its environment and its memory. The
    processes that it starts are not changed.

    Returns:
        ``True`` if the protection is on. ``False`` on a system that is not
        Linux, where the function does nothing.
    """
    if not sys.platform.startswith("linux"):
        return False
    try:
        libc = ctypes.CDLL(None, use_errno=True)
        return bool(libc.prctl(_PR_SET_DUMPABLE, 0, 0, 0, 0) == 0)
    except (OSError, AttributeError):
        return False


def _digest_order(path: str) -> tuple[int, int, str]:
    name = path.rsplit("/", 1)[-1].lower()
    for key, rank in _PRIORITY:
        if name == key:
            return (rank, path.count("/"), path)
    suffix = Path(name).suffix
    rank = {".md": 3, ".json": 4, ".csv": 5, ".txt": 5, ".log": 7}.get(suffix, 6)
    return (rank, path.count("/"), path)


def workspace_digest(
    root: str | os.PathLike[str], *, max_chars: int = 24_000, max_file_chars: int = 6_000
) -> str:
    """Return a text view of a workspace for an evaluator.

    The digest has the list of all files with their sizes, and then the content
    of the text files. Reports and result files come before code and logs. Each
    file and the full digest have a limit, so that two workspaces get the same
    space in a comparison.

    Args:
        root: The workspace folder.
        max_chars: The largest length of the digest.
        max_file_chars: The largest part of one file.
    """
    workspace = Workspace(root)
    paths = workspace.files()
    if not paths:
        return "(the workspace is empty)"
    listing = [f"{len(paths)} files:"]
    # The list gets a part of the digest at most, so that the content has room.
    listing_limit = max_chars // 4
    for index, path in enumerate(paths):
        try:
            size = (workspace.root / path).stat().st_size
        except OSError:
            continue
        line = f"- {path} ({size} bytes)"
        if sum(map(len, listing)) + len(line) > listing_limit:
            listing.append(f"- ... and {len(paths) - index} more files")
            break
        listing.append(line)
    parts = ["\n".join(listing)]
    # Room stays free for the note about the files that do not fit.
    room_limit = max_chars - 80
    used = len(parts[0])
    omitted = 0
    for path in sorted(paths, key=_digest_order):
        if Path(path).suffix.lower() not in _TEXT_SUFFIXES:
            continue
        try:
            text = (workspace.root / path).read_text(encoding="utf-8")
        except (UnicodeDecodeError, OSError):
            continue
        block = f"=== {path} ===\n{_clip(text, max_file_chars)}"
        room = room_limit - used - 2  # Two characters separate the blocks.
        if len(block) > room:
            if room < 400:
                omitted += 1
                continue
            block = block[: room - 40] + "\n... [cut at the digest limit] ..."
        parts.append(block)
        used += len(block) + 2
    if omitted:
        parts.append(f"({omitted} more text files do not fit in the digest)")
    return "\n\n".join(parts)


def workspace_fingerprint(root: str | os.PathLike[str]) -> str:
    """Return a hash of the paths and the content of all files in a workspace."""
    workspace = Workspace(root)
    digest = hashlib.sha256()
    for path in workspace.files():
        try:
            content = (workspace.root / path).read_bytes()
        except OSError:
            continue
        digest.update(path.encode("utf-8"))
        digest.update(b"\0")
        digest.update(hashlib.sha256(content).digest())
    return digest.hexdigest()[:16]
