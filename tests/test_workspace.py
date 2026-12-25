import sys
import threading

import pytest

from mass.tools import ERROR_PREFIX, EventLog, LoopGuard, file_tools, is_error
from mass.workspace import (
    Workspace,
    WorkspaceError,
    protect_process,
    workspace_digest,
    workspace_fingerprint,
)


def test_file_operations_stay_in_the_workspace(tmp_path) -> None:
    workspace = Workspace(tmp_path / "ws")
    assert workspace.write("src/a.py", "x = 1\n") == "src/a.py"
    assert workspace.write(str(workspace.root / "b.txt"), "inside") == "b.txt"
    for outside in ("../escape.txt", "/etc/passwd", "src/../../x", ""):
        with pytest.raises(WorkspaceError):
            workspace.write(outside, "no")
    with pytest.raises(WorkspaceError, match="not a file"):
        workspace.read("missing.txt")
    assert not (tmp_path / "escape.txt").exists()


def test_the_data_folders_of_a_task_are_read_only(tmp_path) -> None:
    data = tmp_path / "data"
    data.mkdir()
    (data / "manual.md").write_text("".join(f"line {n}\n" for n in range(1, 1001)))
    (tmp_path / "secret.txt").write_text("key")
    (data / "link.txt").symlink_to(tmp_path / "secret.txt")
    workspace = Workspace(tmp_path / "ws", data_dirs=[data])
    manual = str(data / "manual.md")

    # A file of a data folder needs its absolute path. The range is in the first line.
    text = workspace.read(manual, start_line=998, max_lines=50)
    header = f"[{data.resolve() / 'manual.md'} lines 998-1000 of 1000]"
    assert text == f"{header}\nline 998\nline 999\nline 1000"
    assert workspace.read(manual, 1, 2).endswith("lines 1-2 of 1000]\nline 1\nline 2")
    with pytest.raises(WorkspaceError, match="not a file"):
        workspace.read("manual.md")  # A relative path is a path in the workspace.
    # No method writes to a data folder, and a link does not leave it.
    for change in (
        lambda: workspace.write(manual, "x"),
        lambda: workspace.edit(manual, "line 1", "x"),
        lambda: workspace.read(str(data / "link.txt")),
        lambda: workspace.read(str(tmp_path / "secret.txt")),
        lambda: workspace.read(str(data / ".." / "secret.txt")),
    ):
        with pytest.raises(WorkspaceError, match="outside the workspace"):
            change()
    assert (data / "manual.md").read_text().startswith("line 1\n")
    assert workspace.files() == []  # The data files are not files of the workspace.

    # Without data folders, the same path is outside the workspace.
    with pytest.raises(WorkspaceError, match="outside the workspace"):
        Workspace(tmp_path / "ws").read(manual)
    # The read_file tool of an agent reads the file, and the event log has the call.
    tools, log, _, _ = _tools(tmp_path, data_dirs=[data])
    assert "line 3" in tools["read_file"](path=manual, start_line=3, max_lines=1)
    assert is_error(tools["write_file"](path=manual, content="x"))
    events = [(event["tool"], event["ok"]) for event in EventLog.read(log.path)]
    assert events == [("read_file", True), ("write_file", False)]


def test_a_link_out_of_the_workspace_is_refused(tmp_path) -> None:
    workspace = Workspace(tmp_path / "ws")
    secret = tmp_path / "secret.txt"
    secret.write_text("key")
    (workspace.root / "link").symlink_to(secret)
    with pytest.raises(WorkspaceError, match="outside"):
        workspace.read("link")


def test_read_gives_a_line_range_and_edit_needs_one_occurrence(tmp_path) -> None:
    workspace = Workspace(tmp_path)
    workspace.write("f.txt", "\n".join(f"line {i}" for i in range(1, 11)))
    text = workspace.read("f.txt", start_line=3, max_lines=2)
    assert text == "[f.txt lines 3-4 of 10]\nline 3\nline 4"
    workspace.edit("f.txt", "line 3", "LINE THREE")
    assert "LINE THREE" in workspace.read("f.txt")
    with pytest.raises(WorkspaceError, match="occurs 9 times"):
        workspace.edit("f.txt", "ine", "x")
    with pytest.raises(WorkspaceError, match="occurs 0 times"):
        workspace.edit("f.txt", "absent", "x")


def test_files_are_listed_without_caches_and_match_patterns(tmp_path) -> None:
    workspace = Workspace(tmp_path)
    for path in ("a.py", "src/b.py", "results/m.json", "__pycache__/c.pyc", ".home/x"):
        workspace.write(path, "x")
    assert workspace.files() == ["a.py", "results/m.json", "src/b.py"]
    assert workspace.files("*.py") == ["a.py", "src/b.py"]
    assert workspace.files("results/*") == ["results/m.json"]


def test_commands_run_in_the_workspace_without_the_secrets_of_the_parent(
    tmp_path, monkeypatch
) -> None:
    monkeypatch.setenv("TINKER_API_KEY", "tml-secret")
    monkeypatch.setenv("OPENAI_API_KEY", "sk-secret")
    workspace = Workspace(tmp_path / "ws")
    result = workspace.run('echo "key=[$TINKER_API_KEY$OPENAI_API_KEY]"; pwd; echo "$HOME"')
    assert result.ok
    lines = result.output.splitlines()
    assert lines[0] == "key=[]"
    assert lines[1] == str(workspace.root)
    assert lines[2] == str(workspace.root / ".home")
    assert not workspace.run("exit 3").ok
    assert workspace.run("exit 3").exit_code == 3


def test_a_command_stops_at_its_time_limit(tmp_path) -> None:
    result = Workspace(tmp_path).run("echo start; sleep 30; echo end", timeout_s=0.5)
    assert result.timed_out
    assert not result.ok
    assert "start" in result.output
    assert "end" not in result.output


def test_a_background_process_that_holds_the_output_does_not_hold_the_command(tmp_path) -> None:
    import time

    # The process in the background has the output of the command. The command returns
    # when its shell ends, with the exit code of the shell.
    start = time.monotonic()
    result = Workspace(tmp_path).run("(sleep 30; echo late) & echo started; exit 4", timeout_s=20)
    assert time.monotonic() - start < 5
    assert (result.exit_code, result.timed_out) == (4, False)
    assert "started" in result.output and "late" not in result.output


def test_a_command_can_write_much_output_and_bytes_that_are_not_text(tmp_path) -> None:
    workspace = Workspace(tmp_path, max_output_chars=100_000)
    # More than the size of a pipe: the command does not wait for a reader.
    result = workspace.run("head -c 300000 /dev/zero | tr '\\0' 'a'; printf '\\377\\376 end'")
    assert result.ok and result.output.count("a") > 50_000
    assert result.output.endswith(" end")


def test_long_output_keeps_its_start_and_its_end(tmp_path) -> None:
    workspace = Workspace(tmp_path, max_output_chars=200)
    output = workspace.run("for i in $(seq 1 400); do echo line-$i; done").output
    assert output.startswith("line-1\n")
    assert "characters removed" in output
    assert output.rstrip().endswith("line-400")


def test_the_digest_puts_reports_first_and_respects_its_limit(tmp_path) -> None:
    workspace = Workspace(tmp_path)
    workspace.write("src/code.py", "print('code')\n" * 50)
    workspace.write("research_report.md", "# Report\nThe result is 42.\n")
    workspace.write("results/metrics.json", '{"score": 42}')
    workspace.write("plot.png", "binary-like")
    digest = workspace_digest(tmp_path)
    assert digest.startswith("4 files:")
    assert "- plot.png" in digest
    assert "=== plot.png ===" not in digest
    assert (
        digest.index("=== research_report.md ===")
        < digest.index("=== results/metrics.json ===")
        < digest.index("=== src/code.py ===")
    )
    small = workspace_digest(tmp_path, max_chars=600)
    assert len(small) <= 600
    assert "research_report.md" in small
    assert workspace_digest(tmp_path / "empty") == "(the workspace is empty)"


def test_the_fingerprint_changes_with_the_content(tmp_path) -> None:
    workspace = Workspace(tmp_path)
    workspace.write("a.txt", "one")
    first = workspace_fingerprint(tmp_path)
    assert first == workspace_fingerprint(tmp_path)
    workspace.write("a.txt", "two")
    assert workspace_fingerprint(tmp_path) != first


def _tools(tmp_path, *, allow_exec=False, limit=3, data_dirs=()):
    stop = threading.Event()
    guard = LoopGuard(limit, stop)
    log = EventLog(tmp_path / "events.jsonl")
    tools = file_tools(
        Workspace(tmp_path / "ws", data_dirs=data_dirs),
        actor="worker-01",
        role="Engineer",
        log=log,
        guard=guard,
        allow_exec=allow_exec,
        command_timeout_s=5,
        max_command_timeout_s=10,
    )
    return {tool.get_function_name(): tool for tool in tools}, log, guard, stop


def test_tools_return_errors_as_text_and_log_each_call(tmp_path) -> None:
    tools, log, _, _ = _tools(tmp_path)
    assert set(tools) == {"write_file", "read_file", "edit_file", "list_files"}
    assert tools["write_file"](path="a.py", content="x = 1") == "wrote a.py (5 characters)"
    assert is_error(tools["read_file"](path="../x"))
    assert tools["list_files"](pattern=None) == "a.py"
    assert tools["read_file"](path="a.py", start_line=None, max_lines=None).endswith("x = 1")
    events = EventLog.read(log.path)
    assert [(e["tool"], e["ok"], e["path"]) for e in events] == [
        ("write_file", True, "a.py"),
        ("read_file", False, "../x"),
        ("list_files", True, ""),
        ("read_file", True, "a.py"),
    ]
    assert all(e["actor"] == "worker-01" and e["role"] == "Engineer" for e in events)
    assert [e["seq"] for e in events] == [0, 1, 2, 3]


def test_the_command_tool_exists_only_with_allow_exec(tmp_path) -> None:
    tools, _, _, _ = _tools(tmp_path, allow_exec=True)
    assert tools["run_command"](command="echo hi", timeout_s=None) == "exit code 0\nhi\n"
    assert tools["run_command"](command="sleep 30", timeout_s=1).startswith(ERROR_PREFIX)


def test_the_loop_guard_warns_and_then_stops_the_episode(tmp_path) -> None:
    tools, _, guard, stop = _tools(tmp_path, limit=3)
    tools["write_file"](path="a.txt", content="x")
    results = [tools["read_file"](path="a.txt") for _ in range(6)]
    assert not is_error(results[0]) and not is_error(results[1])
    assert "same `read_file` call 3 times" in results[2]
    assert not guard.tripped or stop.is_set()
    assert guard.tripped and stop.is_set()  # The sixth identical call stops the episode.
    # A different call starts the count again.
    other, _, other_guard, _ = _tools(tmp_path / "b", limit=3)
    other["write_file"](path="a.txt", content="x")
    for index in range(6):
        other["read_file"](path="a.txt", start_line=index + 1)
    assert not other_guard.tripped


def test_links_are_not_in_the_file_list_the_digest_or_the_fingerprint(tmp_path) -> None:
    workspace = Workspace(tmp_path / "ws")
    workspace.write("report.md", "The result.")
    secret = tmp_path / "secret.txt"
    secret.write_text("PRIVATE-KEY")
    (workspace.root / "leak.md").symlink_to(secret)
    (workspace.root / "broken.md").symlink_to(tmp_path / "missing.txt")
    assert workspace.files() == ["report.md"]
    digest = workspace_digest(workspace.root)
    assert "PRIVATE-KEY" not in digest and "leak.md" not in digest
    assert digest.startswith("1 files:")
    assert workspace_fingerprint(workspace.root)  # A broken link is not an error.


def test_the_file_list_of_a_digest_has_a_limit(tmp_path) -> None:
    workspace = Workspace(tmp_path)
    workspace.write("research_report.md", "The important result is 42.")
    for index in range(600):
        workspace.write(f"data/part_{index:04d}.csv", "1,2,3")
    digest = workspace_digest(tmp_path, max_chars=4000)
    assert len(digest) <= 4000
    assert "more files" in digest
    assert "The important result is 42." in digest


def test_a_command_does_not_leave_processes_in_the_background(tmp_path) -> None:
    import os
    import time

    workspace = Workspace(tmp_path)
    # A process that is in a fork when the group gets the signal can survive one signal.
    # Thus the test repeats the command: one signal left a process in 1 of 12 runs.
    for _ in range(40):
        result = workspace.run("(sleep 73; echo late > late.txt) > /dev/null 2>&1 & echo $$")
        assert result.ok
        group = int(result.output)  # The shell is the first process of its group.
        deadline = time.monotonic() + 2.0
        while True:
            try:
                os.killpg(group, 0)
            except ProcessLookupError:
                break  # The group has no process.
            except PermissionError:
                pass  # macOS: the group has only processes that ended.
            assert time.monotonic() < deadline, "a background process is still in the group"
            time.sleep(0.01)
    assert not (workspace.root / "late.txt").exists()


def test_the_protection_is_on_only_on_linux() -> None:
    # On Linux, the call changes this test process. That has no effect on the other tests.
    assert protect_process() is sys.platform.startswith("linux")


_READ_PARENT_ENVIRONMENT = """
import sys
from mass.workspace import Workspace, protect_process

workspace = Workspace(sys.argv[1])
# The parent of the shell of a command is this process. /proc has its start environment.
before = workspace.run("cat /proc/$PPID/environ")
print("before:", before.ok, "tml-secret" in before.output)
print("protected:", protect_process())
after = workspace.run("cat /proc/$PPID/environ")
print("after:", after.ok, "tml-secret" in after.output, "Permission denied" in after.output)
print("inherited:", "tml-secret" in workspace.run("env").output)
"""


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="/proc is a Linux interface")
def test_a_command_cannot_read_the_environment_of_the_mass_process(tmp_path) -> None:
    import os
    import subprocess

    # A new process, because the protection stays on for the life of a process.
    environment = {**os.environ, "TINKER_API_KEY": "tml-secret-for-the-test"}
    output = subprocess.run(
        [sys.executable, "-c", _READ_PARENT_ENVIRONMENT, str(tmp_path)],
        env=environment, capture_output=True, text=True, check=True,
    ).stdout  # fmt: skip
    # Without the protection, a command reads the key in /proc.
    assert "before: True True" in output
    assert "protected: True" in output
    assert "after: False False True" in output
    assert "inherited: False" in output  # A command does not get the key in its environment.


def test_the_loop_guard_can_forget_the_last_call_of_an_actor(tmp_path) -> None:
    tools, _, guard, _ = _tools(tmp_path, limit=2)
    tools["write_file"](path="a.txt", content="x")
    assert not is_error(tools["read_file"](path="a.txt"))
    guard.reset("worker-01")
    assert not is_error(tools["read_file"](path="a.txt"))
    assert is_error(tools["read_file"](path="a.txt"))
