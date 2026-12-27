"""The multi-agent executor A(x_t + w_t; L): one orchestrator and its sub-agents.

The executor runs one episode. An episode is one execution of a task prompt by
a coding agent:

* The orchestrator is a CAMEL ``ChatAgent`` with file tools and the ``agent``
  tool. With the ``agent`` tool, it gives an assignment to a sub-agent.
* Each call of the ``agent`` tool starts a new worker. A worker is a
  ``ChatAgent`` with the file tools. It works in the same workspace and
  returns a report.
* The orchestrator and all workers use the same model weights.

camel-tinker records each model call. The orchestrator and each worker have
their own agent ID. Thus each of them gives one training conversation.

An episode leaves these files in its folder:

* ``workspace/``: the deliverable workspace y_t.
* ``trajectory.jsonl``: the recorded model calls, which are the trajectory.
* ``events.jsonl``: the tool calls, for the behavioral audit.
* ``episode.json``: the status, the prompts and the token usage.
* ``context/``: the summaries that CAMEL wrote, if an agent got near its
  context limit.
"""

from __future__ import annotations

import json
import logging
import shutil
import threading
import time
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from camel.agents import ChatAgent
from camel.toolkits import FunctionTool
from camel.utils.context_utils import ContextUtility
from camel_tinker import TrajectoryRecorder, load_records

from .files import write_json
from .models import BackendFactory, SamplingBudgetExceeded
from .prompts import ORCHESTRATOR_SYSTEM, WORKER_SYSTEM, compose_prompt
from .tasks import Task
from .tools import ERROR_PREFIX, ORCHESTRATOR, EventLog, LoopGuard, file_tools
from .workflow import Workflow
from .workspace import Workspace

__all__ = ["AgentConfig", "Episode", "MultiAgentExecutor"]

logger = logging.getLogger(__name__)

# An episode with one of these statuses did not run to an end of its own. A
# later run executes it again.
_RETRY_STATUSES = frozenset({"error", "budget"})


@dataclass(frozen=True)
class AgentConfig:
    """The settings of the coding agent. They are the same for each model generation.

    Attributes:
        allow_exec: Give the agents the ``run_command`` tool. The commands that
            the model writes then run on this machine. The default is off.
        command_timeout_s: The time limit of a command that sets none.
        max_command_timeout_s: The largest time limit that a command can set.
        orchestrator_max_turns: The largest number of model calls of the
            orchestrator.
        worker_max_turns: The largest number of model calls of one worker.
        max_worker_calls: The largest number of ``agent`` calls in an episode.
        episode_timeout_s: The time limit of an episode. ``None`` sets no limit.
        loop_limit: The number of identical tool calls, one after the other,
            that an agent can make before the tool returns an error. At two
            times this number, the episode stops. 0 sets no limit.
        context_tokens: The token limit that CAMEL applies to the context of an
            agent. With ``None``, the executor uses the context length that
            Tinker reports for the model, minus the largest completion. If
            Tinker reports none, CAMEL applies no limit.
        summarize_threshold: The percentage of ``context_tokens`` at which
            CAMEL replaces the history with a summary. ``None`` sets this off.
        isolate_home: Give commands a ``HOME`` in the workspace.
        error_retries: The number of new executions of an episode in which a
            model call failed.
        stalled_call_s: If an episode gets to its time limit and one of its
            model calls took this number of seconds or more, the episode has
            the status ``"error"`` and not ``"timeout"``: the service or the
            network stopped the call, not the model. ``None`` turns this off.
        data_dirs: Folders with the data of the tasks, which are not in the
            workspaces. The ``read_file`` tool also reads a file of these
            folders, by its absolute path. No file tool writes to them. A
            command (``allow_exec``) reads each file that the process can read,
            with or without this setting.
    """

    allow_exec: bool = False
    command_timeout_s: float = 120.0
    max_command_timeout_s: float = 900.0
    orchestrator_max_turns: int = 60
    worker_max_turns: int = 40
    max_worker_calls: int = 24
    episode_timeout_s: float | None = 3600.0
    loop_limit: int = 4
    context_tokens: int | None = None
    summarize_threshold: int | None = 80
    isolate_home: bool = True
    error_retries: int = 1
    stalled_call_s: float | None = 1200.0
    data_dirs: tuple[str, ...] = ()


@dataclass
class Episode:
    """The result of one execution: the trajectory and the workspace (tau, y).

    Attributes:
        episode_id: The ID of the episode. It is the run ID of the records.
        task_id: The task.
        directory: The folder of the episode.
        status: How the episode ended. ``"completed"``: the orchestrator gave a
            final answer. ``"max_turns"``, ``"truncated"``, ``"timeout"`` and
            ``"loop_halt"``: a limit stopped it. ``"budget"``: the sampling
            budget stopped it. ``"error"``: a call failed.
        prompt: The prompt that the orchestrator got: the task, and the
            workflow and the directive if the episode had them.
        bare_prompt: The bare task prompt x_t.
        model: The model name or the checkpoint path.
        seed: The sampling seed.
        workflow: The fingerprint of the workflow. Empty for a bare-prompt
            episode.
        final_answer: The last message of the orchestrator.
        error: The error message, if the status is ``"error"``.
        worker_calls: The number of workers that returned a report.
        usage: The requests and the tokens, for the orchestrator and for the
            workers.
        wall_s: The duration in seconds.
    """

    episode_id: str
    task_id: str
    directory: Path
    status: str
    prompt: str
    bare_prompt: str
    model: str = ""
    seed: int | None = None
    workflow: str = ""
    final_answer: str = ""
    error: str = ""
    worker_calls: int = 0
    usage: dict[str, dict[str, int]] = field(default_factory=dict)
    wall_s: float = 0.0

    @property
    def workspace(self) -> Path:
        """The folder of the deliverable workspace."""
        return self.directory / "workspace"

    @property
    def trajectory(self) -> Path:
        """The JSONL file of the recorded model calls."""
        return self.directory / "trajectory.jsonl"

    @property
    def events(self) -> Path:
        """The JSONL file of the tool calls."""
        return self.directory / "events.jsonl"

    @property
    def completed(self) -> bool:
        """``True`` if the orchestrator gave a final answer."""
        return self.status == "completed"

    @property
    def generated_tokens(self) -> int:
        """The completion tokens of all requests of the episode (N_gen in the paper)."""
        return sum(group.get("completion_tokens", 0) for group in self.usage.values())

    def to_dict(self) -> dict[str, Any]:
        """Return a dict that you can write as JSON. It has no folder path."""
        data = dict(self.__dict__)
        del data["directory"]
        return data

    def save(self) -> None:
        """Write ``episode.json`` in the folder of the episode."""
        write_json(self.directory / "episode.json", self.to_dict())

    @classmethod
    def load(cls, directory: str | Path) -> Episode:
        """Read the episode of a folder."""
        folder = Path(directory)
        data = json.loads((folder / "episode.json").read_text(encoding="utf-8"))
        return cls(directory=folder, **data)

    @classmethod
    def load_if_final(cls, directory: str | Path) -> Episode | None:
        """Read the episode of a folder, if it ran to an end of its own."""
        if not (Path(directory) / "episode.json").is_file():
            return None
        episode = cls.load(directory)
        return None if episode.status in _RETRY_STATUSES else episode


def _usage(trajectory: Path) -> tuple[dict[str, dict[str, int]], str | None]:
    """Count the requests and the tokens of a trajectory, and find the last orchestrator finish."""
    groups = {
        name: {"requests": 0, "prompt_tokens": 0, "completion_tokens": 0}
        for name in ("orchestrator", "workers")
    }
    last_finish: str | None = None
    if not trajectory.is_file():
        return groups, last_finish
    for record in load_records(trajectory):
        is_orchestrator = record.get("agent_id") == ORCHESTRATOR
        group = groups["orchestrator" if is_orchestrator else "workers"]
        usage = record.get("usage") or {}
        group["requests"] += 1
        group["prompt_tokens"] += int(usage.get("prompt_tokens") or 0)
        group["completion_tokens"] += int(usage.get("completion_tokens") or 0)
        if is_orchestrator and record.get("error") is None:
            last_finish = record.get("finish_reason")
    return groups, last_finish


def _longest_call(trajectory: Path) -> float:
    """Return the time of the longest model call of a trajectory, in seconds."""
    if not trajectory.is_file():
        return 0.0
    return max((float(r.get("latency_s") or 0.0) for r in load_records(trajectory)), default=0.0)


class MultiAgentExecutor:
    """Run episodes of the orchestrator and its sub-agents.

    Args:
        config: The settings of the coding agent.
    """

    def __init__(self, config: AgentConfig | None = None) -> None:
        self.config = config or AgentConfig()

    def run(
        self,
        task: Task,
        model: BackendFactory,
        directory: str | Path,
        *,
        workflow: Workflow | None = None,
        directive: str | None = None,
        seed: int | None = None,
        episode_id: str | None = None,
    ) -> Episode:
        """Execute a task one time and return the episode.

        If the folder contains an episode of the same prompt, model and seed
        that ran to its end, the function returns that episode and does not
        call the model. Thus a run that stopped can continue. An episode of a
        different prompt, model or seed is executed again.

        If a model call fails, the function executes the episode again, up to
        ``error_retries`` times.

        Args:
            task: The task.
            model: The model of the orchestrator and of the workers.
            directory: The folder of the episode. If it exists, it must be
                empty or contain only the files of an episode.
            workflow: The workflow w_t. With ``None``, the prompt is the bare
                task prompt.
            directive: Text that follows the workflow, for example
                :data:`mass.prompts.TEACHER_DIRECTIVE`.
            seed: The sampling seed.
            episode_id: The ID of the episode. The default is the name of the
                task and of the folder.

        Raises:
            SamplingBudgetExceeded: If the sampling budget stopped the episode.
            ValueError: If the folder contains files that are not the files of
                an episode. The function does not remove such a folder.
        """
        folder = Path(directory)
        prompt = compose_prompt(task.prompt, workflow, directive)
        cached = Episode.load_if_final(folder)
        if cached is not None and (cached.prompt, cached.model, cached.seed) == (
            prompt,
            model.name,
            seed,
        ):
            return cached
        episode = Episode(
            episode_id=episode_id or f"{task.task_id}-{folder.name}",
            task_id=task.task_id,
            directory=folder,
            status="error",
            prompt=prompt,
            bare_prompt=task.prompt.strip(),
            model=model.name,
            seed=seed,
            workflow=workflow.fingerprint if workflow is not None else "",
        )
        for attempt in range(self.config.error_retries + 1):
            _clear_episode_folder(folder)
            self._execute(episode, model)
            if episode.status != "error":
                break
            logger.warning(
                "episode %s failed (attempt %d): %s", episode.episode_id, attempt + 1, episode.error
            )
        return episode

    def _execute(self, episode: Episode, model: BackendFactory) -> None:
        """Run the agents of one episode and write the result to ``episode``."""
        config = self.config
        seed = episode.seed
        episode.final_answer, episode.error = "", ""
        workspace = Workspace(
            episode.workspace, isolate_home=config.isolate_home, data_dirs=config.data_dirs
        )
        recorder = TrajectoryRecorder(episode.trajectory, run_id=episode.episode_id)
        log = EventLog(episode.events)
        stop = threading.Event()
        guard = LoopGuard(config.loop_limit, stop)
        timed_out = threading.Event()
        workers = {"started": 0, "returned": 0}
        budget_error: list[SamplingBudgetExceeded] = []
        worker_failures: list[Exception] = []
        # CAMEL keeps the context of an agent below this number of tokens.
        context_tokens = config.context_tokens or getattr(model, "context_tokens", None)

        def tools_for(actor: str, role: str) -> list[FunctionTool]:
            return file_tools(
                workspace,
                actor=actor,
                role=role,
                log=log,
                guard=guard,
                allow_exec=config.allow_exec,
                command_timeout_s=config.command_timeout_s,
                max_command_timeout_s=config.max_command_timeout_s,
            )

        def new_agent(agent_id: str, system: str, tools: list[FunctionTool], turns: int) -> Any:
            index = workers["started"] if agent_id != ORCHESTRATOR else 0
            chat_agent = ChatAgent(
                system_message=system,
                model=model.backend(
                    agent_id=agent_id,
                    recorder=recorder,
                    seed=None if seed is None else seed + index,
                ),
                tools=list(tools),
                max_iteration=turns,
                stop_event=stop,
                agent_id=agent_id,
                token_limit=context_tokens,
                summarize_threshold=config.summarize_threshold,
                tool_execution_timeout=None,
                # A step timeout would run the step in a new thread.
                step_timeout=None,
            )
            # CAMEL writes each summary of a long context to a file. Keep these files in
            # the folder of the episode, and not in the current folder of the process.
            chat_agent.set_context_utility(
                ContextUtility(
                    working_directory=str(episode.directory / "context" / agent_id),
                    create_folder=False,
                    use_session_subfolder=False,
                )
            )
            return chat_agent

        def agent(
            role: str,
            prompt: str,
            subagent_type: str = "general-purpose",
            run_in_background: bool = False,
        ) -> str:
            """Give one assignment to a sub-agent and return its report.

            The sub-agent works in the same workspace. It sees only the prompt
            and the files. The call returns when the sub-agent has finished.

            Args:
                role (str): The role of the sub-agent, as the team definition names it.
                prompt (str): The complete assignment for the sub-agent.
                subagent_type (str): The type of the sub-agent. Use "general-purpose".
                run_in_background (bool): Must be false.

            Returns:
                str: The report of the sub-agent.
            """
            role_name = (role or "").strip() or "general-purpose"
            # A delegation is progress: the orchestrator can then do the same check again.
            guard.reset(ORCHESTRATOR)
            if _is_true(run_in_background):
                log.add(ORCHESTRATOR, "orchestrator", "agent", ok=False, detail="background")
                return (
                    f"{ERROR_PREFIX} background agents are not available. Set "
                    "run_in_background to false."
                )
            if not (prompt or "").strip():
                log.add(ORCHESTRATOR, "orchestrator", "agent", ok=False, detail="empty prompt")
                return (
                    f"{ERROR_PREFIX} the prompt is empty. Give the sub-agent a complete assignment."
                )
            if workers["started"] >= config.max_worker_calls:
                log.add(ORCHESTRATOR, "orchestrator", "agent", ok=False, detail="call limit")
                return (
                    f"{ERROR_PREFIX} the limit of {config.max_worker_calls} sub-agent calls is "
                    "reached. Complete the task with the files that exist."
                )
            workers["started"] += 1
            worker_id = f"worker-{workers['started']:02d}"
            log.add(worker_id, role_name, "start", detail=prompt)
            try:
                worker = new_agent(
                    worker_id,
                    WORKER_SYSTEM,
                    tools_for(worker_id, role_name),
                    config.worker_max_turns,
                )
                response = worker.step(f"Role: {role_name}\n\n{prompt.strip()}")
            except SamplingBudgetExceeded as exc:
                budget_error.append(exc)
                stop.set()
                log.add(worker_id, role_name, "return", ok=False, detail="sampling budget")
                return f"{ERROR_PREFIX} the sub-agent stopped: the sampling budget is used."
            except Exception as exc:
                # A failed model call is a failure of the episode, and not a result of
                # the team. The episode stops, and it is executed again.
                worker_failures.append(exc)
                stop.set()
                log.add(worker_id, role_name, "return", ok=False, detail=str(exc))
                return f"{ERROR_PREFIX} the sub-agent failed: {exc}"
            report = response.msgs[0].content if response.msgs else ""
            # A worker that a limit stopped ends with a tool call, and not with a report.
            finished = "stop" in (response.info.get("termination_reasons") or [])
            if not finished or not report.strip():
                log.add(worker_id, role_name, "return", ok=False, detail="no report")
                partial = f" Its last message: {report.strip()}" if report.strip() else ""
                return f"{ERROR_PREFIX} the sub-agent stopped without a report.{partial}"
            workers["returned"] += 1
            log.add(worker_id, role_name, "return", ok=True)
            return str(report)

        def on_timeout() -> None:
            timed_out.set()
            stop.set()

        timer: threading.Timer | None = None
        if config.episode_timeout_s is not None:
            timer = threading.Timer(config.episode_timeout_s, on_timeout)
            timer.daemon = True
            timer.start()
        started = time.perf_counter()
        failure: Exception | None = None
        try:
            orchestrator = new_agent(
                ORCHESTRATOR,
                ORCHESTRATOR_SYSTEM,
                [*tools_for(ORCHESTRATOR, "orchestrator"), FunctionTool(agent)],
                config.orchestrator_max_turns,
            )
            response = orchestrator.step(episode.prompt)
            episode.final_answer = response.msgs[0].content if response.msgs else ""
        except SamplingBudgetExceeded as exc:
            budget_error.append(exc)
        except Exception as exc:
            failure = exc
        finally:
            if timer is not None:
                timer.cancel()

        episode.wall_s = round(time.perf_counter() - started, 3)
        episode.worker_calls = workers["returned"]
        episode.usage, last_finish = _usage(episode.trajectory)
        if budget_error:
            episode.status = "budget"
        elif failure is not None or worker_failures:
            cause = failure if failure is not None else worker_failures[0]
            episode.status, episode.error = "error", f"{type(cause).__name__}: {cause}"
        elif timed_out.is_set():
            longest = _longest_call(episode.trajectory)
            if config.stalled_call_s is not None and longest >= config.stalled_call_s:
                # A request that waits for the service or the network is not work of the
                # model. The episode is not a result, and the next start executes it again.
                episode.status = "error"
                episode.error = (
                    f"the episode got to its time limit, and one model call took {longest:.0f} "
                    "seconds: the service or the network stopped the call"
                )
            else:
                episode.status = "timeout"
        elif guard.tripped:
            episode.status = "loop_halt"
        else:
            episode.status = _FINISH_STATUS.get(last_finish or "", "error")
            if episode.status == "error":
                episode.error = f"the orchestrator ended with finish_reason {last_finish!r}"
        episode.save()
        if budget_error:
            raise budget_error[0]


_FINISH_STATUS: Mapping[str, str] = {
    "stop": "completed",
    "tool_calls": "max_turns",
    "length": "truncated",
}

_EPISODE_FILES = frozenset(
    {"episode.json", "trajectory.jsonl", "events.jsonl", "workspace", "context"}
)


def _clear_episode_folder(folder: Path) -> None:
    """Make an empty folder for an episode.

    The function removes the files of an earlier episode. It refuses a folder
    that has other content, so that a wrong path does not remove the files of
    the user.
    """
    if folder.exists():
        names = {path.name for path in folder.iterdir()}
        unknown = sorted(name for name in names - _EPISODE_FILES if not name.startswith("."))
        if not folder.is_dir() or unknown:
            raise ValueError(
                f"{folder} is not the folder of an episode (it contains {unknown[:3]}); "
                "give an empty folder"
            )
        shutil.rmtree(folder)
    folder.mkdir(parents=True)


def _is_true(value: Any) -> bool:
    """Read a boolean tool argument. A model can give it as text."""
    if isinstance(value, str):
        return value.strip().lower() in ("true", "1", "yes")
    return bool(value)
