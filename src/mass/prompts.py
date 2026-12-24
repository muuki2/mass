"""The prompts of MASS: the directives, the agent system prompts, x_eval and x_opt.

The teacher execution directive is the text of Appendix B.3 of the paper,
without a change. The other prompts are ours: the paper gives only an overview
of x_eval and x_opt.
"""

from __future__ import annotations

from collections.abc import Sequence

from .workflow import Workflow, WorkflowLimits

__all__ = [
    "EVALUATOR_SYSTEM",
    "GENERIC_DIRECTIVE",
    "OPTIMIZER_SYSTEM",
    "ORCHESTRATOR_SYSTEM",
    "TEACHER_DIRECTIVE",
    "WORKER_SYSTEM",
    "compose_prompt",
    "evaluation_prompt",
    "optimization_prompt",
]

_RULES_2_TO_7 = """\
2. Foreground only. Every `agent` call must set `run_in_background: false`, so the worker's \
report comes back before you continue. Never launch background agents.

3. One stage at a time. Launch a worker only when the inputs it needs already exist on disk. \
Launch several workers in one turn only if their tasks are independent and they write to \
disjoint files.

4. Self-contained instructions. A worker sees nothing but your prompt and the filesystem. Each \
prompt must include: the role's instruction from the team definition above; the absolute \
workspace path; the exact files to create or modify; the interfaces or artifacts produced by \
earlier stages that it must use; the command(s) to run to verify its work; and the report you \
expect back (files written, commands run with results, key numbers, known problems).

5. Verify before you build on it. After each report, check the worker's output yourself (run \
the entry point, inspect the artifacts). If the check fails or the report shows problems, \
re-delegate to the same role with a corrected, narrower instruction instead of fixing it \
yourself.

6. Bounded work. Give each worker one deliverable it can finish in a single run: a handful of \
files and one verification command. Split large roles into several sequential calls.

7. Finish cleanly. Do not end your turn while a worker is running. Your final answer must \
summarize every worker call: role, what it was asked, status, and what you verified."""

TEACHER_DIRECTIVE = (
    """\
## Execution requirements for the agent team (mandatory)

1. Run the team for real. Every non-orchestrator role listed above must be executed as a \
separate sub-agent through the `agent` tool (subagent_type "general-purpose"). Simulating a \
role in your own turn does not count. You, the orchestrator, do not write pipeline or analysis \
code yourself; you set up the project, delegate, verify, and integrate.

"""
    + _RULES_2_TO_7
)
"""The teacher execution directive (paper, Appendix B.3).

The executor adds it after the workflow when it collects teacher trajectories.
It is not in the bare-prompt evaluation, and the dataset builder removes it
from the first message of the orchestrator.
"""

GENERIC_DIRECTIVE = (
    """\
## Execution requirements for the agent team (mandatory)

1. Form a team and run it for real. Choose three to six specialist roles for this task and \
write down the team definition before the first call. Every role must be executed as a \
separate sub-agent through the `agent` tool (subagent_type "general-purpose"). Simulating a \
role in your own turn does not count. You, the orchestrator, do not write pipeline or analysis \
code yourself; you set up the project, delegate, verify, and integrate.

"""
    + _RULES_2_TO_7
)
"""The generic directive of the control in Appendix C.4.

It gives no optimized workflow. The model selects the roles itself and then
follows rules 2 to 7 of the teacher directive. The paper does not print its
first rule; this one is ours.
"""

_WORKSPACE_RULES = """\
Workspace
- The workspace root is the current directory `.`. Give paths relative to it. If an instruction \
asks for the absolute workspace path, use `.`.
- Each deliverable must be a file in the workspace. Text in your answer is not a deliverable.
- Other agents can read and change the same files. Read a file before you build on it."""

ORCHESTRATOR_SYSTEM = (
    """\
You are a coding agent. You solve research-programming tasks in a workspace directory.

"""
    + _WORKSPACE_RULES
    + """

Tools
- `write_file`, `read_file`, `edit_file`, `list_files`: work with the files in the workspace.
- `run_command`: run a shell command in the workspace, if this tool is available.
- `agent`: give one bounded assignment to a sub-agent. The sub-agent works in the same \
workspace. It sees only the prompt that you write, and it returns a report.

Rules
- Do the work with tool calls. Verify results before you report them.
- Do not invent results. A number in a report must come from a file or a command output.
- When the task is complete, give a final summary without a tool call."""
)
"""The system prompt of the orchestrator. Bare-prompt runs and workflow runs use the same text."""

WORKER_SYSTEM = (
    """\
You are a sub-agent of a coding agent. The orchestrator gives you one assignment. You complete \
it in the shared workspace and return a report.

"""
    + _WORKSPACE_RULES
    + """

Tools
- `write_file`, `read_file`, `edit_file`, `list_files`: work with the files in the workspace.
- `run_command`: run a shell command in the workspace, if this tool is available.

Rules
- Do only the assignment. Do not start other work.
- Verify your work before you report it.
- Do not invent results. A number in your report must come from a file or a command output.
- End with a report and no tool call. The report gives: the files that you wrote or changed, \
the commands that you ran with their results, the key numbers, and the known problems. If the \
assignment gives an output contract, the report follows it."""
)
"""The system prompt of a worker (sub-agent)."""

EVALUATOR_SYSTEM = """\
You are a strict reviewer of research-programming deliverables. You compare two workspaces that \
were made for the same task, and you decide which workspace is the better deliverable."""

OPTIMIZER_SYSTEM = """\
You design multi-agent workflows for a coding agent. A workflow is added to a task prompt. It \
tells an orchestrator which sub-agents to call, in which order, with which instructions, and \
what each sub-agent must return."""

_STRUCTURE_EMPHASIS = """\
Improve the communication structure first. Roles and instructions come second.
1. Hops: the order of the sub-agent calls. Say what must exist before each call, and where a \
failed check goes back to (a recall of an earlier sub-agent with a narrower assignment).
2. Output contracts: what each sub-agent returns to the orchestrator. Name the fields, the \
artifacts and the validation results that the orchestrator and the later hops use.
Change a role or an instruction only if the new structure needs the change."""


def compose_prompt(task_prompt: str, workflow: Workflow | None, directive: str | None) -> str:
    """Return x_t, with the workflow and the directive added if you give them.

    This is the prompt concatenation of the paper: ``x_t`` + ``w_t`` + directive.
    """
    parts = [task_prompt.strip()]
    if workflow is not None:
        parts.append(workflow.render())
    if directive:
        parts.append(directive.strip())
    return "\n\n".join(parts)


def evaluation_prompt(task_prompt: str, digest_a: str, digest_b: str) -> str:
    """Return x_eval for one comparison of two workspaces.

    The response gives a rationale and then one line ``VERDICT: A``,
    ``VERDICT: B`` or ``VERDICT: TIE``. The rationale is the feedback that the
    optimizer gets.
    """
    return f"""\
# Task

{task_prompt.strip()}

# Workspace A

{digest_a}

# Workspace B

{digest_b}

# Instructions

Compare the two workspaces as deliverables for the task.
- Judge these points: the required deliverables exist; the method is correct; the reported \
numbers come from the code and the result files; the work can be reproduced; the report is \
clear and honest.
- Do not prefer a workspace because it is longer.
- Give a lower rating to results that are invented, that are placeholders, or that disagree \
with one another.

First give your rationale. Name the differences that decide the comparison. For the weaker \
workspace, say what went wrong and which hand-off or which check between the agents would \
have prevented it.

Then end with one line in exactly this form:
VERDICT: A
or
VERDICT: B
or
VERDICT: TIE"""


def optimization_prompt(
    task_prompt: str,
    best: Workflow,
    previous: Workflow,
    feedback: Sequence[str],
    limits: WorkflowLimits,
    *,
    correction: str | None = None,
) -> str:
    """Return x_opt: the request for the next workflow.

    Args:
        task_prompt: The bare task prompt.
        best: The retained best workflow w*.
        previous: The most recent workflow w^(i-1).
        feedback: The feedback history D_t, one text for each iteration.
        limits: The guardrails that the proposal must pass.
        correction: The reason why the last response was refused. The optimizer
            must correct it.
    """
    import json

    best_json = json.dumps(best.to_dict(), indent=2, ensure_ascii=False)
    if previous.fingerprint == best.fingerprint:
        previous_json = "The most recent workflow is the current best workflow."
    else:
        previous_json = json.dumps(previous.to_dict(), indent=2, ensure_ascii=False)
    history = "\n\n".join(feedback) if feedback else "No feedback yet."
    correction_text = (
        f"\n# Correction\n\nYour last response was refused: {correction}\nGive a corrected "
        "workflow.\n"
        if correction
        else ""
    )
    return f"""\
# Task

{task_prompt.strip()}

# Current best workflow

{best_json}

# Most recent workflow

{previous_json}

# Evaluator feedback history

{history}

# Structure emphasis

{_STRUCTURE_EMPHASIS}

# Guardrails

- Use {limits.min_agents} to {limits.max_agents} sub-agents. Each `agent_id` is unique and in \
snake_case.
- `hops` gives the `agent_id` values in the order of the calls. An ID can occur again for a \
recall. Each sub-agent occurs one time or more. Use {limits.max_hops} hops or fewer.
- Each sub-agent has a `role`, an `instruction` and an `output_contract`.
- The full workflow has fewer than {limits.max_total_chars} characters.
- The proposal must be different from the current best workflow and from the most recent \
workflow.
{correction_text}
# Output

Return one JSON object and no other text:
{{"orchestrator": {{"role": "...", "instruction": "..."}}, "hops": ["agent_id", "..."], \
"agents": [{{"agent_id": "...", "role": "...", "instruction": "...", "output_contract": \
{{"...": "..."}}}}]}}"""
