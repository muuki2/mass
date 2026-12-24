"""The multi-agent workflow w_t and its structural guardrails.

A workflow is text that the executor adds to a task prompt. It describes an
orchestrator and its subagents:

* ``hops`` (h_t): the order in which the orchestrator calls the subagents.
* For each subagent j: its role r_j, its instruction u_j, and its output
  contract c_j. The contract says what the subagent returns to the
  orchestrator.

The optimizer proposes workflows as JSON. :func:`parse_workflow` reads a
proposal and :meth:`Workflow.validate` applies the guardrails. A proposal that
does not pass is not executed.
"""

from __future__ import annotations

import difflib
import hashlib
import json
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

__all__ = [
    "ORCHESTRATOR_ID",
    "Subagent",
    "Workflow",
    "WorkflowError",
    "WorkflowLimits",
    "edit_size",
    "extract_json",
    "parse_workflow",
    "seed_workflow",
    "workflow_diff",
]

ORCHESTRATOR_ID = "agent_orchestrator"
"""The ``agent_id`` of the orchestrator entry in the rendered workflow."""

WORKFLOW_HEADER = "Create an agent team with following agent candidates to solve this problem:"
"""The first line of a rendered workflow. It is the header of the paper's saved designs."""

_AGENT_ID = re.compile(r"^[a-z][a-z0-9_]{0,47}$")
_HOP_SEPARATOR = re.compile(r"\s*(?:->|→|,|;|\n)\s*")
_FENCE = re.compile(r"```(?:json|JSON)?\s*\n(.*?)```", re.DOTALL)


class WorkflowError(ValueError):
    """A workflow does not parse or does not pass the guardrails."""


@dataclass(frozen=True)
class WorkflowLimits:
    """The structural guardrails for a workflow.

    Attributes:
        min_agents: The smallest number of subagents.
        max_agents: The largest number of subagents.
        max_hops: The largest length of the hop sequence.
        max_role_chars: The largest length of a role.
        max_instruction_chars: The largest length of an instruction.
        max_contract_chars: The largest length of an output contract.
        max_total_chars: The largest length of the rendered workflow.
        require_contracts: Each subagent must have an output contract.
        require_hops: The workflow must have a hop sequence, and the sequence
            must contain each subagent.
    """

    min_agents: int = 1
    max_agents: int = 8
    max_hops: int = 24
    max_role_chars: int = 200
    max_instruction_chars: int = 4000
    max_contract_chars: int = 4000
    max_total_chars: int = 24000
    require_contracts: bool = True
    require_hops: bool = True


def _contract_text(value: Any) -> str:
    """Return an output contract as text. A JSON value becomes compact JSON."""
    if value is None:
        return ""
    if isinstance(value, str):
        return value.strip()
    return json.dumps(value, ensure_ascii=False, sort_keys=False)


def _contract_value(text: str) -> Any:
    """Return the JSON value of a contract that is JSON. If not, return the text."""
    if text[:1] in "{[":
        try:
            return json.loads(text)
        except json.JSONDecodeError:
            return text
    return text


@dataclass(frozen=True)
class Subagent:
    """One subagent of a workflow: (r_j, u_j, c_j).

    Attributes:
        agent_id: A short name in snake case.
        role: The role r_j.
        instruction: The instruction u_j.
        output_contract: The output contract c_j as text. A contract that is a
            JSON schema is its JSON text.
    """

    agent_id: str
    role: str
    instruction: str
    output_contract: str = ""

    def to_dict(self) -> dict[str, Any]:
        """Return a dict that you can write as JSON."""
        data: dict[str, Any] = {
            "agent_id": self.agent_id,
            "role": self.role,
            "instruction": self.instruction,
        }
        if self.output_contract:
            data["output_contract"] = _contract_value(self.output_contract)
        return data


@dataclass(frozen=True)
class Workflow:
    """A multi-agent workflow w = {h, (r_j, u_j, c_j)}.

    Attributes:
        agents: The subagents.
        hops: The agent IDs in the order of the calls. An ID can occur more than
            one time, for example for a recall. The seed workflow has no hops.
        orchestrator_role: The role of the orchestrator. It can be empty.
        orchestrator_instruction: The instruction of the orchestrator. It can
            be empty.
    """

    agents: tuple[Subagent, ...]
    hops: tuple[str, ...] = ()
    orchestrator_role: str = ""
    orchestrator_instruction: str = ""

    def to_dict(self) -> dict[str, Any]:
        """Return a dict that you can write as JSON."""
        return {
            "orchestrator": {
                "role": self.orchestrator_role,
                "instruction": self.orchestrator_instruction,
            },
            "hops": list(self.hops),
            "agents": [agent.to_dict() for agent in self.agents],
        }

    @classmethod
    def from_dict(cls, data: Any, limits: WorkflowLimits | None = None) -> Workflow:
        """Make a workflow from parsed JSON.

        The function accepts two forms:

        * A mapping with ``agents``, ``hops``, and an optional ``orchestrator``.
        * A list of agent entries, as in the paper. The entry with the ID
          ``agent_orchestrator`` is the orchestrator. It can contain ``hops``.

        Args:
            data: The parsed JSON.
            limits: The guardrails to apply. With ``None``, the function does
                not apply guardrails.

        Raises:
            WorkflowError: If the data has the wrong shape or does not pass
                ``limits``.
        """
        if isinstance(data, Mapping):
            entries = data.get("agents")
            orchestrator = data.get("orchestrator") or {}
            hops = data.get("hops")
        elif isinstance(data, list):
            entries, orchestrator, hops = data, {}, None
        else:
            raise WorkflowError("a workflow must be a JSON object or a JSON list of agents")
        if not isinstance(entries, list):
            raise WorkflowError("a workflow needs an 'agents' list")
        if not isinstance(orchestrator, Mapping):
            raise WorkflowError("'orchestrator' must be an object")

        agents: list[Subagent] = []
        for entry in entries:
            if not isinstance(entry, Mapping):
                raise WorkflowError("each agent must be an object")
            agent_id = str(entry.get("agent_id") or entry.get("id") or "").strip()
            if agent_id == ORCHESTRATOR_ID or (
                not orchestrator and "orchestrator" in agent_id.lower()
            ):
                orchestrator = entry
                continue
            contract = entry.get("output_contract", entry.get("contract"))
            agents.append(
                Subagent(
                    agent_id=agent_id,
                    role=str(entry.get("role") or "").strip(),
                    instruction=str(entry.get("instruction") or "").strip(),
                    output_contract=_contract_text(contract),
                )
            )
        if hops is None:
            hops = orchestrator.get("hops")
        workflow = cls(
            agents=tuple(agents),
            hops=_parse_hops(hops),
            orchestrator_role=str(orchestrator.get("role") or "").strip(),
            orchestrator_instruction=str(orchestrator.get("instruction") or "").strip(),
        )
        if limits is not None:
            workflow.validate(limits)
        return workflow

    def validate(self, limits: WorkflowLimits) -> None:
        """Apply the guardrails.

        Raises:
            WorkflowError: The message names each rule that the workflow breaks.
                The optimizer gets this message when it must correct a proposal.
        """
        problems: list[str] = []
        count = len(self.agents)
        if not limits.min_agents <= count <= limits.max_agents:
            problems.append(
                f"the workflow has {count} subagents; use {limits.min_agents} to "
                f"{limits.max_agents}"
            )
        ids = [agent.agent_id for agent in self.agents]
        for agent in self.agents:
            if not _AGENT_ID.match(agent.agent_id):
                problems.append(
                    f"agent_id {agent.agent_id!r} must be snake_case, start with a letter, "
                    "and have 48 characters or fewer"
                )
            if agent.agent_id == ORCHESTRATOR_ID:
                problems.append(f"{ORCHESTRATOR_ID!r} is reserved for the orchestrator")
            if not agent.role:
                problems.append(f"{agent.agent_id!r} has no role")
            elif len(agent.role) > limits.max_role_chars:
                problems.append(f"the role of {agent.agent_id!r} is too long")
            if not agent.instruction:
                problems.append(f"{agent.agent_id!r} has no instruction")
            elif len(agent.instruction) > limits.max_instruction_chars:
                problems.append(f"the instruction of {agent.agent_id!r} is too long")
            if limits.require_contracts and not agent.output_contract:
                problems.append(f"{agent.agent_id!r} has no output_contract")
            if len(agent.output_contract) > limits.max_contract_chars:
                problems.append(f"the output_contract of {agent.agent_id!r} is too long")
        if len(set(ids)) != len(ids):
            problems.append("agent_id values must be unique")
        unknown = sorted(set(self.hops) - set(ids))
        if unknown:
            problems.append(f"hops name unknown agents: {', '.join(unknown)}")
        if len(self.hops) > limits.max_hops:
            problems.append(f"hops has {len(self.hops)} entries; use {limits.max_hops} or fewer")
        if limits.require_hops:
            if not self.hops:
                problems.append("hops is empty; give the order of the subagent calls")
            missing = [agent_id for agent_id in ids if agent_id not in self.hops]
            if self.hops and missing:
                problems.append(f"hops does not contain: {', '.join(missing)}")
        if len(self.render()) > limits.max_total_chars:
            problems.append(f"the workflow is longer than {limits.max_total_chars} characters")
        if problems:
            raise WorkflowError("; ".join(problems))

    def render(self) -> str:
        """Return the workflow text that the executor adds to the task prompt.

        The text is a header line and a JSON list. The first entry is the
        orchestrator, with the hop sequence. The other entries are the subagents.
        """
        entries: list[dict[str, Any]] = []
        if self.hops or self.orchestrator_role or self.orchestrator_instruction:
            orchestrator: dict[str, Any] = {"agent_id": ORCHESTRATOR_ID}
            if self.orchestrator_role:
                orchestrator["role"] = self.orchestrator_role
            if self.orchestrator_instruction:
                orchestrator["instruction"] = self.orchestrator_instruction
            if self.hops:
                orchestrator["hops"] = list(self.hops)
            entries.append(orchestrator)
        entries.extend(agent.to_dict() for agent in self.agents)
        return WORKFLOW_HEADER + "\n" + json.dumps(entries, indent=2, ensure_ascii=False)

    @property
    def fingerprint(self) -> str:
        """A short hash of the content. Two workflows with equal content have the same hash."""
        encoded = json.dumps(self.to_dict(), sort_keys=True, ensure_ascii=False)
        return hashlib.sha256(encoded.encode("utf-8")).hexdigest()[:12]

    @property
    def has_structure(self) -> bool:
        """``True`` if the workflow has hops and each subagent has an output contract."""
        return bool(self.hops) and all(agent.output_contract for agent in self.agents)

    def hop_text(self) -> str:
        """The hop sequence as one line of text, for analysis."""
        return " -> ".join(self.hops)


def _parse_hops(value: Any) -> tuple[str, ...]:
    if value is None:
        return ()
    if isinstance(value, str):
        return tuple(part for part in _HOP_SEPARATOR.split(value.strip()) if part)
    if isinstance(value, Sequence):
        hops: list[str] = []
        for item in value:
            if isinstance(item, Mapping):
                item = item.get("agent_id") or item.get("agent") or ""
            hops.extend(_parse_hops(str(item)))
        return tuple(hops)
    raise WorkflowError("'hops' must be a list of agent_id values")


def extract_json(text: str) -> Any:
    """Return the first JSON object or JSON list in ``text``.

    A model can put text before and after the JSON, or put the JSON in a code
    fence. The function reads a fenced block first. If there is none, it reads
    the first position at which a JSON object or list starts.

    Raises:
        WorkflowError: If the text contains no JSON object and no JSON list.
    """
    candidates = [match.group(1) for match in _FENCE.finditer(text)]
    candidates.append(text)
    decoder = json.JSONDecoder()
    for candidate in candidates:
        for index, char in enumerate(candidate):
            if char not in "{[":
                continue
            try:
                value, _ = decoder.raw_decode(candidate, index)
            except json.JSONDecodeError:
                continue
            if isinstance(value, dict | list) and value:
                return value
    raise WorkflowError("the response contains no JSON object")


def parse_workflow(text: str, limits: WorkflowLimits | None = None) -> Workflow:
    """Read a workflow from the response of the optimizer.

    Args:
        text: The response. It contains one JSON object or one JSON list.
        limits: The guardrails to apply.

    Raises:
        WorkflowError: If the response has no workflow, or if the workflow does
            not pass ``limits``.
    """
    return Workflow.from_dict(extract_json(text), limits)


def seed_workflow() -> Workflow:
    """Return the initial workflow w^(0).

    It is a general team of three roles. It has no hop sequence and no output
    contracts. Workflow search adds this structure.
    """
    return Workflow(
        agents=(
            Subagent(
                agent_id="agent_engineer",
                role="Research Engineer",
                instruction=(
                    "Implement the data, method and experiment code that the task needs. "
                    "Run it and make sure that it works."
                ),
            ),
            Subagent(
                agent_id="agent_analyst",
                role="Experiment Analyst",
                instruction=(
                    "Run the experiments and the ablations. Write the metrics and the plots "
                    "that the task requires."
                ),
            ),
            Subagent(
                agent_id="agent_writer",
                role="Report Writer",
                instruction=(
                    "Write the research report and the manifest from the code and the "
                    "results that exist in the workspace."
                ),
            ),
        )
    )


def edit_size(old: Workflow, new: Workflow) -> float:
    """Return the fraction of tokens that ``new`` rewrites, in ``[0, 1]``.

    The function aligns the two rendered workflows by their longest common
    blocks of whitespace-separated tokens. The result is the fraction of the
    longer text that is in no common block.
    """
    a, b = old.render().split(), new.render().split()
    matcher = difflib.SequenceMatcher(None, a, b, autojunk=False)
    matched = sum(block.size for block in matcher.get_matching_blocks())
    return 1.0 - matched / max(len(a), len(b), 1)


def workflow_diff(old: Workflow, new: Workflow) -> str:
    """Return a unified diff of two rendered workflows."""
    lines = difflib.unified_diff(
        old.render().splitlines(), new.render().splitlines(), "previous", "proposal", lineterm=""
    )
    return "\n".join(lines)
