"""Workflow-information estimates (paper, Section 4.3 and Appendix F).

The analysis asks where a workflow keeps the information about its task. It
looks at four components of each subagent: the role, the instruction, the
output contract, and the hop sequence of its workflow.

* **Task information** ``I(Z_c; T)``: how much the embedding of a component
  tells about the embedding of the task description. The estimate uses the
  canonical correlations ``k_j`` between the two: ``-1/2 * sum(log(1 - k_j^2))``.
* **Component redundancy** ``TC(Z)``: the total correlation of the four
  components: ``1/2 * (sum(logdet S_c) - logdet S)``. The task-centered
  version subtracts the mean of each task first.
* **Permutation adjustment**: the estimate minus the same estimate on
  shuffled data, as a mean over repetitions.

All estimates are Gaussian proxies in nats. They describe the text of the
workflows. They do not measure the messages of an execution.

The paper uses two text-embedding models. This module takes any embedding
function. :func:`hashing_embedder` is a function without a model and without
a download, for tests and for a first look. For the numbers of a report, give
a sentence-embedding model.
"""

from __future__ import annotations

import hashlib
import itertools
import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass

import numpy as np

from ..workflow import Workflow

__all__ = [
    "COMPONENTS",
    "ComponentEmbeddings",
    "Embedder",
    "embed_workflows",
    "hashing_embedder",
    "information_report",
    "permutation_adjusted",
    "task_information",
    "total_correlation",
    "whiten",
]

COMPONENTS = ("role", "instruction", "contract", "hop")
"""The four workflow components of the analysis."""

Embedder = Callable[[Sequence[str]], np.ndarray]
"""A function that gives one embedding row for each text."""

_WORD = re.compile(r"[a-z0-9_]+")


def hashing_embedder(dim: int = 256) -> Embedder:
    """Return an embedding function that needs no model: hashed word and bigram counts."""

    def embed(texts: Sequence[str]) -> np.ndarray:
        rows = np.zeros((len(texts), dim))
        for row, text in zip(rows, texts, strict=True):
            words = _WORD.findall(text.lower())
            for gram in [*words, *(f"{a} {b}" for a, b in itertools.pairwise(words))]:
                digest = hashlib.blake2b(gram.encode("utf-8"), digest_size=8).digest()
                index = int.from_bytes(digest[:4], "little") % dim
                row[index] += 1.0 if digest[4] & 1 else -1.0
            norm = np.linalg.norm(row)
            if norm > 0:
                row /= norm
        return rows

    return embed


def _embed_long(embed: Embedder, text: str, chunk_chars: int) -> np.ndarray:
    """Embed a long text as the mean of the normalized embeddings of its chunks."""
    chunks = [text[i : i + chunk_chars] for i in range(0, len(text), chunk_chars)] or [""]
    rows = np.asarray(embed(chunks), dtype=float)
    norms = np.linalg.norm(rows, axis=1, keepdims=True)
    result: np.ndarray = (rows / np.where(norms > 0, norms, 1.0)).mean(axis=0)
    return result


def _hop_embedding(embed: Embedder, workflow: Workflow, anchors: int) -> np.ndarray:
    """Embed the hop sequence: the hop embeddings, resampled at ``anchors`` phases.

    Each hop is the role and the ID of the subagent that the orchestrator
    calls. The sequence of hop embeddings is interpolated at evenly spaced
    positions from the first hop to the last hop. The result keeps the order
    of the calls.
    """
    roles = {agent.agent_id: agent.role for agent in workflow.agents}
    texts = [f"{hop}: {roles.get(hop, '')}" for hop in workflow.hops] or [""]
    rows = np.asarray(embed(texts), dtype=float)
    positions = np.linspace(0, len(rows) - 1, anchors)
    lower = np.floor(positions).astype(int)
    upper = np.minimum(lower + 1, len(rows) - 1)
    weight = (positions - lower)[:, None]
    result: np.ndarray = ((1 - weight) * rows[lower] + weight * rows[upper]).reshape(-1)
    return result


@dataclass
class ComponentEmbeddings:
    """The embeddings of all subagents of a set of workflows.

    Attributes:
        components: One matrix for each component, with one row for each
            subagent.
        task: The embedding of the task description of each subagent.
        task_ids: The task of each subagent.
    """

    components: dict[str, np.ndarray]
    task: np.ndarray
    task_ids: list[str]

    @property
    def agents(self) -> int:
        """The number of subagents."""
        return len(self.task_ids)


def embed_workflows(
    workflows: Mapping[str, Workflow],
    task_prompts: Mapping[str, str],
    embed: Embedder,
    *,
    chunk_chars: int = 2000,
    hop_anchors: int = 8,
) -> ComponentEmbeddings:
    """Embed the components of each subagent of each workflow.

    The subagents of one workflow have the same hop embedding and the same
    task embedding. A workflow without hops or without output contracts, such
    as the initial workflow, is not in the result.

    Args:
        workflows: The workflow of each task, by task ID.
        task_prompts: The prompt of each task, by task ID.
        embed: The embedding function.
        chunk_chars: The length of the chunks of a long text.
        hop_anchors: The number of positions of the hop embedding.
    """
    rows: dict[str, list[np.ndarray]] = {name: [] for name in COMPONENTS}
    task_rows: list[np.ndarray] = []
    task_ids: list[str] = []
    for task_id, workflow in sorted(workflows.items()):
        if not workflow.has_structure:
            continue
        task_row = _embed_long(embed, task_prompts[task_id], chunk_chars)
        hop_row = _hop_embedding(embed, workflow, hop_anchors)
        for agent in workflow.agents:
            rows["role"].append(_embed_long(embed, agent.role, chunk_chars))
            rows["instruction"].append(_embed_long(embed, agent.instruction, chunk_chars))
            rows["contract"].append(_embed_long(embed, agent.output_contract, chunk_chars))
            rows["hop"].append(hop_row)
            task_rows.append(task_row)
            task_ids.append(task_id)
    components = {name: np.asarray(values) for name, values in rows.items()}
    return ComponentEmbeddings(components, np.asarray(task_rows), task_ids)


def whiten(matrix: np.ndarray, dim: int = 10) -> np.ndarray:
    """Reduce a matrix to ``dim`` whitened principal components.

    The result has a mean of 0. Its columns are not correlated and have a
    variance of 1. If the data has fewer directions with variance than
    ``dim``, the result has fewer columns.
    """
    centered = matrix - matrix.mean(axis=0, keepdims=True)
    left, singular, _ = np.linalg.svd(centered, full_matrices=False)
    floor = 1e-10 * max(float(singular.max(initial=0.0)), 1e-300)
    keep = min(dim, int(np.count_nonzero(singular > floor)))
    if keep == 0:
        return np.zeros((matrix.shape[0], 0))
    result: np.ndarray = left[:, :keep] * np.sqrt(max(matrix.shape[0] - 1, 1))
    return result


def _covariance(matrix: np.ndarray, shrinkage: float) -> np.ndarray:
    """The covariance, moved toward a multiple of the identity by ``shrinkage``."""
    centered = matrix - matrix.mean(axis=0, keepdims=True)
    covariance = centered.T @ centered / max(matrix.shape[0] - 1, 1)
    scale = float(np.trace(covariance)) / max(covariance.shape[0], 1)
    result: np.ndarray = (1 - shrinkage) * covariance + shrinkage * scale * np.eye(
        covariance.shape[0]
    )
    return result


def _logdet(matrix: np.ndarray) -> float:
    if matrix.shape[0] == 0:
        return 0.0
    sign, value = np.linalg.slogdet(matrix)
    return float(value) if sign > 0 else float("-inf")


def task_information(component: np.ndarray, task: np.ndarray, shrinkage: float = 0.1) -> float:
    """Return the task-information proxy ``I(Z_c; T)`` in nats.

    The value is ``-1/2 * sum(log(1 - k_j^2))`` for the canonical correlations
    ``k_j``. It is equal to ``1/2 * (logdet S_zz + logdet S_tt - logdet S)``
    for the joint covariance ``S``.

    Args:
        component: The embeddings of one component, one row for each subagent.
        task: The embeddings of the task descriptions, in the same rows.
        shrinkage: The shrinkage of the covariance.
    """
    if component.shape[1] == 0 or task.shape[1] == 0:
        return 0.0
    joint = _covariance(np.hstack([component, task]), shrinkage)
    size = component.shape[1]
    return 0.5 * (_logdet(joint[:size, :size]) + _logdet(joint[size:, size:]) - _logdet(joint))


def total_correlation(blocks: Sequence[np.ndarray], shrinkage: float = 0.1) -> float:
    """Return the total correlation ``TC(Z)`` of the component blocks in nats.

    Args:
        blocks: The embeddings of each component, with the same rows.
        shrinkage: The shrinkage of the covariance.
    """
    blocks = [block for block in blocks if block.shape[1] > 0]
    if len(blocks) < 2:
        return 0.0
    joint = _covariance(np.hstack(blocks), shrinkage)
    total, start = 0.0, 0
    for block in blocks:
        stop = start + block.shape[1]
        total += _logdet(joint[start:stop, start:stop])
        start = stop
    return 0.5 * (total - _logdet(joint))


def _center_by_task(matrix: np.ndarray, task_ids: Sequence[str]) -> np.ndarray:
    result = matrix.astype(float).copy()
    labels = np.asarray(task_ids)
    for task_id in set(task_ids):
        rows = labels == task_id
        result[rows] -= result[rows].mean(axis=0, keepdims=True)
    return result


def permutation_adjusted(
    estimate: Callable[[np.random.Generator, np.ndarray, bool], float],
    agents: int,
    *,
    sample_size: int,
    repetitions: int = 400,
    seed: int = 0,
) -> float:
    """Return the mean of an estimate minus the same estimate on shuffled data.

    Each repetition selects ``sample_size`` subagents without replacement. It
    calculates the estimate one time on the data and one time on shuffled
    data, and it keeps the difference.

    Args:
        estimate: ``estimate(rng, rows, shuffled)`` gives the estimate for the
            selected rows. With ``shuffled``, it shuffles the data first.
        agents: The number of subagents.
        sample_size: The number of subagents in each repetition.
        repetitions: The number of repetitions. The paper uses 400.
        seed: The seed of the selections and of the shuffles.
    """
    rng = np.random.default_rng(seed)
    size = min(sample_size, agents)
    differences = []
    for _ in range(repetitions):
        rows = rng.choice(agents, size=size, replace=False)
        differences.append(estimate(rng, rows, False) - estimate(rng, rows, True))
    return float(np.mean(differences))


def information_report(
    embeddings: ComponentEmbeddings,
    *,
    dim: int = 10,
    shrinkage: float = 0.1,
    sample_size: int | None = None,
    repetitions: int = 400,
    seed: int = 0,
) -> dict[str, dict[str, float]]:
    """Calculate the task information and the redundancy of a set of workflows.

    The function whitens each component to ``dim`` dimensions one time, over
    all subagents. Then it calculates each estimate without adjustment and
    with the permutation adjustment.

    Args:
        embeddings: The output of :func:`embed_workflows`.
        dim: The number of whitened principal components.
        shrinkage: The shrinkage of the covariances.
        sample_size: The number of subagents in each repetition of the
            adjustment. The default is 85% of the subagents.
        repetitions: The number of repetitions of the adjustment.
        seed: The seed of the adjustment.

    Returns:
        ``{"unadjusted": {...}, "adjusted": {...}}``. Each part has the task
        information of the four components (``role``, ``instruction``,
        ``contract``, ``hop``), the total correlation ``tc``, and the
        task-centered total correlation ``tc_centered``.
    """
    count = embeddings.agents
    if count < 4:
        raise ValueError("the analysis needs 4 subagents or more")
    blocks = {name: whiten(embeddings.components[name], dim) for name in COMPONENTS}
    task = whiten(embeddings.task, dim)
    labels = list(embeddings.task_ids)
    size = sample_size or max(4, int(0.85 * count))

    def centered(rows: np.ndarray) -> list[np.ndarray]:
        chosen = [labels[i] for i in rows]
        return [_center_by_task(blocks[name][rows], chosen) for name in COMPONENTS]

    def shuffle_blocks(rng: np.random.Generator, parts: list[np.ndarray]) -> list[np.ndarray]:
        return [part[rng.permutation(part.shape[0])] for part in parts]

    everyone = np.arange(count)
    unadjusted = {name: task_information(blocks[name], task, shrinkage) for name in COMPONENTS}
    unadjusted["tc"] = total_correlation([blocks[name] for name in COMPONENTS], shrinkage)
    unadjusted["tc_centered"] = total_correlation(centered(everyone), shrinkage)

    def information(name: str) -> Callable[[np.random.Generator, np.ndarray, bool], float]:
        def estimate(rng: np.random.Generator, rows: np.ndarray, shuffled: bool) -> float:
            task_rows = task[rows]
            if shuffled:
                task_rows = task_rows[rng.permutation(len(rows))]
            return task_information(blocks[name][rows], task_rows, shrinkage)

        return estimate

    def redundancy(rng: np.random.Generator, rows: np.ndarray, shuffled: bool) -> float:
        parts = [blocks[name][rows] for name in COMPONENTS]
        return total_correlation(shuffle_blocks(rng, parts) if shuffled else parts, shrinkage)

    def centered_redundancy(rng: np.random.Generator, rows: np.ndarray, shuffled: bool) -> float:
        parts = centered(rows)
        return total_correlation(shuffle_blocks(rng, parts) if shuffled else parts, shrinkage)

    options = {"sample_size": size, "repetitions": repetitions, "seed": seed}
    adjusted = {
        name: permutation_adjusted(information(name), count, **options) for name in COMPONENTS
    }
    adjusted["tc"] = permutation_adjusted(redundancy, count, **options)
    adjusted["tc_centered"] = permutation_adjusted(centered_redundancy, count, **options)
    return {"unadjusted": unadjusted, "adjusted": adjusted}
