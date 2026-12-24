"""The pairwise evaluator L_eval: which of two workspaces is the better deliverable.

One :class:`PairwiseEvaluator` serves the two uses of the paper:

* The self-evaluator in the loop. The judge is the current model. Its
  rationale is the feedback d that the optimizer gets.
* The external panel for reporting. The judges are strong models that are not
  in the loop, each with more than one seed.

A comparison is one or more judgments. Each judgment is one model call. With
``swap_positions``, each judge and each seed gives two judgments: one with the
first workspace as "A" and one with the first workspace as "B". A judge that
prefers a position then gives one vote to each workspace, and the comparison
is a tie.
"""

from __future__ import annotations

import json
import logging
import re
import threading
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .files import read_jsonl
from .models import BackendFactory, SamplingBudgetExceeded, complete
from .prompts import EVALUATOR_SYSTEM, evaluation_prompt
from .tasks import Task
from .workspace import workspace_digest, workspace_fingerprint

__all__ = ["Comparison", "Judgment", "PairwiseEvaluator", "agreement", "win_share"]

logger = logging.getLogger(__name__)

# The verdict is the last thing on its line: "Verdict: a tie between ..." is not a verdict.
_VERDICT = re.compile(
    r"VERDICT\s*[:=]\s*[*_`]*\s*(A|B|TIE)\s*[*_`.]*\s*$", re.IGNORECASE | re.MULTILINE
)


@dataclass(frozen=True)
class Judgment:
    """One model call that compares two workspaces.

    Attributes:
        winner: ``"first"``, ``"second"`` or ``"tie"``, in the order of the
            comparison and not in the order of the prompt.
        rationale: The text before the verdict line.
        judge: The name of the judge model.
        seed: The sampling seed of the call.
        swapped: ``True`` if the prompt showed the first workspace as "B".
        valid: ``False`` if the response had no verdict line. The judgment then
            counts as a tie.
    """

    winner: str
    rationale: str
    judge: str
    seed: int | None = None
    swapped: bool = False
    valid: bool = True

    def to_dict(self) -> dict[str, Any]:
        """Return a dict that you can write as JSON."""
        return dict(self.__dict__)


@dataclass(frozen=True)
class Comparison:
    """All judgments for one pair of workspaces.

    Attributes:
        judgments: The judgments.
    """

    judgments: tuple[Judgment, ...]

    @property
    def wins(self) -> int:
        """The number of judgments that prefer the first workspace (W)."""
        return sum(1 for j in self.judgments if j.winner == "first")

    @property
    def losses(self) -> int:
        """The number of judgments that prefer the second workspace (L)."""
        return sum(1 for j in self.judgments if j.winner == "second")

    @property
    def ties(self) -> int:
        """The number of judgments without a preference."""
        return len(self.judgments) - self.wins - self.losses

    @property
    def preferred(self) -> str:
        """``"first"``, ``"second"`` or ``"tie"``: the workspace with more judgments."""
        if self.wins > self.losses:
            return "first"
        if self.losses > self.wins:
            return "second"
        return "tie"

    @property
    def unanimous(self) -> bool:
        """``True`` if each judgment prefers the first workspace."""
        return bool(self.judgments) and self.wins == len(self.judgments)

    def feedback(self, first: str = "the new workspace", second: str = "the best workspace") -> str:
        """Return the rationales as one text, with the names of the two workspaces."""
        parts = []
        for judgment in self.judgments:
            shown_a, shown_b = (second, first) if judgment.swapped else (first, second)
            verdict = {"first": first, "second": second, "tie": "neither workspace"}
            parts.append(
                f"[Workspace A = {shown_a}; Workspace B = {shown_b}; "
                f"preferred: {verdict[judgment.winner]}]\n{judgment.rationale.strip()}"
            )
        return "\n\n".join(parts)

    def to_dict(self) -> dict[str, Any]:
        """Return a dict that you can write as JSON."""
        return {"judgments": [j.to_dict() for j in self.judgments]}

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Comparison:
        """Make a comparison from the output of :meth:`to_dict`."""
        return cls(tuple(Judgment(**j) for j in data["judgments"]))


def parse_verdict(text: str) -> tuple[str | None, str]:
    """Return the letter of the last verdict line and the text before it."""
    matches = list(_VERDICT.finditer(text))
    if not matches:
        return None, text
    last = matches[-1]
    return last.group(1).upper(), text[: last.start()]


class PairwiseEvaluator:
    """Compare two workspaces of the same task with one or more judges.

    Args:
        judges: The judge models. The self-evaluator has one judge: the current
            model.
        seeds: The sampling seeds. Each judge makes one comparison for each
            seed.
        swap_positions: Also judge each pair with the two workspaces in the
            other order.
        digest_chars: The largest length of the text view of one workspace.
        retries: The number of new calls for a response without a verdict line.
        cache: A JSONL file for the judgments. A comparison that is in the file
            is not made again. Thus a run that stopped can continue without a
            second payment.
    """

    def __init__(
        self,
        judges: Sequence[BackendFactory],
        *,
        seeds: Sequence[int | None] = (None,),
        swap_positions: bool = True,
        digest_chars: int = 24_000,
        retries: int = 2,
        cache: str | Path | None = None,
    ) -> None:
        if not judges:
            raise ValueError("give one judge or more")
        if not seeds:
            raise ValueError("give one seed or more")
        self.judges = list(judges)
        self.seeds = list(seeds)
        self.swap_positions = swap_positions
        self.digest_chars = digest_chars
        self.retries = retries
        self._cache_path = Path(cache) if cache is not None else None
        self._cache: dict[str, dict[str, Any]] = {}
        self._lock = threading.Lock()
        if self._cache_path is not None:
            for row in read_jsonl(self._cache_path):
                if "key" in row and "comparison" in row:
                    self._cache[row["key"]] = row["comparison"]

    @property
    def judgments_per_pair(self) -> int:
        """The number of judgments in one comparison."""
        return len(self.judges) * len(self.seeds) * (2 if self.swap_positions else 1)

    def _key(self, task: Task, first: Path, second: Path) -> str:
        return "|".join(
            [
                task.task_id,
                workspace_fingerprint(first),
                workspace_fingerprint(second),
                ",".join(judge.name for judge in self.judges),
                ",".join(str(seed) for seed in self.seeds),
                str(self.swap_positions),
                str(self.digest_chars),
            ]
        )

    def _judge(
        self,
        judge: BackendFactory,
        seed: int | None,
        prompt: str,
        swapped: bool,
    ) -> Judgment:
        mapping = {"A": "second", "B": "first"} if swapped else {"A": "first", "B": "second"}
        text = ""
        responses = 0
        failure: Exception | None = None
        for attempt in range(self.retries + 1):
            # A new seed for a new attempt: the same seed would give the same response.
            attempt_seed = None if seed is None else seed + 1000 * attempt
            try:
                text = complete(
                    judge.backend(agent_id="evaluator", seed=attempt_seed), EVALUATOR_SYSTEM, prompt
                )
            except SamplingBudgetExceeded:
                raise
            except Exception as exc:
                logger.warning("judge %s failed (attempt %d): %s", judge.name, attempt + 1, exc)
                failure = exc
                continue
            responses += 1
            letter, rationale = parse_verdict(text)
            if letter is not None:
                winner = "tie" if letter == "TIE" else mapping[letter]
                return Judgment(winner, rationale.strip(), judge.name, seed, swapped)
        if responses == 0 and failure is not None:
            # A judge that cannot be reached gives no judgment. A tie would be a wrong result.
            raise failure
        logger.warning("judge %s gave no verdict; the judgment counts as a tie", judge.name)
        return Judgment("tie", text.strip(), judge.name, seed, swapped, valid=False)

    def compare(self, task: Task, first: str | Path, second: str | Path) -> Comparison:
        """Compare two workspaces. ``wins`` counts the judgments for ``first``.

        Args:
            task: The task of the two workspaces.
            first: The folder of the first workspace.
            second: The folder of the second workspace.

        Returns:
            The judgments. If the cache has this comparison, the function makes
            no model call.

        Raises:
            Exception: If each call of a judge fails, the function raises the
                last error and keeps no result.
        """
        first, second = Path(first), Path(second)
        key = self._key(task, first, second)
        with self._lock:
            cached = self._cache.get(key)
        if cached is not None:
            return Comparison.from_dict(cached)

        digest_first = workspace_digest(first, max_chars=self.digest_chars)
        digest_second = workspace_digest(second, max_chars=self.digest_chars)
        prompts = {
            False: evaluation_prompt(task.prompt, digest_first, digest_second),
            True: evaluation_prompt(task.prompt, digest_second, digest_first),
        }
        orders = (False, True) if self.swap_positions else (False,)
        judgments = [
            self._judge(judge, seed, prompts[swapped], swapped)
            for judge in self.judges
            for seed in self.seeds
            for swapped in orders
        ]
        comparison = Comparison(tuple(judgments))
        with self._lock:
            self._cache[key] = comparison.to_dict()
            if self._cache_path is not None:
                self._cache_path.parent.mkdir(parents=True, exist_ok=True)
                with self._cache_path.open("a", encoding="utf-8") as handle:
                    row = {"key": key, "comparison": comparison.to_dict()}
                    handle.write(json.dumps(row, ensure_ascii=False) + "\n")
        return comparison


def win_share(comparisons: Iterable[Comparison]) -> tuple[int, int, int, float]:
    """Return ``(W, L, T, share)`` over all judgments, with ``share = W / (W + L)``.

    Ties are not in the share. If there is no win and no loss, the share is
    ``nan``.
    """
    wins = losses = ties = 0
    for comparison in comparisons:
        wins += comparison.wins
        losses += comparison.losses
        ties += comparison.ties
    share = wins / (wins + losses) if wins + losses else float("nan")
    return wins, losses, ties, share


def agreement(own: Sequence[Comparison], reference: Sequence[Comparison]) -> float:
    """Return the fraction of pairs for which two evaluators prefer the same workspace.

    This is the evaluator accuracy of the paper: the agreement of the
    self-evaluator with the external judges. A pair for which the reference has
    no preference is not counted.

    Args:
        own: The comparisons of the self-evaluator.
        reference: The comparisons of the external judges, for the same pairs
            in the same sequence.
    """
    if len(own) != len(reference):
        raise ValueError("the two sequences must have the same pairs")
    decided = [(a, b) for a, b in zip(own, reference, strict=True) if b.preferred != "tie"]
    if not decided:
        return float("nan")
    return sum(1 for a, b in decided if a.preferred == b.preferred) / len(decided)
