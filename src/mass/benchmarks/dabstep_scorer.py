"""The scoring function of the DABstep benchmark.

This module is a port of ``dabstep_benchmark/evaluation/scorer.py`` of the
DABstep leaderboard (https://huggingface.co/spaces/adyen/DABstep, revision
``d4431c2``). The original is "DABstep: Data Agent Benchmark for Multi-step
Reasoning" (c) 2025 by Alexander David Egg, Martin Iglesias Goyanes, Andreu
Mora, Friso H. Kingma, Thomas Wolf and Leandro Von Werra, licensed under
Creative Commons Attribution 4.0 International
(https://creativecommons.org/licenses/by/4.0/). This file keeps that license.

Changes from the original: type hints, docstrings and names of local
variables. The results are the results of the original: ``tests/test_dabstep.py``
has the test cases of the original, and the two functions gave the same result
for each pair of a comparison with 200,000 pairs.

The leaderboard calls ``question_scorer(agent_answer, correct_answer)``.
"""

from __future__ import annotations

import math
import re
from difflib import SequenceMatcher

__all__ = ["question_scorer"]

_NUMERIC_WITH_COMMAS = re.compile(
    r"""
      ^\$?                                  # optional dollar sign
      (?:                                   # two alternate groups:
         \d{1,3}(?:,\d{3})+(?:\.\d+)?       # 1) at least one comma group + optional .decimal
       | \d+[.,]\d+                         # 2) or plain decimal with . or ,
      )
      $                                     # end of string
    """,
    re.VERBOSE,
)


def _is_numeric_with_commas(value: str) -> bool:
    """Return ``True`` for ``"1,000"``, ``"12,345.67"``, ``"0.99"`` and ``"0,99"``.

    A plain integer without a comma, for example ``"64"``, gives ``False``.
    """
    return bool(_NUMERIC_WITH_COMMAS.match(value.strip()))


def question_scorer(agent_answer: str, correct_answer: str) -> bool:
    """Return ``True`` if the answer of an agent agrees with the correct answer.

    The comparison ignores case and the white space at the two ends. It then
    selects one of three comparisons: numbers, lists (with ``,`` or ``;``), or
    strings.
    """
    first = agent_answer.strip().lower()
    second = correct_answer.strip().lower()

    if _is_numeric_with_commas(first) or _is_numeric_with_commas(second):
        number1, number2 = _extract_numeric(first), _extract_numeric(second)
        if number1 is None or number2 is None:
            return False
        return _compare_numeric(number1, number2)

    if ";" in first or ";" in second or "," in first or "," in second:
        return _compare_lists(first, second)

    number1, number2 = _extract_numeric(first), _extract_numeric(second)
    if number1 is not None and number2 is not None:
        return _compare_numeric(number1, number2)

    return _compare_strings(first, second)


def _extract_numeric(value: str) -> float | None:
    """Return the first number in ``value``. Commas and dollar signs are removed first."""
    value = value.replace(",", "").replace("$", "")
    match = re.search(r"(\d*\.\d+|\d+\.?\d*)%?", value)
    if match is None:
        return None
    try:
        return float(match.group(1))
    except ValueError:
        return None


def _compare_numeric(number1: float, number2: float) -> bool:
    if number1 == number2:
        return True
    # Percentages and small numbers have a comparison with a tolerance.
    if number1 < 1 and number2 < 1:
        return math.isclose(number1, number2, rel_tol=1e-4, abs_tol=1e-4)
    # Larger numbers are equal if they are equal at the precision of the less precise one.
    places1 = len(str(number1).split(".")[-1]) if "." in str(number1) else 0
    places2 = len(str(number2).split(".")[-1]) if "." in str(number2) else 0
    places = min(places1, places2)
    if round(number1, places) == round(number2, places):
        return True
    return math.isclose(number1, number2, rel_tol=1e-4, abs_tol=1e-4)


def _compare_strings(first: str, second: str) -> bool:
    if re.sub(r"[^\w]", "", first) == re.sub(r"[^\w]", "", second):
        return True
    words1 = re.findall(r"\b\w+\b", first.lower())
    words2 = re.findall(r"\b\w+\b", second.lower())
    # One word agrees with a text that contains it.
    if (len(words1) == 1 or len(words2) == 1) and words1 and words2:
        return set(words1).issubset(set(words2)) or set(words2).issubset(set(words1))
    return SequenceMatcher(None, first, second).ratio() > 0.95


def _compare_lists(first: str, second: str) -> bool:
    first = re.sub(r"^\[|\]$", "", first.strip())
    second = re.sub(r"^\[|\]$", "", second.strip())
    items1 = sorted(item.strip() for item in re.split(r"[,;]", first) if item.strip())
    items2 = sorted(item.strip() for item in re.split(r"[,;]", second) if item.strip())
    if items1 == items2:
        return True
    if len(items1) != len(items2):
        return False
    return all(question_scorer(item1, item2) for item1, item2 in zip(items1, items2, strict=True))
