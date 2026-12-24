"""Pairwise tournaments and Bradley-Terry scores for the selection of teachers."""

from __future__ import annotations

import random
from collections.abc import Sequence

import numpy as np

__all__ = ["bradley_terry", "ranking", "round_robin", "sparse_design"]


def round_robin(n: int) -> list[tuple[int, int]]:
    """Return each pair ``(i, j)`` with ``i < j``: ``n * (n - 1) / 2`` pairs."""
    return [(i, j) for i in range(n) for j in range(i + 1, n)]


def sparse_design(n: int, degree: int, seed: int = 0) -> list[tuple[int, int]]:
    """Return a connected set of pairs in which each item has ``degree`` opponents or more.

    A full round robin of ``n`` items needs ``n * (n - 1) / 2`` comparisons. This
    design needs approximately ``n * degree / 2``. It contains a random cycle
    through all items, so that the Bradley-Terry scores of all items are on one
    scale. Then it adds random pairs to the items that have the fewest
    opponents.

    Args:
        n: The number of items.
        degree: The smallest number of opponents of each item.
        seed: The seed of the random selection.
    """
    if n < 2:
        return []
    if degree >= n - 1:
        return round_robin(n)
    rng = random.Random(seed)
    order = list(range(n))
    rng.shuffle(order)
    pairs: set[tuple[int, int]] = set()
    counts = [0] * n

    def add(a: int, b: int) -> None:
        pair = (min(a, b), max(a, b))
        if a != b and pair not in pairs:
            pairs.add(pair)
            counts[a] += 1
            counts[b] += 1

    for index, item in enumerate(order):
        if n > 2 or index == 0:
            add(item, order[(index + 1) % n])
    while min(counts) < degree:
        low = min(range(n), key=lambda i: (counts[i], rng.random()))
        partners = [j for j in range(n) if j != low and (min(low, j), max(low, j)) not in pairs]
        add(low, min(partners, key=lambda j: (counts[j], rng.random())))
    return sorted(pairs)


def bradley_terry(
    n: int,
    outcomes: Sequence[tuple[int, int, float, float]],
    *,
    prior: float = 0.1,
    max_iterations: int = 10_000,
    tolerance: float = 1e-10,
) -> np.ndarray:
    """Fit a Bradley-Terry model and return one score for each item.

    The model gives each item a strength ``p_i``. Item ``i`` wins against item
    ``j`` with probability ``p_i / (p_i + p_j)``. The function finds the
    strengths with the minorization-maximization iteration of Hunter (2004).

    Args:
        n: The number of items.
        outcomes: ``(i, j, wins_i, wins_j)`` for each pair that was compared.
            Count a tie as one half win for each item.
        prior: The weight of a virtual comparison of each item with a reference
            of strength 1: ``prior`` wins and ``prior`` losses. It keeps the
            scores finite for an item that won or lost each comparison, and it
            puts items that were not compared with one another on one scale.
        max_iterations: The largest number of iterations.
        tolerance: The iteration stops when no log strength changes by more
            than this value.

    Returns:
        The log strengths, moved so that their mean is 0. A larger score is a
        better item.
    """
    if n <= 0:
        return np.zeros(0)
    if prior <= 0:
        raise ValueError("prior must be positive")
    wins = np.zeros((n, n))
    for i, j, wins_i, wins_j in outcomes:
        if i == j or not (0 <= i < n and 0 <= j < n):
            raise ValueError(f"invalid pair ({i}, {j}) for {n} items")
        wins[i, j] += wins_i
        wins[j, i] += wins_j
    games = wins + wins.T
    total_wins = wins.sum(axis=1) + prior
    strength = np.ones(n)
    for _ in range(max_iterations):
        pair_sums = strength[:, None] + strength[None, :]
        denominator = (games / pair_sums).sum(axis=1) + 2 * prior / (strength + 1.0)
        updated = total_wins / denominator
        change = np.max(np.abs(np.log(updated) - np.log(strength)))
        strength = updated
        if change < tolerance:
            break
    scores = np.log(strength)
    return np.asarray(scores - scores.mean())


def ranking(scores: Sequence[float] | np.ndarray) -> list[int]:
    """Return the item indices from the best score to the worst score.

    Items with equal scores keep the sequence of their indices.
    """
    return sorted(range(len(scores)), key=lambda i: (-float(scores[i]), i))
