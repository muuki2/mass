import itertools
import random

import numpy as np
import pytest

from mass.tournament import bradley_terry, ranking, round_robin, sparse_design


def test_round_robin_has_each_pair_one_time() -> None:
    assert round_robin(4) == [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)]
    assert round_robin(1) == []


def _connected(n: int, pairs: list[tuple[int, int]]) -> bool:
    seen, frontier = {0}, [0]
    while frontier:
        node = frontier.pop()
        for a, b in pairs:
            other = b if a == node else a if b == node else None
            if other is not None and other not in seen:
                seen.add(other)
                frontier.append(other)
    return len(seen) == n


@pytest.mark.parametrize(("n", "degree"), [(2, 1), (5, 2), (18, 6), (18, 4), (9, 3)])
def test_the_sparse_design_is_connected_and_gives_each_item_enough_opponents(n, degree) -> None:
    pairs = sparse_design(n, degree, seed=1)
    assert len(set(pairs)) == len(pairs)
    assert all(a < b for a, b in pairs)
    counts = [sum(1 for pair in pairs if i in pair) for i in range(n)]
    assert min(counts) >= min(degree, n - 1)
    assert _connected(n, pairs)
    assert len(pairs) <= len(round_robin(n))
    assert sparse_design(n, degree, seed=1) == pairs


def test_the_sparse_design_is_smaller_than_the_round_robin() -> None:
    assert len(sparse_design(18, 6)) < 0.5 * len(round_robin(18))
    assert sparse_design(5, 10) == round_robin(5)


def test_bradley_terry_finds_the_order_of_clear_results() -> None:
    # Item 0 wins each comparison, item 3 loses each comparison.
    outcomes = [(i, j, 2.0, 0.0) for i, j in round_robin(4)]
    scores = bradley_terry(4, outcomes)
    assert ranking(scores) == [0, 1, 2, 3]
    assert np.isfinite(scores).all()
    assert abs(scores.mean()) < 1e-9


def test_bradley_terry_recovers_the_strengths_of_many_noisy_comparisons() -> None:
    rng = random.Random(0)
    strengths = [4.0, 2.0, 1.0, 0.5, 0.25]
    outcomes = []
    for i, j in round_robin(5):
        wins_i = sum(
            rng.random() < strengths[i] / (strengths[i] + strengths[j]) for _ in range(400)
        )
        outcomes.append((i, j, float(wins_i), float(400 - wins_i)))
    scores = bradley_terry(5, outcomes, prior=1e-3)
    assert ranking(scores) == [0, 1, 2, 3, 4]
    expected = np.log(strengths) - np.mean(np.log(strengths))
    assert np.max(np.abs(scores - expected)) < 0.2


def test_ties_count_as_half_wins_and_equal_items_get_equal_scores() -> None:
    scores = bradley_terry(3, [(0, 1, 1.0, 1.0), (1, 2, 0.5, 0.5), (0, 2, 3.0, 3.0)])
    assert np.allclose(scores, 0.0, atol=1e-6)
    assert ranking(scores) == [0, 1, 2]


def test_bradley_terry_works_on_a_sparse_design() -> None:
    quality = list(range(12))
    outcomes = [
        (a, b, 2.0, 0.0) if quality[a] > quality[b] else (a, b, 0.0, 2.0)
        for a, b in sparse_design(12, 3, seed=5)
    ]
    order = ranking(bradley_terry(12, outcomes))
    # The best and the worst item are at the ends. Near items can change places.
    assert order[0] in (11, 10) and order[-1] in (0, 1)
    top = set(order[:6])
    assert len(top & {6, 7, 8, 9, 10, 11}) >= 5


def test_items_without_comparisons_get_the_middle_score() -> None:
    scores = bradley_terry(3, [(0, 1, 2.0, 0.0)])
    assert scores[0] > scores[2] > scores[1]


def test_bradley_terry_refuses_invalid_input() -> None:
    with pytest.raises(ValueError):
        bradley_terry(2, [(0, 0, 1.0, 0.0)])
    with pytest.raises(ValueError):
        bradley_terry(2, [(0, 5, 1.0, 0.0)])
    with pytest.raises(ValueError):
        bradley_terry(2, [], prior=0)
    assert bradley_terry(0, []).size == 0


def test_ranking_keeps_the_index_order_for_equal_scores() -> None:
    assert ranking([0.5, 1.0, 0.5, 1.0]) == [1, 3, 0, 2]
    assert list(itertools.islice(ranking(np.array([3.0, 1.0, 2.0])), 3)) == [0, 2, 1]
