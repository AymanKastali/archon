import math

from archon.entrypoints.evaluation.retrieval_metrics import (
    bootstrap_interval,
    hit_rate_at_k,
    ndcg_at_k,
    reciprocal_rank,
)


def test_hit_rate() -> None:
    assert hit_rate_at_k([False, False, True], k=3) == 1.0
    assert hit_rate_at_k([False, False, True], k=2) == 0.0


def test_reciprocal_rank_second_position_is_half() -> None:
    assert reciprocal_rank([False, True, True]) == 0.5


def test_reciprocal_rank_no_hit_is_zero() -> None:
    assert reciprocal_rank([False, False]) == 0.0


def test_ndcg_perfect_ranking_is_one() -> None:
    assert ndcg_at_k([True, True, False], k=3, relevant_count=2) == 1.0


def test_ndcg_known_value() -> None:
    expected = (1 / math.log2(3) + 1 / math.log2(4)) / (1 + 1 / math.log2(3))

    assert ndcg_at_k([False, True, True], k=3, relevant_count=2) == expected


def test_ndcg_no_relevant_is_zero() -> None:
    assert ndcg_at_k([False, False, False], k=3, relevant_count=0) == 0.0


def test_bootstrap_interval_brackets_mean_and_is_seeded() -> None:
    values = [0.0, 1.0, 1.0, 1.0]

    interval = bootstrap_interval(values)

    assert interval == bootstrap_interval(values)
    assert interval.mean == 0.75
    assert interval.low <= interval.mean <= interval.high


def test_bootstrap_interval_of_equal_values_has_no_spread() -> None:
    assert bootstrap_interval([0.5]) == (0.5, 0.5, 0.5)
    assert bootstrap_interval([1.0, 1.0, 1.0]) == (1.0, 1.0, 1.0)
