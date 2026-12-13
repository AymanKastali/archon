"""Retrieval metrics scored without a judge model, from which ranked sources are relevant."""

import math
import random
import statistics
from collections.abc import Sequence
from typing import NamedTuple

type Relevance = Sequence[bool]  # one flag per ranked source, best first

CONFIDENCE_PERCENT = 95
LOWER_PERCENTILE = (100 - CONFIDENCE_PERCENT) / 2
UPPER_PERCENTILE = 100 - LOWER_PERCENTILE


class Interval(NamedTuple):
    mean: float
    low: float
    high: float


def hit_rate_at_k(relevance: Relevance, k: int) -> float:
    """1.0 when any of the first `k` sources is relevant, else 0.0."""
    return 1.0 if any(relevance[:k]) else 0.0


def reciprocal_rank(relevance: Relevance) -> float:
    """1 / the rank of the first relevant source; 0.0 when none is relevant."""
    for rank, is_relevant in enumerate(relevance, start=1):
        if is_relevant:
            return 1 / rank
    return 0.0


def ndcg_at_k(relevance: Relevance, k: int, relevant_count: int) -> float:
    """Normalized discounted cumulative gain over the first `k` sources, with binary relevance.

    `relevant_count` is how many relevant sources exist; the ideal ranking holds at most `k`.
    """
    ideal_relevant_count = min(relevant_count, k)
    if ideal_relevant_count == 0:
        return 0.0
    gain = _discounted_gain(relevance[:k])
    ideal_gain = _discounted_gain([True] * ideal_relevant_count)
    return gain / ideal_gain


def bootstrap_interval(values: Sequence[float], resamples: int = 1000, seed: int = 0) -> Interval:
    """The mean of `values` with a 95% percentile interval from resampling them with replacement."""
    # A reproducible resample, not security.
    generator = random.Random(seed)  # noqa: S311  # nosec B311
    resampled_means = sorted(
        statistics.fmean(generator.choices(values, k=len(values))) for _ in range(resamples)
    )
    return Interval(
        mean=statistics.fmean(values),
        low=_percentile(resampled_means, LOWER_PERCENTILE),
        high=_percentile(resampled_means, UPPER_PERCENTILE),
    )


def _discounted_gain(relevance: Relevance) -> float:
    return sum(
        1 / math.log2(rank + 1)
        for rank, is_relevant in enumerate(relevance, start=1)
        if is_relevant
    )


def _percentile(sorted_values: Sequence[float], percent: float) -> float:
    last_index = len(sorted_values) - 1
    return sorted_values[round(last_index * percent / 100)]
