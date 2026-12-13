"""Scores that need no judge model: retrieval quality, latency, abstention and citation checks."""

import statistics
import time
from collections import Counter
from dataclasses import dataclass
from typing import TYPE_CHECKING, NamedTuple

from archon.answering.answer import Coverage
from archon.answering.retrieval import pick_sources, search_candidates
from archon.entrypoints.evaluation.retrieval_metrics import (
    Interval,
    bootstrap_interval,
    hit_rate_at_k,
    ndcg_at_k,
    reciprocal_rank,
)

if TYPE_CHECKING:
    from collections.abc import Iterable, Sequence

    from archon.answering.answer import Answer
    from archon.answering.services import AnsweringServices
    from archon.answering.sources import Source
    from archon.entrypoints.evaluation.golden_set import GoldenQuestion
    from archon.library.books.chunks import Chunk
    from archon.library.books.locations import Location
    from archon.library.store import Candidate

LATENCY_PERCENTILE_COUNT = 100
MEDIAN_PERCENTILE = 50
SLOW_PERCENTILE = 95


class Latency(NamedTuple):
    p50: float
    p95: float


@dataclass(frozen=True)
class QuestionRetrieval:
    """What retrieval returned for one question, and how long it took."""

    question: GoldenQuestion
    candidates: tuple[Candidate, ...]
    sources: tuple[Source, ...]
    seconds: float


@dataclass(frozen=True)
class RetrievalScores:
    k: int  # the number of sources the hit rate and nDCG look at
    hit_rate: Interval
    mrr: Interval
    ndcg: Interval
    candidate_recall: float  # the share of questions whose candidates hold a match, before rerank
    latency: Latency


def retrieve_for_question(
    services: AnsweringServices, question: GoldenQuestion
) -> QuestionRetrieval:
    """Search all books and pick the sources, the way answering does, timing both steps."""
    # Unrounded: retrieval takes well under the 0.1 s the log stopwatch rounds to.
    started_at = time.perf_counter()
    candidates = search_candidates(services, question.question, books=None)
    sources = pick_sources(services, question.question, candidates)
    seconds = time.perf_counter() - started_at
    return QuestionRetrieval(
        question=question,
        candidates=tuple(candidates),
        sources=tuple(sources),
        seconds=seconds,
    )


def source_relevance(question: GoldenQuestion, locations: Sequence[Location]) -> list[bool]:
    """Whether each location matches any of the question's expected passages."""
    return [
        any(passage.matches(location) for passage in question.expected_passages)
        for location in locations
    ]


def score_retrieval(retrievals: Sequence[QuestionRetrieval], k: int) -> RetrievalScores:
    """Hit rate, MRR, nDCG and candidate recall over the covered questions; latency over every
    retrieval, covered or not."""
    covered = [retrieval for retrieval in retrievals if retrieval.question.covered]
    source_relevances = [
        _relevance_of(retrieval.question, [source.chunk for source in retrieval.sources])
        for retrieval in covered
    ]
    candidate_relevances = [
        _relevance_of(retrieval.question, [candidate.chunk for candidate in retrieval.candidates])
        for retrieval in covered
    ]
    hit_rates = [hit_rate_at_k(relevance, k) for relevance in source_relevances]
    reciprocal_ranks = [reciprocal_rank(relevance) for relevance in source_relevances]
    # Every matching candidate can fill a rank, so the ideal ranking counts them (up to k).
    ndcgs = [
        ndcg_at_k(relevance, k, relevant_count=sum(candidate_relevance))
        for relevance, candidate_relevance in zip(
            source_relevances, candidate_relevances, strict=True
        )
    ]
    return RetrievalScores(
        k=k,
        hit_rate=bootstrap_interval(hit_rates),
        mrr=bootstrap_interval(reciprocal_ranks),
        ndcg=bootstrap_interval(ndcgs),
        candidate_recall=_share(any(relevance) for relevance in candidate_relevances),
        latency=latency_of([retrieval.seconds for retrieval in retrievals]),
    )


def _relevance_of(question: GoldenQuestion, chunks: Sequence[Chunk]) -> list[bool]:
    return source_relevance(question, [chunk.location for chunk in chunks])


def latency_of(seconds: Sequence[float]) -> Latency:
    if len(seconds) == 1:
        return Latency(p50=seconds[0], p95=seconds[0])
    percentiles = statistics.quantiles(seconds, n=LATENCY_PERCENTILE_COUNT, method="inclusive")
    return Latency(p50=percentiles[MEDIAN_PERCENTILE - 1], p95=percentiles[SLOW_PERCENTILE - 1])


def abstention_accuracy(questions: Sequence[GoldenQuestion], answers: Sequence[Answer]) -> float:
    """The share of uncovered questions the answer abstained on (coverage NOT_COVERED)."""
    return _share(_is_abstention(answer) for answer in _uncovered_answers(questions, answers))


def false_abstention_rate(questions: Sequence[GoldenQuestion], answers: Sequence[Answer]) -> float:
    """The share of covered questions the answer abstained on."""
    return _share(
        _is_abstention(answer) for _, answer in _covered_questions_answered(questions, answers)
    )


def citation_hit_rate(questions: Sequence[GoldenQuestion], answers: Sequence[Answer]) -> float:
    """The share of covered questions whose answer cites at least one expected passage."""
    return _share(
        any(source_relevance(question, [reference.location for reference in answer.references]))
        for question, answer in _covered_questions_answered(questions, answers)
    )


def coverage_breakdown(
    questions: Sequence[GoldenQuestion], answers: Sequence[Answer]
) -> dict[Coverage, int]:
    """How many covered questions got each coverage."""
    counts = Counter(
        answer.coverage for _, answer in _covered_questions_answered(questions, answers)
    )
    return {coverage: counts[coverage] for coverage in Coverage}


def faithfulness_eligible(answer: Answer) -> bool:
    """An abstaining answer has no book part to check against its sources."""
    return not _is_abstention(answer)


def _covered_questions_answered(
    questions: Sequence[GoldenQuestion], answers: Sequence[Answer]
) -> list[tuple[GoldenQuestion, Answer]]:
    return [
        (question, answer)
        for question, answer in zip(questions, answers, strict=True)
        if question.covered
    ]


def _uncovered_answers(
    questions: Sequence[GoldenQuestion], answers: Sequence[Answer]
) -> list[Answer]:
    return [
        answer for question, answer in zip(questions, answers, strict=True) if not question.covered
    ]


def _is_abstention(answer: Answer) -> bool:
    return answer.coverage == Coverage.NOT_COVERED


def _share(flags: Iterable[bool]) -> float:
    """The fraction of true flags; 0.0 when there are none."""
    flag_list = list(flags)
    if not flag_list:
        return 0.0
    return sum(flag_list) / len(flag_list)
