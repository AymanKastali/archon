import time
from typing import TYPE_CHECKING

import pytest

from archon.answering.answer import Answer, Coverage, Reference
from archon.answering.services import AnsweringServices
from archon.answering.sources import Source
from archon.entrypoints.evaluation.golden_set import ExpectedPassage, GoldenQuestion
from archon.entrypoints.evaluation.scoring import (
    QuestionRetrieval,
    abstention_accuracy,
    citation_hit_rate,
    coverage_breakdown,
    faithfulness_eligible,
    false_abstention_rate,
    latency_of,
    retrieve_for_question,
    score_retrieval,
)
from archon.settings import Settings
from tests.answering.conftest import CANDIDATES, FakeStore, make_candidate

if TYPE_CHECKING:
    from tests.conftest import FakeEmbedder, FakeReranker

K = 2


def covered_question(first_page: int, last_page: int = 0) -> GoldenQuestion:
    passage = ExpectedPassage(
        book_title="DDIA", page_start=first_page, page_end=last_page or first_page
    )
    return GoldenQuestion(
        question="q", expected_answer="a", expected_passages=(passage,), covered=True
    )


UNCOVERED = GoldenQuestion(question="u", expected_answer="", expected_passages=(), covered=False)


def retrieval(
    question: GoldenQuestion, candidate_pages: list[int], source_pages: list[int]
) -> QuestionRetrieval:
    sources = tuple(
        Source(number=n, chunk=make_candidate(page).chunk)
        for n, page in enumerate(source_pages, start=1)
    )
    return QuestionRetrieval(
        question=question,
        candidates=tuple(make_candidate(page) for page in candidate_pages),
        sources=sources,
        seconds=1.0,
    )


def answer(coverage: Coverage, cited_pages: tuple[int, ...] = ()) -> Answer:
    references = [
        Reference(number=n, location=make_candidate(page).chunk.location)
        for n, page in enumerate(cited_pages, start=1)
    ]
    return Answer(text="text", references=references, coverage=coverage)


def test_retrieve_for_question_runs_search_and_picks_sources(
    fake_embedder: FakeEmbedder, fake_reranker: FakeReranker
) -> None:
    store = FakeStore()
    services = AnsweringServices(
        store=store,  # ty: ignore[invalid-argument-type]
        embedder=fake_embedder,
        reranker=fake_reranker,
        chat_model=None,  # ty: ignore[invalid-argument-type]
        settings=Settings(_env_file=None, source_count=K),
    )

    result = retrieve_for_question(services, covered_question(1))

    assert [c.chunk for c in result.candidates] == [c.chunk for c in CANDIDATES]
    assert [source.number for source in result.sources] == [1, 2]
    assert store.searches[0]["books"] is None
    assert result.seconds >= 0


def test_retrieval_seconds_are_not_rounded(
    monkeypatch: pytest.MonkeyPatch, fake_embedder: FakeEmbedder, fake_reranker: FakeReranker
) -> None:
    clock_readings = iter([10.0, 10.04])
    monkeypatch.setattr(time, "perf_counter", lambda: next(clock_readings))
    services = AnsweringServices(
        store=FakeStore(),  # ty: ignore[invalid-argument-type]
        embedder=fake_embedder,
        reranker=fake_reranker,
        chat_model=None,  # ty: ignore[invalid-argument-type]
        settings=Settings(_env_file=None, source_count=K),
    )

    result = retrieve_for_question(services, covered_question(1))

    assert result.seconds == pytest.approx(0.04)


def test_score_retrieval_ignores_uncovered_questions() -> None:
    covered = retrieval(covered_question(1), [1], [1])
    uncovered = retrieval(UNCOVERED, [9], [9])

    scores = score_retrieval([covered, uncovered], K)

    assert scores.k == K
    assert scores.hit_rate.mean == 1.0
    assert scores.mrr.mean == 1.0
    assert scores.latency.p50 == 1.0  # latency counts every retrieval


def test_score_retrieval_counts_several_matching_sources() -> None:
    spanning = retrieval(covered_question(1, 2), [1, 2], [1, 2])

    assert score_retrieval([spanning], K).ndcg.mean == 1.0


def test_score_retrieval_ranks_a_later_hit_lower() -> None:
    second_rank = retrieval(covered_question(2), [1, 2], [1, 2])

    scores = score_retrieval([second_rank], K)

    assert scores.hit_rate.mean == 1.0
    assert scores.mrr.mean == 0.5


def test_candidate_recall_counts_matches_before_rerank() -> None:
    found_only_among_candidates = retrieval(covered_question(3), [1, 2, 3], [1, 2])
    missed = retrieval(covered_question(9), [1, 2, 3], [1, 2])

    scores = score_retrieval([found_only_among_candidates, missed], K)

    assert scores.candidate_recall == 0.5
    assert scores.hit_rate.mean == 0.0


def test_latency_of_single_value() -> None:
    latency = latency_of([2.5])

    assert latency.p50 == latency.p95 == 2.5


def test_latency_of_several_values() -> None:
    latency = latency_of([float(n) for n in range(1, 101)])

    assert latency.p50 == pytest.approx(50.5)
    assert latency.p95 == pytest.approx(95.05)


def test_abstention_accuracy() -> None:
    questions = [UNCOVERED, UNCOVERED, covered_question(1)]
    answers = [
        answer(Coverage.NOT_COVERED),
        answer(Coverage.PARTIALLY_COVERED),
        answer(Coverage.COVERED),
    ]

    assert abstention_accuracy(questions, answers) == 0.5


def test_false_abstention_rate_ignores_partially_covered() -> None:
    questions = [covered_question(1), covered_question(2), covered_question(3), UNCOVERED]
    answers = [
        answer(Coverage.NOT_COVERED),
        answer(Coverage.PARTIALLY_COVERED),
        answer(Coverage.COVERED),
        answer(Coverage.NOT_COVERED),
    ]

    assert false_abstention_rate(questions, answers) == pytest.approx(1 / 3)


def test_citation_hit_rate() -> None:
    questions = [covered_question(1), covered_question(2), UNCOVERED]
    answers = [
        answer(Coverage.COVERED, cited_pages=(3, 1)),
        answer(Coverage.COVERED, cited_pages=(3,)),
        answer(Coverage.COVERED, cited_pages=(1,)),
    ]

    assert citation_hit_rate(questions, answers) == 0.5


def test_coverage_breakdown_counts_covered_questions_only() -> None:
    questions = [covered_question(1), covered_question(2), UNCOVERED]
    answers = [answer(Coverage.COVERED), answer(Coverage.NOT_COVERED), answer(Coverage.COVERED)]

    assert coverage_breakdown(questions, answers) == {
        Coverage.COVERED: 1,
        Coverage.PARTIALLY_COVERED: 0,
        Coverage.NOT_COVERED: 1,
    }


def test_faithfulness_eligible_unless_not_covered() -> None:
    assert faithfulness_eligible(answer(Coverage.COVERED))
    assert faithfulness_eligible(answer(Coverage.PARTIALLY_COVERED))
    assert not faithfulness_eligible(answer(Coverage.NOT_COVERED))
