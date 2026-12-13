"""The retrieval steps of answering, shared by the answering graph and the evaluation."""

from typing import TYPE_CHECKING

from archon.answering.sources import Source

if TYPE_CHECKING:
    from collections.abc import Sequence

    from archon.answering.services import AnsweringServices
    from archon.library.store import Candidate


def search_candidates(
    services: AnsweringServices, question: str, books: Sequence[str] | None
) -> list[Candidate]:
    """The library's best candidates for the question, in the search mode the settings choose."""
    settings = services.settings
    question_vector = services.embedder.embed_question(question)
    return services.store.search(
        question, question_vector, settings.candidate_count, settings.search_mode, books
    )


def pick_sources(
    services: AnsweringServices, question: str, candidates: Sequence[Candidate]
) -> list[Source]:
    """The candidates the chat model may cite, numbered from 1: reranked, or, when reranking is
    off, the first ones in search order."""
    settings = services.settings
    if settings.rerank_enabled:
        best_candidates = services.reranker.rerank(question, candidates, settings.source_count)
    else:
        best_candidates = list(candidates[: settings.source_count])  # search's own order
    return _numbered_sources(best_candidates)


def _numbered_sources(best_candidates: Sequence[Candidate]) -> list[Source]:
    return [
        Source(number=number, chunk=candidate.chunk)
        for number, candidate in enumerate(best_candidates, start=1)
    ]
