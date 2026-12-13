from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import numpy as np
import pytest
from structlog.testing import capture_logs

from archon.answering import cross_encoder_reranker
from archon.answering.cross_encoder_reranker import CrossEncoderReranker
from archon.library.books.chunks import Chunk
from archon.library.books.locations import Location
from archon.library.store import Candidate

if TYPE_CHECKING:
    from collections.abc import Sequence

    from tests.conftest import FakeReranker


def make_candidate(text: str, book_title: str = "DDIA", score: float = 0.0) -> Candidate:
    location = Location(
        book_title=book_title,
        page_start=1,
        page_end=1,
        printed_page_start="1",
        printed_page_end="1",
        chapter="1. Basics",
        section=None,
    )
    chunk = Chunk(text=text, heading_path=location.heading_path(), location=location)
    return Candidate(chunk=chunk, score=score)


@dataclass
class RankCall:
    query: str
    documents: list[str]
    kwargs: dict[str, object]


@dataclass
class StubCrossEncoder:
    """Records how the reranker builds and calls sentence-transformers' cross-encoder, and scores
    each document by its text."""

    scores: dict[str, float] = field(default_factory=dict)
    model_name: str | None = None
    init_kwargs: dict[str, object] = field(default_factory=dict)
    rank_calls: list[RankCall] = field(default_factory=list)


@pytest.fixture
def stub_cross_encoder(monkeypatch: pytest.MonkeyPatch) -> StubCrossEncoder:
    stub = StubCrossEncoder()

    class StubModel:
        def __init__(self, model_name_or_path: str, **kwargs: object) -> None:
            stub.model_name = model_name_or_path
            stub.init_kwargs = kwargs

        def rank(
            self, query: str, documents: Sequence[str], *, top_k: int, **kwargs: object
        ) -> list[dict[str, object]]:
            stub.rank_calls.append(RankCall(query, list(documents), {"top_k": top_k, **kwargs}))
            best_first = sorted(
                enumerate(documents),
                key=lambda position_and_document: stub.scores.get(position_and_document[1], 0.0),
                reverse=True,
            )
            return [
                {"corpus_id": position, "score": np.float32(stub.scores.get(document, 0.0))}
                for position, document in best_first[:top_k]
            ]

    monkeypatch.setattr(cross_encoder_reranker, "CrossEncoder", StubModel)
    return stub


def score_texts(stub: StubCrossEncoder, scores_by_text: dict[str, float]) -> None:
    for text, score in scores_by_text.items():
        stub.scores[make_candidate(text).chunk.contextualized_text] = score


def test_model_is_loaded_with_given_name_and_device(stub_cross_encoder: StubCrossEncoder) -> None:
    CrossEncoderReranker("BAAI/bge-reranker-v2-m3", "cpu")
    assert stub_cross_encoder.model_name == "BAAI/bge-reranker-v2-m3"
    assert stub_cross_encoder.init_kwargs == {"device": "cpu"}


def test_rerank_orders_by_cross_encoder_score_and_keeps_n(
    stub_cross_encoder: StubCrossEncoder,
) -> None:
    candidates = (
        make_candidate("Raft", score=0.9),
        make_candidate("B-trees", score=0.8),
        make_candidate("Leader election", score=0.7),
    )
    score_texts(stub_cross_encoder, {"Raft": 0.4, "B-trees": 0.1, "Leader election": 0.9})

    reranked = CrossEncoderReranker("model", "cpu").rerank("Who leads?", candidates, keep=2)

    assert [candidate.chunk.text for candidate in reranked] == ["Leader election", "Raft"]
    assert [candidate.score for candidate in reranked] == pytest.approx([0.9, 0.4])
    assert [candidate.chunk.text for candidate in candidates] == [
        "Raft",
        "B-trees",
        "Leader election",
    ]


def test_rerank_scores_contextualized_text_in_batches_of_16(
    stub_cross_encoder: StubCrossEncoder,
) -> None:
    candidates = [make_candidate("Raft"), make_candidate("B-trees"), make_candidate("Paxos")]

    CrossEncoderReranker("model", "cpu").rerank("Who leads?", candidates, keep=2)

    [call] = stub_cross_encoder.rank_calls
    assert call.query == "Who leads?"
    assert call.documents == [candidate.chunk.contextualized_text for candidate in candidates]
    assert call.kwargs == {"top_k": 2, "batch_size": 16, "show_progress_bar": False}


def test_reranked_scores_are_plain_python_floats(stub_cross_encoder: StubCrossEncoder) -> None:
    score_texts(stub_cross_encoder, {"Raft": 0.4, "Paxos": 0.2})

    reranked = CrossEncoderReranker("model", "cpu").rerank(
        "Who leads?", [make_candidate("Raft"), make_candidate("Paxos")], keep=2
    )

    assert all(type(candidate.score) is float for candidate in reranked)


@pytest.mark.usefixtures("stub_cross_encoder")
def test_rerank_maps_results_back_by_position_not_text() -> None:
    candidates = [
        make_candidate("Raft", book_title="DDIA"),
        make_candidate("Raft", book_title="Database Internals"),
    ]

    reranked = CrossEncoderReranker("model", "cpu").rerank("Who leads?", candidates, keep=2)

    books = sorted(candidate.chunk.location.book_title for candidate in reranked)
    assert books == ["DDIA", "Database Internals"]


def test_rerank_keeps_all_when_fewer_than_keep(stub_cross_encoder: StubCrossEncoder) -> None:
    score_texts(stub_cross_encoder, {"Raft": 0.2, "Paxos": 0.7})

    reranked = CrossEncoderReranker("model", "cpu").rerank(
        "Who leads?", [make_candidate("Raft"), make_candidate("Paxos")], keep=6
    )

    assert [candidate.chunk.text for candidate in reranked] == ["Paxos", "Raft"]


def test_rerank_empty_candidates_returns_empty(stub_cross_encoder: StubCrossEncoder) -> None:
    assert CrossEncoderReranker("model", "cpu").rerank("Who leads?", [], keep=6) == []
    assert stub_cross_encoder.rank_calls == []


def test_fake_reranker_reverses_keeps_n_and_scores_best_first(fake_reranker: FakeReranker) -> None:
    candidates = [make_candidate("A"), make_candidate("B"), make_candidate("C")]

    reranked = fake_reranker.rerank("Who leads?", candidates, keep=2)

    assert [candidate.chunk.text for candidate in reranked] == ["C", "B"]
    scores = [candidate.score for candidate in reranked]
    assert scores == sorted(scores, reverse=True)
    assert len(set(scores)) == len(scores)
    assert all(0.0 <= score <= 1.0 for score in scores)


@pytest.mark.integration
def test_bge_reranker_puts_the_answering_passage_first() -> None:
    leader_election = make_candidate(
        "When the leader fails, the remaining nodes hold an election: a node that receives votes "
        "from a majority of the cluster becomes the new leader."
    )
    b_trees = make_candidate(
        "A B-tree breaks the database into fixed-size pages; the branching factor is the number "
        "of references to child pages in one page."
    )
    http_caching = make_candidate(
        "HTTP responses carry a Cache-Control header and an ETag, so clients can reuse a stored "
        "response until it expires."
    )

    reranked = CrossEncoderReranker("BAAI/bge-reranker-v2-m3", "cpu").rerank(
        "How do the nodes of a cluster choose a leader?",
        [b_trees, http_caching, leader_election],
        keep=3,
    )

    assert reranked[0].chunk == leader_election.chunk
    assert all(0.0 <= candidate.score <= 1.0 for candidate in reranked)


def test_loading_the_model_logs_its_name_device_and_time(
    stub_cross_encoder: StubCrossEncoder,  # noqa: ARG001
) -> None:
    with capture_logs() as events:
        CrossEncoderReranker("BAAI/bge-reranker-v2-m3", "cpu")
    [loaded] = events
    assert loaded["event"] == "reranker_model_loaded"
    assert loaded["log_level"] == "debug"
    assert (loaded["model"], loaded["device"]) == ("BAAI/bge-reranker-v2-m3", "cpu")
    assert loaded["seconds"] >= 0.0


def test_rerank_logs_how_many_candidates_it_kept_without_the_question(
    stub_cross_encoder: StubCrossEncoder,  # noqa: ARG001
) -> None:
    candidates = [make_candidate("Raft"), make_candidate("B-trees"), make_candidate("Paxos")]
    model = CrossEncoderReranker("model", "cpu")
    with capture_logs() as events:
        model.rerank("Who leads?", candidates, keep=2)
    [reranked] = events
    assert reranked["event"] == "candidates_reranked"
    assert reranked["log_level"] == "debug"
    assert (reranked["candidates"], reranked["kept"]) == (3, 2)
    assert reranked["seconds"] >= 0.0
    assert "Who leads?" not in str(reranked)
