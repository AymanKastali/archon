from typing import TYPE_CHECKING, Any

from archon.answering.retrieval import pick_sources, search_candidates
from archon.answering.services import AnsweringServices
from archon.settings import Settings
from tests.answering.conftest import CANDIDATES, FakeStore

if TYPE_CHECKING:
    from tests.conftest import FakeEmbedder, FakeReranker

SOURCE_COUNT = 2


def make_services(
    fake_embedder: FakeEmbedder,
    fake_reranker: FakeReranker,
    store: FakeStore | None = None,
    **setting_values: Any,
) -> AnsweringServices:
    settings = Settings(_env_file=None, source_count=SOURCE_COUNT, **setting_values)
    return AnsweringServices(
        store=store or FakeStore(),  # ty: ignore[invalid-argument-type]
        embedder=fake_embedder,
        reranker=fake_reranker,
        chat_model=None,  # ty: ignore[invalid-argument-type]
        settings=settings,
    )


def test_search_candidates_uses_mode_and_count(
    fake_embedder: FakeEmbedder, fake_reranker: FakeReranker
) -> None:
    store = FakeStore()
    services = make_services(
        fake_embedder, fake_reranker, store, search_mode="dense", candidate_count=3
    )

    candidates = search_candidates(services, "How does replication work?", ["DDIA"])

    assert candidates == CANDIDATES[:3]
    assert store.searches == [
        {
            "question": "How does replication work?",
            "limit": 3,
            "mode": "dense",
            "books": ["DDIA"],
        }
    ]


def test_pick_sources_reranks_when_enabled(
    fake_embedder: FakeEmbedder, fake_reranker: FakeReranker
) -> None:
    services = make_services(fake_embedder, fake_reranker, rerank_enabled=True)

    sources = pick_sources(services, "question", CANDIDATES)

    assert [source.chunk for source in sources] == [c.chunk for c in reversed(CANDIDATES)][
        :SOURCE_COUNT
    ]


def test_pick_sources_keeps_search_order_when_disabled(
    fake_embedder: FakeEmbedder, fake_reranker: FakeReranker
) -> None:
    services = make_services(fake_embedder, fake_reranker, rerank_enabled=False)

    sources = pick_sources(services, "question", CANDIDATES)

    assert [source.chunk for source in sources] == [c.chunk for c in CANDIDATES[:SOURCE_COUNT]]


def test_pick_sources_numbers_from_one(
    fake_embedder: FakeEmbedder, fake_reranker: FakeReranker
) -> None:
    services = make_services(fake_embedder, fake_reranker)

    sources = pick_sources(services, "question", CANDIDATES)

    assert [source.number for source in sources] == [1, 2]
