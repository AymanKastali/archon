from typing import TYPE_CHECKING
from unittest.mock import MagicMock
from uuid import uuid4

import pytest
from qdrant_client import QdrantClient, models

from archon.library import store as store_module
from archon.library.chunks import Chunk
from archon.library.locations import Location
from archon.library.store import CollectionMismatchError, LibraryStore

if TYPE_CHECKING:
    from collections.abc import Iterator, Sequence

    from tests.conftest import FakeEmbedder

QDRANT_URL = "http://localhost:6333"
EMBEDDING_MODEL = "fake/embedder"


def make_chunks(book_title: str, texts: Sequence[str]) -> list[Chunk]:
    chunks = []
    for index, text in enumerate(texts):
        page = index + 1
        location = Location(
            book_title=book_title,
            page_start=page,
            page_end=page,
            printed_page_start=str(page),
            printed_page_end=str(page),
            chapter="1. Basics",
            section=None,
        )
        chunks.append(Chunk(text=text, heading_path=location.heading_path(), location=location))
    return chunks


def index_book(
    store: LibraryStore,
    fake_embedder: FakeEmbedder,
    book_title: str,
    texts: Sequence[str],
    fingerprint: str | None = None,
) -> list[Chunk]:
    chunks = make_chunks(book_title, texts)
    vectors = fake_embedder.embed_chunks([chunk.contextualized_text for chunk in chunks])
    store.replace_book(book_title, fingerprint or f"fp-{book_title}", chunks, vectors)
    return chunks


@pytest.fixture
def qdrant() -> QdrantClient:
    client = QdrantClient(url=QDRANT_URL)
    try:
        client.get_collections()
    except Exception:  # noqa: BLE001 - any failure means the server is unusable here
        pytest.skip(f"Qdrant is not running at {QDRANT_URL}; start it with: docker compose up -d")
    return client


@pytest.fixture
def store(qdrant: QdrantClient, fake_embedder: FakeEmbedder) -> Iterator[LibraryStore]:
    collection_name = f"test_{uuid4().hex}"
    library_store = LibraryStore.connect(
        QDRANT_URL, collection_name, fake_embedder.dimension, EMBEDDING_MODEL
    )
    library_store.ensure_collection()
    yield library_store
    qdrant.delete_collection(collection_name)


# Unit tests: the client is replaced, no server needed.


def test_connect_sends_documents_to_the_server(monkeypatch: pytest.MonkeyPatch) -> None:
    client_class = MagicMock()
    monkeypatch.setattr(store_module, "QdrantClient", client_class)
    LibraryStore.connect("http://qdrant:6333", "library", 8, EMBEDDING_MODEL)
    client_class.assert_called_once_with(url="http://qdrant:6333", cloud_inference=True)


def test_collection_without_recorded_model_is_rejected() -> None:
    client = MagicMock()
    client.collection_exists.return_value = True
    config = client.get_collection.return_value.config
    config.params.vectors = {"dense": models.VectorParams(size=8, distance=models.Distance.COSINE)}
    config.metadata = None
    with pytest.raises(CollectionMismatchError, match="records no embedding model"):
        LibraryStore(client, "library", 8, EMBEDDING_MODEL).ensure_collection()


def test_replace_book_rejects_mismatched_vectors() -> None:
    library_store = LibraryStore(MagicMock(), "library", 8, EMBEDDING_MODEL)
    chunks = make_chunks("Book A", ["one", "two"])
    with pytest.raises(ValueError, match="Book A"):
        library_store.replace_book("Book A", "fp", chunks, [[0.0] * 8])


def test_replace_book_rejects_chunks_of_another_book() -> None:
    library_store = LibraryStore(MagicMock(), "library", 8, EMBEDDING_MODEL)
    chunks = make_chunks("Book B", ["one"])
    with pytest.raises(ValueError, match="Book B"):
        library_store.replace_book("Book A", "fp", chunks, [[0.0] * 8])


def test_replace_book_rejects_a_book_without_chunks() -> None:
    library_store = LibraryStore(MagicMock(), "library", 8, EMBEDDING_MODEL)
    with pytest.raises(ValueError, match="Book A"):
        library_store.replace_book("Book A", "fp", [], [])


def test_hybrid_search_builds_rrf_query_with_book_filter() -> None:
    client = MagicMock()
    client.query_points.return_value.points = []
    LibraryStore(client, "library", 8, EMBEDDING_MODEL).search(
        "Raft", [0.1] * 8, 5, "hybrid", books=["Book A"]
    )
    query = client.query_points.call_args.kwargs
    book_filter = models.Filter(
        must=[models.FieldCondition(key="book_title", match=models.MatchAny(any=["Book A"]))]
    )
    dense, keyword = query["prefetch"]
    assert (dense.using, keyword.using) == ("dense", "bm25")
    assert dense.query == [0.1] * 8
    assert keyword.query == models.Document(text="Raft", model="Qdrant/bm25")
    assert dense.limit == keyword.limit == 5
    assert dense.filter == keyword.filter == book_filter
    assert query["query"] == models.FusionQuery(fusion=models.Fusion.RRF)
    assert query["limit"] == 5


def test_empty_book_list_searches_all_books() -> None:
    client = MagicMock()
    client.query_points.return_value.points = []
    LibraryStore(client, "library", 8, EMBEDDING_MODEL).search(
        "Raft", [0.1] * 8, 5, "hybrid", books=[]
    )
    prefetches = client.query_points.call_args.kwargs["prefetch"]
    assert [prefetch.filter for prefetch in prefetches] == [None, None]


def test_dense_search_filters_by_book() -> None:
    client = MagicMock()
    client.query_points.return_value.points = []
    LibraryStore(client, "library", 8, EMBEDDING_MODEL).search(
        "Raft", [0.1] * 8, 5, "dense", books=["Book A"]
    )
    query = client.query_points.call_args.kwargs
    assert query["using"] == "dense"
    assert query["query_filter"] == models.Filter(
        must=[models.FieldCondition(key="book_title", match=models.MatchAny(any=["Book A"]))]
    )


def test_point_without_payload_is_reported() -> None:
    client = MagicMock()
    client.query_points.return_value.points = [models.ScoredPoint(id=7, version=1, score=0.5)]
    with pytest.raises(ValueError, match="7"):
        LibraryStore(client, "library", 8, EMBEDDING_MODEL).search("Raft", [0.1] * 8, 5, "dense")


# Integration tests: a real Qdrant, one throwaway collection per test.


@pytest.mark.integration
def test_ensure_collection_is_idempotent(store: LibraryStore) -> None:
    store.ensure_collection()
    assert store.indexed_books() == {}


@pytest.mark.integration
def test_collection_with_other_dimension_is_rejected(store: LibraryStore) -> None:
    other_model_store = LibraryStore.connect(QDRANT_URL, store.collection_name, 16, EMBEDDING_MODEL)
    with pytest.raises(CollectionMismatchError, match=store.collection_name) as error:
        other_model_store.ensure_collection()
    assert "size 8" in str(error.value)
    assert "size 16" in str(error.value)


@pytest.mark.integration
def test_collection_for_another_embedding_model_is_rejected(store: LibraryStore) -> None:
    same_size_store = LibraryStore.connect(QDRANT_URL, store.collection_name, 8, "other/model")
    with pytest.raises(CollectionMismatchError, match="other/model") as error:
        same_size_store.ensure_collection()
    assert EMBEDDING_MODEL in str(error.value)


@pytest.mark.integration
def test_same_file_under_two_titles_keeps_both(
    store: LibraryStore, fake_embedder: FakeEmbedder
) -> None:
    index_book(store, fake_embedder, "Copy A", ["one", "two"], "same-fp")
    index_book(store, fake_embedder, "Copy B", ["one", "two"], "same-fp")
    assert store.indexed_books() == {"Copy A": "same-fp", "Copy B": "same-fp"}


@pytest.mark.integration
def test_replace_book_then_indexed_books(store: LibraryStore, fake_embedder: FakeEmbedder) -> None:
    index_book(store, fake_embedder, "Book A", ["one", "two"], "fp-a")
    index_book(store, fake_embedder, "Book B", ["three"], "fp-b")
    assert store.indexed_books() == {"Book A": "fp-a", "Book B": "fp-b"}


@pytest.mark.integration
def test_replace_book_drops_old_chunks(
    store: LibraryStore, fake_embedder: FakeEmbedder, qdrant: QdrantClient
) -> None:
    index_book(store, fake_embedder, "Book A", ["one", "two", "three"], "fp-1")
    index_book(store, fake_embedder, "Book A", ["one, revised"], "fp-2")
    assert store.indexed_books() == {"Book A": "fp-2"}
    assert qdrant.count(store.collection_name).count == 1


@pytest.mark.integration
def test_interrupted_book_is_not_reported_as_indexed(
    store: LibraryStore, fake_embedder: FakeEmbedder, qdrant: QdrantClient
) -> None:
    index_book(store, fake_embedder, "Book A", ["one", "two"])
    points, _ = qdrant.scroll(store.collection_name, limit=1)
    qdrant.delete(store.collection_name, points_selector=[points[0].id], wait=True)
    assert store.indexed_books() == {}


@pytest.mark.integration
def test_remove_book(store: LibraryStore, fake_embedder: FakeEmbedder) -> None:
    index_book(store, fake_embedder, "Book A", ["one"])
    index_book(store, fake_embedder, "Book B", ["two"])
    store.remove_book("Book A")
    store.remove_book("Not There")
    assert store.indexed_books() == {"Book B": "fp-Book B"}


@pytest.mark.integration
def test_search_returns_chunk_with_its_location(
    store: LibraryStore, fake_embedder: FakeEmbedder
) -> None:
    location = Location(
        book_title="Book A",
        page_start=12,
        page_end=14,
        printed_page_start="xii",
        printed_page_end="xiv",
        chapter="Preface",
        section=None,
    )
    chunk = Chunk(text="Why this book.", heading_path=location.heading_path(), location=location)
    [vector] = fake_embedder.embed_chunks([chunk.contextualized_text])
    store.replace_book("Book A", "fp-a", [chunk], [vector])
    [candidate] = store.search("Why?", vector, 5, "dense")
    assert candidate.chunk == chunk


@pytest.mark.integration
def test_hybrid_search_finds_exact_keyword(
    store: LibraryStore, fake_embedder: FakeEmbedder
) -> None:
    index_book(
        store,
        fake_embedder,
        "Book A",
        [
            "Raft elects a leader per term.",
            "B-trees keep keys sorted.",
            "Caches trade memory for speed.",
        ],
    )
    question = "Raft leader election"
    candidates = store.search(question, fake_embedder.embed_question(question), 3, "hybrid")
    assert candidates[0].chunk.text.startswith("Raft")


@pytest.mark.integration
def test_book_filter_limits_results(store: LibraryStore, fake_embedder: FakeEmbedder) -> None:
    index_book(store, fake_embedder, "Book A", ["one", "two"])
    index_book(store, fake_embedder, "Book B", ["three", "four"])
    question = "three"
    candidates = store.search(
        question, fake_embedder.embed_question(question), 10, "hybrid", books=["Book B"]
    )
    assert [candidate.chunk.location.book_title for candidate in candidates] == ["Book B", "Book B"]


@pytest.mark.integration
def test_dense_search_ranks_the_closest_chunk_first(
    store: LibraryStore, fake_embedder: FakeEmbedder
) -> None:
    chunks = index_book(store, fake_embedder, "Book A", ["one", "two", "three"])
    target = chunks[1].contextualized_text
    candidates = store.search("two", fake_embedder.embed_question(target), 3, "dense")
    assert candidates[0].chunk == chunks[1]
    assert len(candidates) == 3


@pytest.mark.integration
def test_search_of_empty_collection_returns_nothing(
    store: LibraryStore, fake_embedder: FakeEmbedder
) -> None:
    assert store.search("Raft", fake_embedder.embed_question("Raft"), 5, "hybrid") == []
