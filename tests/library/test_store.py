import os
from typing import TYPE_CHECKING
from unittest.mock import MagicMock
from uuid import uuid4

import pytest
from httpx import Headers
from qdrant_client import QdrantClient, models
from qdrant_client.http.exceptions import UnexpectedResponse
from structlog.testing import capture_logs

from archon.library import store as store_module
from archon.library.chunks import Chunk
from archon.library.locations import Location
from archon.library.store import CollectionMismatchError, LibraryStore, LibraryUnreachableError

if TYPE_CHECKING:
    from collections.abc import Iterator, Sequence

    from archon.settings import SearchMode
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
        reason = f"Qdrant is not running at {QDRANT_URL}; start it with: docker compose up -d"
        if os.environ.get("CI"):
            pytest.fail(reason)  # CI provides Qdrant, so a skip there would hide lost coverage
        pytest.skip(reason)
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
    client_class.assert_called_once_with(
        url="http://qdrant:6333", cloud_inference=True, check_compatibility=False
    )


def existing_collection(
    distance: models.Distance = models.Distance.COSINE,
    keyword_vectors: dict[str, models.SparseVectorParams] | None = None,
    metadata: dict[str, str] | None = None,
) -> MagicMock:
    """A client whose collection already exists, built as Archon builds it unless told otherwise."""
    client = MagicMock()
    client.collection_exists.return_value = True
    config = client.get_collection.return_value.config
    config.params.vectors = {"dense": models.VectorParams(size=8, distance=distance)}
    config.params.sparse_vectors = (
        {"bm25": models.SparseVectorParams(modifier=models.Modifier.IDF)}
        if keyword_vectors is None
        else keyword_vectors
    )
    config.metadata = {"embedding_model": EMBEDDING_MODEL} if metadata is None else metadata
    return client


def test_collection_without_recorded_model_is_rejected() -> None:
    client = existing_collection(metadata={})
    with pytest.raises(CollectionMismatchError, match="records no embedding model"):
        LibraryStore(client, "library", 8, EMBEDDING_MODEL).ensure_collection()


def test_collection_without_keyword_vectors_is_rejected() -> None:
    client = existing_collection(keyword_vectors={})
    with pytest.raises(CollectionMismatchError, match="'bm25'"):
        LibraryStore(client, "library", 8, EMBEDDING_MODEL).ensure_collection()


def test_collection_with_keyword_vectors_without_idf_is_rejected() -> None:
    client = existing_collection(keyword_vectors={"bm25": models.SparseVectorParams()})
    with pytest.raises(CollectionMismatchError, match="IDF"):
        LibraryStore(client, "library", 8, EMBEDDING_MODEL).ensure_collection()


def test_collection_with_other_distance_is_rejected() -> None:
    client = existing_collection(distance=models.Distance.EUCLID)
    with pytest.raises(CollectionMismatchError, match="Euclid"):
        LibraryStore(client, "library", 8, EMBEDDING_MODEL).ensure_collection()


def test_existing_collection_gets_its_book_index() -> None:
    client = existing_collection()
    LibraryStore(client, "library", 8, EMBEDDING_MODEL).ensure_collection()
    client.create_payload_index.assert_called_once_with(
        "library", "book_title", models.PayloadSchemaType.KEYWORD, wait=True
    )


def stored_books(counted: int, book_record: list[models.Record]) -> MagicMock:
    """A client holding "Book A" with `counted` chunks; scrolling it returns `book_record`."""
    client = MagicMock()
    client.facet.return_value = models.FacetResponse(
        hits=[models.FacetValueHit(value="Book A", count=counted)]
    )
    client.scroll.return_value = (book_record, None)
    return client


def book_record(book_chunk_count: int) -> list[models.Record]:
    payload = {"fingerprint": "fp-a", "book_chunk_count": book_chunk_count}
    return [models.Record(id=1, payload=payload)]


def test_indexed_books_reports_a_complete_book() -> None:
    client = stored_books(counted=3, book_record=book_record(book_chunk_count=3))
    assert LibraryStore(client, "library", 8, EMBEDDING_MODEL).indexed_books() == {"Book A": "fp-a"}


def test_indexed_books_leaves_out_a_book_missing_chunks() -> None:
    client = stored_books(counted=2, book_record=book_record(book_chunk_count=3))
    assert LibraryStore(client, "library", 8, EMBEDDING_MODEL).indexed_books() == {}


def test_indexed_books_leaves_out_a_book_removed_after_counting() -> None:
    client = stored_books(counted=3, book_record=[])
    assert LibraryStore(client, "library", 8, EMBEDDING_MODEL).indexed_books() == {}


def test_stored_titles_include_a_book_missing_chunks() -> None:
    client = stored_books(counted=2, book_record=book_record(book_chunk_count=3))
    library_store = LibraryStore(client, "library", 8, EMBEDDING_MODEL)
    assert library_store.stored_titles() == {"Book A"}
    assert library_store.indexed_books() == {}


def test_stored_titles_leave_out_a_title_counted_zero() -> None:
    client = stored_books(counted=0, book_record=book_record(book_chunk_count=3))
    assert LibraryStore(client, "library", 8, EMBEDDING_MODEL).stored_titles() == set()


def test_unreachable_server_raises_library_unreachable() -> None:
    library_store = LibraryStore.connect("http://localhost:1", "library", 8, EMBEDDING_MODEL)
    sentence = (
        "The library is not reachable at http://localhost:1; "
        "start Qdrant with: docker compose up -d qdrant"
    )
    with pytest.raises(LibraryUnreachableError) as raised:
        library_store.ensure_collection()
    assert str(raised.value) == sentence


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


def test_search_on_unreachable_server_raises_library_unreachable() -> None:
    library_store = LibraryStore.connect("http://localhost:1", "library", 8, EMBEDDING_MODEL)
    with pytest.raises(LibraryUnreachableError, match="localhost:1"):
        library_store.search("Raft", [0.1] * 8, 5, "dense")


def test_indexed_books_on_unreachable_server_raises_library_unreachable() -> None:
    library_store = LibraryStore.connect("http://localhost:1", "library", 8, EMBEDDING_MODEL)
    with pytest.raises(LibraryUnreachableError, match="localhost:1"):
        library_store.indexed_books()


def missing_collection_client() -> MagicMock:
    client = MagicMock()
    not_found = UnexpectedResponse(404, "Not Found", b"Collection not found", Headers())
    client.query_points.side_effect = not_found
    client.facet.side_effect = not_found
    return client


@pytest.mark.parametrize("mode", ["hybrid", "dense"])
def test_search_before_any_ingestion_finds_nothing(mode: SearchMode) -> None:
    library_store = LibraryStore(missing_collection_client(), "library", 8, EMBEDDING_MODEL)
    assert library_store.search("Raft", [0.1] * 8, 5, mode) == []


def test_indexed_books_before_any_ingestion_is_empty() -> None:
    library_store = LibraryStore(missing_collection_client(), "library", 8, EMBEDDING_MODEL)
    assert library_store.indexed_books() == {}


def test_other_server_errors_are_not_hidden() -> None:
    client = MagicMock()
    client.query_points.side_effect = UnexpectedResponse(500, "Error", b"", Headers())
    with pytest.raises(UnexpectedResponse):
        LibraryStore(client, "library", 8, EMBEDDING_MODEL).search("Raft", [0.1] * 8, 5, "dense")


# Integration tests: a real Qdrant, one throwaway collection per test.


@pytest.mark.integration
@pytest.mark.qdrant
def test_ensure_collection_is_idempotent(store: LibraryStore) -> None:
    store.ensure_collection()
    assert store.indexed_books() == {}


@pytest.mark.integration
@pytest.mark.qdrant
def test_collection_missing_its_book_index_is_repaired(
    store: LibraryStore, fake_embedder: FakeEmbedder, qdrant: QdrantClient
) -> None:
    # As if a crash had struck between creating the collection and indexing its book titles.
    qdrant.delete_payload_index(store.collection_name, "book_title", wait=True)
    store.ensure_collection()
    index_book(store, fake_embedder, "Book A", ["one"], "fp-a")
    assert store.indexed_books() == {"Book A": "fp-a"}


@pytest.mark.integration
@pytest.mark.qdrant
def test_collection_with_other_dimension_is_rejected(store: LibraryStore) -> None:
    other_model_store = LibraryStore.connect(QDRANT_URL, store.collection_name, 16, EMBEDDING_MODEL)
    with pytest.raises(CollectionMismatchError, match=store.collection_name) as error:
        other_model_store.ensure_collection()
    assert "size 8" in str(error.value)
    assert "size 16" in str(error.value)


@pytest.mark.integration
@pytest.mark.qdrant
def test_collection_for_another_embedding_model_is_rejected(store: LibraryStore) -> None:
    same_size_store = LibraryStore.connect(QDRANT_URL, store.collection_name, 8, "other/model")
    with pytest.raises(CollectionMismatchError, match="other/model") as error:
        same_size_store.ensure_collection()
    assert EMBEDDING_MODEL in str(error.value)


@pytest.mark.integration
@pytest.mark.qdrant
def test_same_file_under_two_titles_keeps_both(
    store: LibraryStore, fake_embedder: FakeEmbedder
) -> None:
    index_book(store, fake_embedder, "Copy A", ["one", "two"], "same-fp")
    index_book(store, fake_embedder, "Copy B", ["one", "two"], "same-fp")
    assert store.indexed_books() == {"Copy A": "same-fp", "Copy B": "same-fp"}


@pytest.mark.integration
@pytest.mark.qdrant
def test_replace_book_then_indexed_books(store: LibraryStore, fake_embedder: FakeEmbedder) -> None:
    index_book(store, fake_embedder, "Book A", ["one", "two"], "fp-a")
    index_book(store, fake_embedder, "Book B", ["three"], "fp-b")
    assert store.indexed_books() == {"Book A": "fp-a", "Book B": "fp-b"}


@pytest.mark.integration
@pytest.mark.qdrant
def test_replace_book_drops_old_chunks(
    store: LibraryStore, fake_embedder: FakeEmbedder, qdrant: QdrantClient
) -> None:
    index_book(store, fake_embedder, "Book A", ["one", "two", "three"], "fp-1")
    index_book(store, fake_embedder, "Book A", ["one, revised"], "fp-2")
    assert store.indexed_books() == {"Book A": "fp-2"}
    assert qdrant.count(store.collection_name).count == 1


@pytest.mark.integration
@pytest.mark.qdrant
def test_interrupted_book_is_not_reported_as_indexed(
    store: LibraryStore, fake_embedder: FakeEmbedder, qdrant: QdrantClient
) -> None:
    index_book(store, fake_embedder, "Book A", ["one", "two"])
    points, _ = qdrant.scroll(store.collection_name, limit=1)
    qdrant.delete(store.collection_name, points_selector=[points[0].id], wait=True)
    assert store.indexed_books() == {}


@pytest.mark.integration
@pytest.mark.qdrant
def test_stored_titles_include_incomplete_books(
    store: LibraryStore, fake_embedder: FakeEmbedder, qdrant: QdrantClient
) -> None:
    index_book(store, fake_embedder, "Book A", ["one", "two", "three"])
    points, _ = qdrant.scroll(store.collection_name, limit=1)
    qdrant.delete(store.collection_name, points_selector=[points[0].id], wait=True)
    assert store.stored_titles() == {"Book A"}
    assert store.indexed_books() == {}


@pytest.mark.integration
@pytest.mark.qdrant
def test_remove_book(store: LibraryStore, fake_embedder: FakeEmbedder) -> None:
    index_book(store, fake_embedder, "Book A", ["one"])
    index_book(store, fake_embedder, "Book B", ["two"])
    store.remove_book("Book A")
    store.remove_book("Not There")
    assert store.indexed_books() == {"Book B": "fp-Book B"}


@pytest.mark.integration
@pytest.mark.qdrant
@pytest.mark.parametrize(
    ("chapter", "section"), [("Preface", None), (None, None), ("2. Logs", "2.1 Segments")]
)
def test_search_returns_chunk_with_its_location(
    store: LibraryStore, fake_embedder: FakeEmbedder, chapter: str | None, section: str | None
) -> None:
    location = Location(
        book_title="Book A",
        page_start=12,
        page_end=14,
        printed_page_start="xii",
        printed_page_end="xiv",
        chapter=chapter,
        section=section,
    )
    chunk = Chunk(text="Why this book.", heading_path=location.heading_path(), location=location)
    [vector] = fake_embedder.embed_chunks([chunk.contextualized_text])
    store.replace_book("Book A", "fp-a", [chunk], [vector])
    [candidate] = store.search("Why?", vector, 5, "dense")
    assert candidate.chunk == chunk


@pytest.mark.integration
@pytest.mark.qdrant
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
@pytest.mark.qdrant
def test_book_filter_limits_results(store: LibraryStore, fake_embedder: FakeEmbedder) -> None:
    index_book(store, fake_embedder, "Book A", ["one", "two"])
    index_book(store, fake_embedder, "Book B", ["three", "four"])
    question = "three"
    candidates = store.search(
        question, fake_embedder.embed_question(question), 10, "hybrid", books=["Book B"]
    )
    assert [candidate.chunk.location.book_title for candidate in candidates] == ["Book B", "Book B"]


@pytest.mark.integration
@pytest.mark.qdrant
def test_dense_search_ranks_the_closest_chunk_first(
    store: LibraryStore, fake_embedder: FakeEmbedder
) -> None:
    chunks = index_book(store, fake_embedder, "Book A", ["one", "two", "three"])
    target = chunks[1].contextualized_text
    candidates = store.search("two", fake_embedder.embed_question(target), 3, "dense")
    assert candidates[0].chunk == chunks[1]
    assert len(candidates) == 3


@pytest.mark.integration
@pytest.mark.qdrant
def test_search_of_empty_collection_returns_nothing(
    store: LibraryStore, fake_embedder: FakeEmbedder
) -> None:
    assert store.search("Raft", fake_embedder.embed_question("Raft"), 5, "hybrid") == []


def test_creating_the_collection_logs_it_once() -> None:
    client = MagicMock()
    client.collection_exists.return_value = False
    with capture_logs() as events:
        LibraryStore(client, "library", 8, EMBEDDING_MODEL).ensure_collection()
    assert events == [
        {
            "event": "collection_created",
            "log_level": "info",
            "collection": "library",
            "embedding_model": EMBEDDING_MODEL,
            "dimension": 8,
        }
    ]


def test_existing_collection_logs_nothing() -> None:
    with capture_logs() as events:
        LibraryStore(existing_collection(), "library", 8, EMBEDDING_MODEL).ensure_collection()
    assert events == []


def test_replace_book_logs_the_chunks_stored_only() -> None:
    library_store = LibraryStore(MagicMock(), "library", 8, EMBEDDING_MODEL)
    chunks = make_chunks("Book A", ["one", "two"])
    with capture_logs() as events:
        library_store.replace_book("Book A", "fp", chunks, [[0.0] * 8, [0.0] * 8])
    assert events == [
        {"event": "book_chunks_stored", "log_level": "debug", "title": "Book A", "chunks": 2},
    ]


def test_remove_book_logs_the_chunks_deleted() -> None:
    library_store = LibraryStore(MagicMock(), "library", 8, EMBEDDING_MODEL)
    with capture_logs() as events:
        library_store.remove_book("Book A")
    assert events == [{"event": "book_chunks_deleted", "log_level": "debug", "title": "Book A"}]


@pytest.mark.parametrize("mode", ["hybrid", "dense"])
def test_search_logs_its_mode_candidate_count_and_time(mode: SearchMode) -> None:
    client = MagicMock()
    client.query_points.return_value.points = []
    with capture_logs() as events:
        LibraryStore(client, "library", 8, EMBEDDING_MODEL).search("Raft", [0.1] * 8, 5, mode)
    [searched] = events
    assert searched["event"] == "library_searched"
    assert searched["log_level"] == "debug"
    assert (searched["mode"], searched["candidates"]) == (mode, 0)
    assert searched["seconds"] >= 0.0
    assert "Raft" not in str(searched)
