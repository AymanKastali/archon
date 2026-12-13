from typing import TYPE_CHECKING
from unittest.mock import MagicMock

import pytest
from httpx import Headers
from qdrant_client import QdrantClient, models
from qdrant_client.http.exceptions import UnexpectedResponse
from structlog.testing import capture_logs

from archon.library import qdrant_store as qdrant_store_module
from archon.library.qdrant_store import QdrantLibraryStore
from archon.library.store import IncompatibleLibraryError, LibraryUnreachableError

if TYPE_CHECKING:
    from archon.settings import SearchMode
    from tests.library.conftest import BookIndexer, ChunkMaker

QDRANT_URL = "http://localhost:6333"  # where `qdrant_store` (tests/library/conftest.py) runs
EMBEDDING_MODEL = "fake/embedder"  # the name `qdrant_store` records


# Unit tests: the client is replaced, no server needed.


def test_connect_sends_documents_to_the_server(monkeypatch: pytest.MonkeyPatch) -> None:
    client_class = MagicMock()
    monkeypatch.setattr(qdrant_store_module, "QdrantClient", client_class)
    QdrantLibraryStore.connect("http://qdrant:6333", "library", 8, EMBEDDING_MODEL)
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
    with pytest.raises(IncompatibleLibraryError, match="records no embedding model"):
        QdrantLibraryStore(client, "library", 8, EMBEDDING_MODEL).ensure_collection()


def test_collection_without_keyword_vectors_is_rejected() -> None:
    client = existing_collection(keyword_vectors={})
    with pytest.raises(IncompatibleLibraryError, match="'bm25'"):
        QdrantLibraryStore(client, "library", 8, EMBEDDING_MODEL).ensure_collection()


def test_collection_with_keyword_vectors_without_idf_is_rejected() -> None:
    client = existing_collection(keyword_vectors={"bm25": models.SparseVectorParams()})
    with pytest.raises(IncompatibleLibraryError, match="IDF"):
        QdrantLibraryStore(client, "library", 8, EMBEDDING_MODEL).ensure_collection()


def test_collection_with_other_distance_is_rejected() -> None:
    client = existing_collection(distance=models.Distance.EUCLID)
    with pytest.raises(IncompatibleLibraryError, match="Euclid"):
        QdrantLibraryStore(client, "library", 8, EMBEDDING_MODEL).ensure_collection()


def test_existing_collection_gets_its_book_index() -> None:
    client = existing_collection()
    QdrantLibraryStore(client, "library", 8, EMBEDDING_MODEL).ensure_collection()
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
    assert QdrantLibraryStore(client, "library", 8, EMBEDDING_MODEL).indexed_books() == {
        "Book A": "fp-a"
    }


def test_indexed_books_leaves_out_a_book_missing_chunks() -> None:
    client = stored_books(counted=2, book_record=book_record(book_chunk_count=3))
    assert QdrantLibraryStore(client, "library", 8, EMBEDDING_MODEL).indexed_books() == {}


def test_indexed_books_leaves_out_a_book_removed_after_counting() -> None:
    client = stored_books(counted=3, book_record=[])
    assert QdrantLibraryStore(client, "library", 8, EMBEDDING_MODEL).indexed_books() == {}


def test_stored_titles_include_a_book_missing_chunks() -> None:
    client = stored_books(counted=2, book_record=book_record(book_chunk_count=3))
    library_store = QdrantLibraryStore(client, "library", 8, EMBEDDING_MODEL)
    assert library_store.stored_titles() == {"Book A"}
    assert library_store.indexed_books() == {}


def test_stored_titles_leave_out_a_title_counted_zero() -> None:
    client = stored_books(counted=0, book_record=book_record(book_chunk_count=3))
    assert QdrantLibraryStore(client, "library", 8, EMBEDDING_MODEL).stored_titles() == set()


def test_unreachable_server_raises_library_unreachable() -> None:
    library_store = QdrantLibraryStore.connect("http://localhost:1", "library", 8, EMBEDDING_MODEL)
    sentence = (
        "The library is not reachable at http://localhost:1; "
        "start Qdrant with: docker compose up -d qdrant"
    )
    with pytest.raises(LibraryUnreachableError) as raised:
        library_store.ensure_collection()
    assert str(raised.value) == sentence


def test_replace_book_rejects_mismatched_vectors(make_chunks: ChunkMaker) -> None:
    library_store = QdrantLibraryStore(MagicMock(), "library", 8, EMBEDDING_MODEL)
    chunks = make_chunks("Book A", ["one", "two"])
    with pytest.raises(ValueError, match="Book A"):
        library_store.replace_book("Book A", "fp", chunks, [[0.0] * 8])


def test_replace_book_rejects_chunks_of_another_book(make_chunks: ChunkMaker) -> None:
    library_store = QdrantLibraryStore(MagicMock(), "library", 8, EMBEDDING_MODEL)
    chunks = make_chunks("Book B", ["one"])
    with pytest.raises(ValueError, match="Book B"):
        library_store.replace_book("Book A", "fp", chunks, [[0.0] * 8])


def test_replace_book_rejects_a_book_without_chunks() -> None:
    library_store = QdrantLibraryStore(MagicMock(), "library", 8, EMBEDDING_MODEL)
    with pytest.raises(ValueError, match="Book A"):
        library_store.replace_book("Book A", "fp", [], [])


def test_hybrid_search_builds_rrf_query_with_book_filter() -> None:
    client = MagicMock()
    client.query_points.return_value.points = []
    QdrantLibraryStore(client, "library", 8, EMBEDDING_MODEL).search(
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
    QdrantLibraryStore(client, "library", 8, EMBEDDING_MODEL).search(
        "Raft", [0.1] * 8, 5, "hybrid", books=[]
    )
    prefetches = client.query_points.call_args.kwargs["prefetch"]
    assert [prefetch.filter for prefetch in prefetches] == [None, None]


def test_dense_search_filters_by_book() -> None:
    client = MagicMock()
    client.query_points.return_value.points = []
    QdrantLibraryStore(client, "library", 8, EMBEDDING_MODEL).search(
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
        QdrantLibraryStore(client, "library", 8, EMBEDDING_MODEL).search(
            "Raft", [0.1] * 8, 5, "dense"
        )


def test_search_on_unreachable_server_raises_library_unreachable() -> None:
    library_store = QdrantLibraryStore.connect("http://localhost:1", "library", 8, EMBEDDING_MODEL)
    with pytest.raises(LibraryUnreachableError, match="localhost:1"):
        library_store.search("Raft", [0.1] * 8, 5, "dense")


def test_indexed_books_on_unreachable_server_raises_library_unreachable() -> None:
    library_store = QdrantLibraryStore.connect("http://localhost:1", "library", 8, EMBEDDING_MODEL)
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
    library_store = QdrantLibraryStore(missing_collection_client(), "library", 8, EMBEDDING_MODEL)
    assert library_store.search("Raft", [0.1] * 8, 5, mode) == []


def test_indexed_books_before_any_ingestion_is_empty() -> None:
    library_store = QdrantLibraryStore(missing_collection_client(), "library", 8, EMBEDDING_MODEL)
    assert library_store.indexed_books() == {}


def test_other_server_errors_are_not_hidden() -> None:
    client = MagicMock()
    client.query_points.side_effect = UnexpectedResponse(500, "Error", b"", Headers())
    with pytest.raises(UnexpectedResponse):
        QdrantLibraryStore(client, "library", 8, EMBEDDING_MODEL).search(
            "Raft", [0.1] * 8, 5, "dense"
        )


# Integration tests: a real Qdrant, one throwaway collection per test.


@pytest.mark.integration
@pytest.mark.qdrant
def test_ensure_collection_is_idempotent(qdrant_store: QdrantLibraryStore) -> None:
    qdrant_store.ensure_collection()
    assert qdrant_store.indexed_books() == {}


@pytest.mark.integration
@pytest.mark.qdrant
def test_collection_missing_its_book_index_is_repaired(
    qdrant_store: QdrantLibraryStore, index_book: BookIndexer, qdrant: QdrantClient
) -> None:
    # As if a crash had struck between creating the collection and indexing its book titles.
    qdrant.delete_payload_index(qdrant_store.collection_name, "book_title", wait=True)
    qdrant_store.ensure_collection()
    index_book(qdrant_store, "Book A", ["one"], "fp-a")
    assert qdrant_store.indexed_books() == {"Book A": "fp-a"}


@pytest.mark.integration
@pytest.mark.qdrant
def test_collection_with_other_dimension_is_rejected(qdrant_store: QdrantLibraryStore) -> None:
    other_model_store = QdrantLibraryStore.connect(
        QDRANT_URL, qdrant_store.collection_name, 16, EMBEDDING_MODEL
    )
    with pytest.raises(IncompatibleLibraryError, match=qdrant_store.collection_name) as error:
        other_model_store.ensure_collection()
    assert "size 8" in str(error.value)
    assert "size 16" in str(error.value)


@pytest.mark.integration
@pytest.mark.qdrant
def test_collection_for_another_embedding_model_is_rejected(
    qdrant_store: QdrantLibraryStore,
) -> None:
    same_size_store = QdrantLibraryStore.connect(
        QDRANT_URL, qdrant_store.collection_name, 8, "other/model"
    )
    with pytest.raises(IncompatibleLibraryError, match="other/model") as error:
        same_size_store.ensure_collection()
    assert EMBEDDING_MODEL in str(error.value)


@pytest.mark.integration
@pytest.mark.qdrant
def test_interrupted_book_is_not_reported_as_indexed(
    qdrant_store: QdrantLibraryStore, index_book: BookIndexer, qdrant: QdrantClient
) -> None:
    index_book(qdrant_store, "Book A", ["one", "two"])
    points, _ = qdrant.scroll(qdrant_store.collection_name, limit=1)
    qdrant.delete(qdrant_store.collection_name, points_selector=[points[0].id], wait=True)
    assert qdrant_store.indexed_books() == {}


@pytest.mark.integration
@pytest.mark.qdrant
def test_stored_titles_include_incomplete_books(
    qdrant_store: QdrantLibraryStore, index_book: BookIndexer, qdrant: QdrantClient
) -> None:
    index_book(qdrant_store, "Book A", ["one", "two", "three"])
    points, _ = qdrant.scroll(qdrant_store.collection_name, limit=1)
    qdrant.delete(qdrant_store.collection_name, points_selector=[points[0].id], wait=True)
    assert qdrant_store.stored_titles() == {"Book A"}
    assert qdrant_store.indexed_books() == {}


def test_creating_the_collection_logs_it_once() -> None:
    client = MagicMock()
    client.collection_exists.return_value = False
    with capture_logs() as events:
        QdrantLibraryStore(client, "library", 8, EMBEDDING_MODEL).ensure_collection()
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
        QdrantLibraryStore(existing_collection(), "library", 8, EMBEDDING_MODEL).ensure_collection()
    assert events == []


def test_replace_book_logs_the_chunks_stored_only(make_chunks: ChunkMaker) -> None:
    library_store = QdrantLibraryStore(MagicMock(), "library", 8, EMBEDDING_MODEL)
    chunks = make_chunks("Book A", ["one", "two"])
    with capture_logs() as events:
        library_store.replace_book("Book A", "fp", chunks, [[0.0] * 8, [0.0] * 8])
    assert events == [
        {"event": "book_chunks_stored", "log_level": "debug", "title": "Book A", "chunks": 2},
    ]


def test_remove_book_logs_the_chunks_deleted() -> None:
    library_store = QdrantLibraryStore(MagicMock(), "library", 8, EMBEDDING_MODEL)
    with capture_logs() as events:
        library_store.remove_book("Book A")
    assert events == [{"event": "book_chunks_deleted", "log_level": "debug", "title": "Book A"}]


@pytest.mark.parametrize("mode", ["hybrid", "dense"])
def test_search_logs_its_mode_candidate_count_and_time(mode: SearchMode) -> None:
    client = MagicMock()
    client.query_points.return_value.points = []
    with capture_logs() as events:
        QdrantLibraryStore(client, "library", 8, EMBEDDING_MODEL).search("Raft", [0.1] * 8, 5, mode)
    [searched] = events
    assert searched["event"] == "library_searched"
    assert searched["log_level"] == "debug"
    assert (searched["mode"], searched["candidates"]) == (mode, 0)
    assert searched["seconds"] >= 0.0
    assert "Raft" not in str(searched)
