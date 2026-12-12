from typing import TYPE_CHECKING
from unittest.mock import MagicMock
from uuid import uuid4

import pytest
from qdrant_client import QdrantClient

from archon.library import store as store_module
from archon.library.chunks import Chunk
from archon.library.locations import Location
from archon.library.store import CollectionMismatchError, LibraryStore

if TYPE_CHECKING:
    from collections.abc import Iterator, Sequence

    from tests.conftest import FakeEmbedder

QDRANT_URL = "http://localhost:6333"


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
    library_store = LibraryStore.connect(QDRANT_URL, collection_name, fake_embedder.dimension)
    library_store.ensure_collection()
    yield library_store
    qdrant.delete_collection(collection_name)


# Unit tests: the client is replaced, no server needed.


def test_connect_sends_documents_to_the_server(monkeypatch: pytest.MonkeyPatch) -> None:
    client_class = MagicMock()
    monkeypatch.setattr(store_module, "QdrantClient", client_class)
    LibraryStore.connect("http://qdrant:6333", "library", 8)
    client_class.assert_called_once_with(url="http://qdrant:6333", cloud_inference=True)


def test_replace_book_rejects_mismatched_vectors() -> None:
    library_store = LibraryStore(MagicMock(), "library", 8)
    chunks = make_chunks("Book A", ["one", "two"])
    with pytest.raises(ValueError, match="Book A"):
        library_store.replace_book("Book A", "fp", chunks, [[0.0] * 8])


def test_replace_book_rejects_chunks_of_another_book() -> None:
    library_store = LibraryStore(MagicMock(), "library", 8)
    chunks = make_chunks("Book B", ["one"])
    with pytest.raises(ValueError, match="Book B"):
        library_store.replace_book("Book A", "fp", chunks, [[0.0] * 8])


def test_replace_book_rejects_a_book_without_chunks() -> None:
    library_store = LibraryStore(MagicMock(), "library", 8)
    with pytest.raises(ValueError, match="Book A"):
        library_store.replace_book("Book A", "fp", [], [])


# Integration tests: a real Qdrant, one throwaway collection per test.


@pytest.mark.integration
def test_ensure_collection_is_idempotent(store: LibraryStore) -> None:
    store.ensure_collection()
    assert store.indexed_books() == {}


@pytest.mark.integration
def test_collection_with_other_dimension_is_rejected(store: LibraryStore) -> None:
    other_model_store = LibraryStore.connect(QDRANT_URL, store.collection_name, 16)
    with pytest.raises(CollectionMismatchError, match=store.collection_name) as error:
        other_model_store.ensure_collection()
    assert "size 8" in str(error.value)
    assert "size 16" in str(error.value)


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
