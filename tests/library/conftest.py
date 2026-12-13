import os
from typing import TYPE_CHECKING, Protocol
from uuid import uuid4

import pytest
from qdrant_client import QdrantClient

from archon.library.books.chunks import Chunk
from archon.library.books.locations import Location
from archon.library.qdrant_store import QdrantLibraryStore

if TYPE_CHECKING:
    from collections.abc import Iterator, Sequence

    from archon.library.store import LibraryStore
    from tests.conftest import FakeEmbedder

QDRANT_URL = "http://localhost:6333"
FAKE_EMBEDDING_MODEL = "fake/embedder"  # the name the Qdrant collection records


class ChunkMaker(Protocol):
    def __call__(self, book_title: str, texts: Sequence[str]) -> list[Chunk]: ...


class BookIndexer(Protocol):
    def __call__(
        self,
        store: LibraryStore,
        book_title: str,
        texts: Sequence[str],
        fingerprint: str | None = None,
    ) -> list[Chunk]: ...


def _chunks_on_consecutive_pages(book_title: str, texts: Sequence[str]) -> list[Chunk]:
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


@pytest.fixture
def make_chunks() -> ChunkMaker:
    """One chunk per text, on pages 1, 2, 3… of the book."""
    return _chunks_on_consecutive_pages


@pytest.fixture
def index_book(fake_embedder: FakeEmbedder) -> BookIndexer:
    """Stores a book of one chunk per text, embedded by the fake embedder."""

    def index(
        store: LibraryStore,
        book_title: str,
        texts: Sequence[str],
        fingerprint: str | None = None,
    ) -> list[Chunk]:
        chunks = _chunks_on_consecutive_pages(book_title, texts)
        vectors = fake_embedder.embed_chunks([chunk.contextualized_text for chunk in chunks])
        store.replace_book(book_title, fingerprint or f"fp-{book_title}", chunks, vectors)
        return chunks

    return index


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
def qdrant_store(qdrant: QdrantClient, fake_embedder: FakeEmbedder) -> Iterator[QdrantLibraryStore]:
    """A Qdrant library store on a throwaway collection, deleted after the test."""
    collection_name = f"test_{uuid4().hex}"
    library_store = QdrantLibraryStore.connect(
        QDRANT_URL, collection_name, fake_embedder.dimension, FAKE_EMBEDDING_MODEL
    )
    library_store.ensure_collection()
    yield library_store
    qdrant.delete_collection(collection_name)
