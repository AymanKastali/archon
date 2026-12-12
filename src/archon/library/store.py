"""The library store: books' chunks in Qdrant, with dense and keyword (BM25) vectors."""

from itertools import batched
from typing import TYPE_CHECKING, Any
from uuid import NAMESPACE_URL, uuid5

from qdrant_client import QdrantClient, models

if TYPE_CHECKING:
    from collections.abc import Sequence

    from archon.library.chunks import Chunk

DENSE_VECTOR = "dense"
KEYWORD_VECTOR = "bm25"
# Qdrant computes this BM25 model on the server, for chunks and questions alike.
KEYWORD_MODEL = "Qdrant/bm25"
RENAME_COLLECTION_ADVICE = "Set ARCHON_COLLECTION_NAME to a new name and ingest the books again."
# Payload keys the store filters or reads back on its own; the rest are only stored.
BOOK_TITLE_KEY = "book_title"
FINGERPRINT_KEY = "fingerprint"
# Each point records how many chunks its book has, so a half-written book is detectable.
BOOK_CHUNK_COUNT_KEY = "book_chunk_count"
UPLOAD_BATCH_SIZE = 64
# Far above the fewer-than-10 books Archon is built for; the facet default is 10.
MAX_BOOKS = 1000


class LibraryStore:
    """One Qdrant collection holding every indexed book's chunks."""

    def __init__(self, client: QdrantClient, collection_name: str, dimension: int) -> None:
        self._client = client
        self._collection_name = collection_name
        self._dimension = dimension

    @classmethod
    def connect(cls, url: str, collection_name: str, dimension: int) -> LibraryStore:
        """A store on the Qdrant server at `url`; nothing is sent until the first call."""
        # "cloud" inference means server-side: the server, not this process, computes BM25.
        client = QdrantClient(url=url, cloud_inference=True)
        return cls(client, collection_name, dimension)

    @property
    def collection_name(self) -> str:
        return self._collection_name

    def ensure_collection(self) -> None:
        """Create the collection if it is missing; reject one sized for another embedding model."""
        if self._client.collection_exists(self._collection_name):
            self._require_matching_dimension()
            return
        self._client.create_collection(
            self._collection_name,
            vectors_config={
                DENSE_VECTOR: models.VectorParams(
                    size=self._dimension, distance=models.Distance.COSINE
                )
            },
            sparse_vectors_config={
                KEYWORD_VECTOR: models.SparseVectorParams(modifier=models.Modifier.IDF)
            },
        )
        self._client.create_payload_index(
            self._collection_name, BOOK_TITLE_KEY, models.PayloadSchemaType.KEYWORD
        )

    def _require_matching_dimension(self) -> None:
        vectors = self._client.get_collection(self._collection_name).config.params.vectors
        if not isinstance(vectors, dict) or DENSE_VECTOR not in vectors:
            message = (
                f"Collection {self._collection_name!r} has no {DENSE_VECTOR!r} vector, so Archon "
                f"did not create it. {RENAME_COLLECTION_ADVICE}"
            )
            raise CollectionMismatchError(message)
        stored_dimension = vectors[DENSE_VECTOR].size
        if stored_dimension != self._dimension:
            message = (
                f"Collection {self._collection_name!r} holds vectors of size {stored_dimension}, "
                f"but the embedding model makes vectors of size {self._dimension}. "
                f"{RENAME_COLLECTION_ADVICE}"
            )
            raise CollectionMismatchError(message)

    def indexed_books(self) -> dict[str, str]:
        """Title -> fingerprint of every book whose chunks are all stored."""
        facet = self._client.facet(
            self._collection_name, BOOK_TITLE_KEY, limit=MAX_BOOKS, exact=True
        )
        fingerprints_by_title: dict[str, str] = {}
        # An exact facet still lists a removed book's title, with a count of 0.
        stored_books = [hit for hit in facet.hits if hit.count > 0]
        for hit in stored_books:
            book_title = str(hit.value)
            book_record = self._book_record(book_title)
            if book_record is not None and hit.count == book_record[BOOK_CHUNK_COUNT_KEY]:
                fingerprints_by_title[book_title] = book_record[FINGERPRINT_KEY]
        return fingerprints_by_title

    def _book_record(self, book_title: str) -> dict[str, Any] | None:
        """Fingerprint and chunk count, as stored on one of the book's points."""
        points, _ = self._client.scroll(
            self._collection_name,
            scroll_filter=_book_filter([book_title]),
            limit=1,
            with_payload=[FINGERPRINT_KEY, BOOK_CHUNK_COUNT_KEY],
        )
        if not points:
            return None  # removed since the facet was counted, e.g. by a concurrent re-ingest
        return points[0].payload

    def replace_book(
        self,
        book_title: str,
        fingerprint: str,
        chunks: Sequence[Chunk],
        vectors: Sequence[list[float]],
    ) -> None:
        """Store a book's chunks in place of whatever was stored under its title."""
        _require_storable_book(book_title, chunks, vectors)
        self.remove_book(book_title)
        points = [
            _point(fingerprint, index, chunk, vector, len(chunks))
            for index, (chunk, vector) in enumerate(zip(chunks, vectors, strict=True))
        ]
        for batch in batched(points, UPLOAD_BATCH_SIZE, strict=False):
            self._client.upsert(self._collection_name, list(batch), wait=True)

    def remove_book(self, book_title: str) -> None:
        """Delete every chunk stored under the title; a title not stored is not an error."""
        self._client.delete(
            self._collection_name,
            points_selector=models.FilterSelector(filter=_book_filter([book_title])),
            wait=True,
        )


def _book_filter(book_titles: Sequence[str]) -> models.Filter:
    return models.Filter(
        must=[
            models.FieldCondition(key=BOOK_TITLE_KEY, match=models.MatchAny(any=list(book_titles)))
        ]
    )


def _require_storable_book(
    book_title: str, chunks: Sequence[Chunk], vectors: Sequence[list[float]]
) -> None:
    if not chunks:
        message = f"{book_title}: no chunks to store; a book without text cannot be indexed"
        raise ValueError(message)
    other_titles = {chunk.location.book_title for chunk in chunks} - {book_title}
    if other_titles:
        # Deleting under one title and storing under another would orphan the stored chunks.
        message = f"{book_title}: given chunks of {sorted(other_titles)}"
        raise ValueError(message)
    if len(chunks) != len(vectors):
        message = f"{book_title}: {len(chunks)} chunks but {len(vectors)} vectors"
        raise ValueError(message)


def _point(
    fingerprint: str, index: int, chunk: Chunk, vector: list[float], book_chunk_count: int
) -> models.PointStruct:
    return models.PointStruct(
        # The same book file always gives the same ids, so a repeated upload overwrites.
        id=str(uuid5(NAMESPACE_URL, f"{fingerprint}:{index}")),
        vector={
            DENSE_VECTOR: vector,
            KEYWORD_VECTOR: models.Document(text=chunk.contextualized_text, model=KEYWORD_MODEL),
        },
        payload=_payload(chunk, fingerprint, book_chunk_count),
    )


def _payload(chunk: Chunk, fingerprint: str, book_chunk_count: int) -> dict[str, Any]:
    location = chunk.location
    return {
        BOOK_TITLE_KEY: location.book_title,
        "page_start": location.page_start,
        "page_end": location.page_end,
        "printed_page_start": location.printed_page_start,
        "printed_page_end": location.printed_page_end,
        "chapter": location.chapter,
        "section": location.section,
        "heading_path": chunk.heading_path,
        "text": chunk.text,
        FINGERPRINT_KEY: fingerprint,
        BOOK_CHUNK_COUNT_KEY: book_chunk_count,
    }


class CollectionMismatchError(Exception):
    """The collection was built for an embedding model with another vector size."""
