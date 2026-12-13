"""The library store: books' chunks in Qdrant, with dense and keyword (BM25) vectors."""

from contextlib import contextmanager
from dataclasses import dataclass
from http import HTTPStatus
from itertools import batched
from typing import TYPE_CHECKING, Any, Final, NoReturn, TypedDict, cast
from uuid import NAMESPACE_URL, uuid5

from qdrant_client import QdrantClient, models
from qdrant_client.http.exceptions import ResponseHandlingException, UnexpectedResponse

from archon.library.chunks import Chunk
from archon.library.locations import Location
from archon.logs import Stopwatch, get_logger

if TYPE_CHECKING:
    from collections.abc import Generator, Sequence

    from archon.settings import SearchMode

DENSE_VECTOR = "dense"
KEYWORD_VECTOR = "bm25"
# Qdrant computes this BM25 model on the server, for chunks and questions alike.
KEYWORD_MODEL = "Qdrant/bm25"
RENAME_COLLECTION_ADVICE = "Set ARCHON_COLLECTION_NAME to a new name and ingest the books again."
START_QDRANT_ADVICE = "start Qdrant with: docker compose up -d qdrant"
# Collection metadata key naming the embedding model the dense vectors came from.
EMBEDDING_MODEL_KEY = "embedding_model"
# Payload keys the store filters on or checks books with. `Final` makes each a literal type,
# so the type checker rejects any key the payload TypedDicts below do not declare.
BOOK_TITLE_KEY: Final = "book_title"
FINGERPRINT_KEY: Final = "fingerprint"
# Each point records how many chunks its book has, so a half-written book is detectable.
BOOK_CHUNK_COUNT_KEY: Final = "book_chunk_count"
UPLOAD_BATCH_SIZE = 64
# Far above the fewer-than-10 books Archon is built for; the facet default is 10.
MAX_BOOKS = 1000

_log = get_logger(__name__)


@dataclass(frozen=True)
class Candidate:
    """A chunk found by search, scored by the last stage that ordered it."""

    chunk: Chunk
    # Higher is better. From search: RRF (hybrid) or cosine (dense); after reranking: the
    # cross-encoder's score from 0 to 1. Compare scores only within one stage of one question.
    score: float


class LibraryStore:
    """One Qdrant collection holding every indexed book's chunks."""

    def __init__(
        self, client: QdrantClient, collection_name: str, dimension: int, embedding_model: str
    ) -> None:
        self._client = client
        self._collection_name = collection_name
        self._dimension = dimension
        self._embedding_model = embedding_model

    @classmethod
    def connect(
        cls, url: str, collection_name: str, dimension: int, embedding_model: str
    ) -> LibraryStore:
        """A store on the Qdrant server at `url`; nothing is sent until the first call."""
        # "cloud" inference means server-side: the server, not this process, computes BM25.
        # The version check is off: run in the background, it would print its own warning
        # beside the store's one-line error when the server is down.
        client = QdrantClient(url=url, cloud_inference=True, check_compatibility=False)
        return cls(client, collection_name, dimension, embedding_model)

    @property
    def collection_name(self) -> str:
        return self._collection_name

    def ensure_collection(self) -> None:
        """Create the collection if it is missing, or check that an existing one was built by
        Archon for this embedding model; either way make sure book titles are indexed."""
        collection_exists = self._collection_exists()
        if collection_exists:
            self._require_matching_collection()
        else:
            self._create_collection()
        self._index_book_titles()

    def _collection_exists(self) -> bool:
        # Ingestion calls this first, so a server that is not running is reported here, in the
        # library's terms; a server lost later in the run surfaces as qdrant-client's own error.
        with self._reporting_unreachable_server():
            return self._client.collection_exists(self._collection_name)

    @contextmanager
    def _reporting_unreachable_server(self) -> Generator[None]:
        try:
            yield
        except ResponseHandlingException as error:
            server_url = self._client.init_options.get("url")  # `connect` always sets it
            # The owner reads this sentence as it is, in the ingest report and in the chat.
            message = f"The library is not reachable at {server_url}; {START_QDRANT_ADVICE}"
            raise LibraryUnreachableError(message) from error

    def _require_matching_collection(self) -> None:
        config = self._client.get_collection(self._collection_name).config
        collection_metadata = config.metadata or {}  # None when the collection records none
        self._require_matching_dense_vectors(config.params.vectors)
        self._require_keyword_vectors(config.params.sparse_vectors)
        self._require_matching_embedding_model(collection_metadata)

    def _require_matching_dense_vectors(
        self, vectors: models.VectorParams | dict[str, models.VectorParams] | None
    ) -> None:
        # A collection with one unnamed vector stores it bare, not in a dict of named vectors.
        named_vectors = vectors if isinstance(vectors, dict) else {}
        dense = named_vectors.get(DENSE_VECTOR)
        if dense is None:
            self._reject_missing_vector(DENSE_VECTOR)
        matches_embedding_dimension = dense.size == self._dimension
        if not matches_embedding_dimension:
            message = (
                f"Collection {self._collection_name!r} holds vectors of size {dense.size}, "
                f"but the embedding model makes vectors of size {self._dimension}. "
                f"{RENAME_COLLECTION_ADVICE}"
            )
            raise CollectionMismatchError(message)
        compares_by_cosine = dense.distance == models.Distance.COSINE
        if not compares_by_cosine:
            message = (
                f"Collection {self._collection_name!r} compares vectors by {dense.distance.value} "
                f"distance, not {models.Distance.COSINE.value}. {RENAME_COLLECTION_ADVICE}"
            )
            raise CollectionMismatchError(message)

    def _require_keyword_vectors(
        self, sparse_vectors: dict[str, models.SparseVectorParams] | None
    ) -> None:
        keyword_vectors = sparse_vectors or {}  # None when the collection has no sparse vectors
        keyword = keyword_vectors.get(KEYWORD_VECTOR)
        if keyword is None:
            self._reject_missing_vector(KEYWORD_VECTOR)
        weighs_rare_words_higher = keyword.modifier == models.Modifier.IDF
        if not weighs_rare_words_higher:
            # Without inverse document frequency, common words would weigh as much as rare ones.
            message = (
                f"Collection {self._collection_name!r} scores {KEYWORD_VECTOR!r} keywords without "
                f"IDF. {RENAME_COLLECTION_ADVICE}"
            )
            raise CollectionMismatchError(message)

    def _reject_missing_vector(self, vector_name: str) -> NoReturn:
        message = (
            f"Collection {self._collection_name!r} has no {vector_name!r} vector, so Archon "
            f"did not create it. {RENAME_COLLECTION_ADVICE}"
        )
        raise CollectionMismatchError(message)

    def _require_matching_embedding_model(self, metadata: dict[str, Any]) -> None:
        stored_model = metadata.get(EMBEDDING_MODEL_KEY)
        if stored_model is None:
            message = (
                f"Collection {self._collection_name!r} records no embedding model, so it may "
                f"hold vectors from another model. {RENAME_COLLECTION_ADVICE}"
            )
            raise CollectionMismatchError(message)
        was_built_with_another_model = stored_model != self._embedding_model
        if was_built_with_another_model:
            message = (
                f"Collection {self._collection_name!r} was built with embedding model "
                f"{stored_model!r}, not {self._embedding_model!r}. {RENAME_COLLECTION_ADVICE}"
            )
            raise CollectionMismatchError(message)

    def _create_collection(self) -> None:
        dense_vector_config = models.VectorParams(
            size=self._dimension, distance=models.Distance.COSINE
        )
        keyword_vector_config = models.SparseVectorParams(modifier=models.Modifier.IDF)
        self._client.create_collection(
            self._collection_name,
            vectors_config={DENSE_VECTOR: dense_vector_config},
            sparse_vectors_config={KEYWORD_VECTOR: keyword_vector_config},
            # Two models can share a vector size yet place texts differently: record which.
            metadata={EMBEDDING_MODEL_KEY: self._embedding_model},
        )
        _log.info(
            "collection_created",
            collection=self._collection_name,
            embedding_model=self._embedding_model,
            dimension=self._dimension,
        )

    def _index_book_titles(self) -> None:
        # Qdrant ignores a request for an index that exists, so this also repairs a collection
        # whose creation was cut off before its index, without which `indexed_books` fails.
        self._client.create_payload_index(
            self._collection_name, BOOK_TITLE_KEY, models.PayloadSchemaType.KEYWORD, wait=True
        )

    def indexed_books(self) -> dict[str, str]:
        """Title -> fingerprint of every book whose chunks are all stored; empty before the first
        ingestion."""
        with self._reporting_unreachable_server():
            return self._fingerprints_of_complete_books()

    def _fingerprints_of_complete_books(self) -> dict[str, str]:
        fingerprints_by_title: dict[str, str] = {}
        for book_title, stored_chunk_count in self._chunk_counts_by_title().items():
            book_record = self._book_record(book_title)
            if book_record is None:
                continue
            has_all_its_chunks = stored_chunk_count == book_record[BOOK_CHUNK_COUNT_KEY]
            if not has_all_its_chunks:
                continue
            fingerprints_by_title[book_title] = book_record[FINGERPRINT_KEY]
        return fingerprints_by_title

    def stored_titles(self) -> set[str]:
        """The title of every book with at least one chunk stored, complete or not: a run
        interrupted mid-book leaves a title here that `indexed_books` leaves out."""
        return set(self._chunk_counts_by_title())

    def _chunk_counts_by_title(self) -> dict[str, int]:
        """Each stored book's title -> the number of its chunks in the collection."""
        try:
            facet = self._client.facet(
                self._collection_name, BOOK_TITLE_KEY, limit=MAX_BOOKS, exact=True
            )
        except UnexpectedResponse as error:
            if not _is_missing_collection(error):
                raise
            return {}  # nothing ingested yet
        # An exact facet still lists a removed book's title, with a count of 0.
        return {str(hit.value): hit.count for hit in facet.hits if hit.count > 0}

    def _book_record(self, book_title: str) -> _BookRecord | None:
        """Fingerprint and chunk count, as stored on one of the book's points."""
        this_book = _book_filter([book_title])
        points, _ = self._client.scroll(
            self._collection_name,
            scroll_filter=this_book,
            limit=1,
            with_payload=[FINGERPRINT_KEY, BOOK_CHUNK_COUNT_KEY],
        )
        if not points:
            return None  # removed since the facet was counted, e.g. by a concurrent re-ingest
        first_point = points[0]
        book_record = cast("_BookRecord", first_point.payload)  # asked for exactly these two keys
        return book_record

    def replace_book(
        self,
        book_title: str,
        fingerprint: str,
        chunks: Sequence[Chunk],
        vectors: Sequence[list[float]],
    ) -> None:
        """Store a book's chunks in place of whatever was stored under its title."""
        _require_storable_book(book_title, chunks, vectors)
        self._delete_chunks(book_title)  # not logged: storing the book is the event
        book_chunk_count = len(chunks)
        chunks_with_vectors = zip(chunks, vectors, strict=True)
        points = [
            _point(fingerprint, index, chunk, vector, book_chunk_count)
            for index, (chunk, vector) in enumerate(chunks_with_vectors)
        ]
        for batch in batched(points, UPLOAD_BATCH_SIZE, strict=False):
            self._client.upsert(self._collection_name, list(batch), wait=True)
        _log.debug("book_chunks_stored", title=book_title, chunks=book_chunk_count)

    def search(
        self,
        question: str,
        question_vector: list[float],
        limit: int,
        mode: SearchMode,
        books: Sequence[str] | None = None,
    ) -> list[Candidate]:
        """Up to `limit` candidates, best first, from the given books, or from all books when none
        are given; none before the first ingestion."""
        stopwatch = Stopwatch()
        book_filter = _book_filter(books) if books else None
        searches_by_meaning_only = mode == "dense"
        with self._reporting_unreachable_server():
            if searches_by_meaning_only:
                points = self._dense_search(question_vector, limit, book_filter)
            else:
                points = self._hybrid_search(question, question_vector, limit, book_filter)
        _log.debug(
            "library_searched",
            mode=mode,
            candidates=len(points),
            seconds=stopwatch.elapsed_seconds(),
        )
        return [_candidate_from_point(point) for point in points]

    def _dense_search(
        self, question_vector: list[float], limit: int, book_filter: models.Filter | None
    ) -> list[models.ScoredPoint]:
        return self._query_points(
            question_vector, limit, using=DENSE_VECTOR, query_filter=book_filter
        )

    def _hybrid_search(
        self,
        question: str,
        question_vector: list[float],
        limit: int,
        book_filter: models.Filter | None,
    ) -> list[models.ScoredPoint]:
        # The filter goes on each side, so neither fills its quota with books left out.
        by_meaning = models.Prefetch(
            query=question_vector, using=DENSE_VECTOR, filter=book_filter, limit=limit
        )
        question_keywords = models.Document(text=question, model=KEYWORD_MODEL)
        by_keywords = models.Prefetch(
            query=question_keywords,
            using=KEYWORD_VECTOR,
            filter=book_filter,
            limit=limit,
        )
        # Reciprocal rank fusion: merges the two rankings by position, not by score.
        fusion = models.FusionQuery(fusion=models.Fusion.RRF)
        return self._query_points(fusion, limit, prefetch=[by_meaning, by_keywords])

    def _query_points(
        self,
        query: list[float] | models.FusionQuery,
        limit: int,
        *,
        using: str | None = None,
        query_filter: models.Filter | None = None,
        prefetch: list[models.Prefetch] | None = None,
    ) -> list[models.ScoredPoint]:
        """The points a query finds; none before the first ingestion has created the collection."""
        try:
            response = self._client.query_points(
                self._collection_name,
                query=query,
                using=using,
                query_filter=query_filter,
                prefetch=prefetch,
                limit=limit,
            )
        except UnexpectedResponse as error:
            if not _is_missing_collection(error):
                raise
            return []  # nothing ingested yet
        return response.points

    def remove_book(self, book_title: str) -> None:
        """Delete every chunk stored under the title; a title not stored is not an error."""
        self._delete_chunks(book_title)
        _log.debug("book_chunks_deleted", title=book_title)

    def _delete_chunks(self, book_title: str) -> None:
        this_book = _book_filter([book_title])
        self._client.delete(
            self._collection_name,
            points_selector=models.FilterSelector(filter=this_book),
            wait=True,
        )


def _is_missing_collection(error: UnexpectedResponse) -> bool:
    return error.status_code == HTTPStatus.NOT_FOUND


def _book_filter(book_titles: Sequence[str]) -> models.Filter:
    matches_any_title = models.MatchAny(any=list(book_titles))
    title_condition = models.FieldCondition(key=BOOK_TITLE_KEY, match=matches_any_title)
    return models.Filter(must=[title_condition])


def _require_storable_book(
    book_title: str, chunks: Sequence[Chunk], vectors: Sequence[list[float]]
) -> None:
    if not chunks:
        message = f"{book_title}: no chunks to store; a book without text cannot be indexed"
        raise ValueError(message)
    chunk_titles = {chunk.location.book_title for chunk in chunks}
    other_titles = chunk_titles - {book_title}
    if other_titles:
        # Deleting under one title and storing under another would orphan the stored chunks.
        message = f"{book_title}: given chunks of {sorted(other_titles)}"
        raise ValueError(message)
    chunk_count = len(chunks)
    vector_count = len(vectors)
    has_a_vector_per_chunk = chunk_count == vector_count
    if not has_a_vector_per_chunk:
        message = f"{book_title}: {chunk_count} chunks but {vector_count} vectors"
        raise ValueError(message)


def _point(
    fingerprint: str, index: int, chunk: Chunk, vector: list[float], book_chunk_count: int
) -> models.PointStruct:
    point_id = _point_id(chunk.location.book_title, fingerprint, index)
    keyword_document = models.Document(text=chunk.contextualized_text, model=KEYWORD_MODEL)
    payload = _payload(chunk, fingerprint, book_chunk_count)
    return models.PointStruct(
        id=point_id,
        vector={DENSE_VECTOR: vector, KEYWORD_VECTOR: keyword_document},
        payload=payload,
    )


def _point_id(book_title: str, fingerprint: str, index: int) -> str:
    # Ids depend only on title, fingerprint and position, so a repeated upload overwrites;
    # including the title keeps one file stored under two titles as two books.
    point_key = f"{book_title}:{fingerprint}:{index}"
    point_uuid = uuid5(NAMESPACE_URL, point_key)
    return str(point_uuid)


def _payload(chunk: Chunk, fingerprint: str, book_chunk_count: int) -> _StoredChunk:
    location = chunk.location
    return _StoredChunk(
        book_title=location.book_title,
        page_start=location.page_start,
        page_end=location.page_end,
        printed_page_start=location.printed_page_start,
        printed_page_end=location.printed_page_end,
        chapter=location.chapter,
        section=location.section,
        heading_path=chunk.heading_path,
        text=chunk.text,
        fingerprint=fingerprint,
        book_chunk_count=book_chunk_count,
    )


def _candidate_from_point(point: models.ScoredPoint) -> Candidate:
    if point.payload is None:
        message = f"Point {point.id} came back from Qdrant without its payload"
        raise ValueError(message)
    stored = cast("_StoredChunk", point.payload)  # every point is written by `_payload`
    chunk = _chunk_from_payload(stored)
    return Candidate(chunk=chunk, score=point.score)


def _chunk_from_payload(stored: _StoredChunk) -> Chunk:
    """The inverse of `_payload`: the chunk a stored point was made from."""
    location = Location(
        book_title=stored["book_title"],
        page_start=stored["page_start"],
        page_end=stored["page_end"],
        printed_page_start=stored["printed_page_start"],
        printed_page_end=stored["printed_page_end"],
        chapter=stored["chapter"],
        section=stored["section"],
    )
    return Chunk(text=stored["text"], heading_path=stored["heading_path"], location=location)


class _BookRecord(TypedDict):
    """What every point of a book records about the whole book, to tell when it is complete."""

    fingerprint: str
    book_chunk_count: int


class _StoredChunk(_BookRecord):
    """A point's payload: the chunk and its location, plus the book record."""

    book_title: str
    page_start: int
    page_end: int
    printed_page_start: str
    printed_page_end: str
    chapter: str | None
    section: str | None
    heading_path: str
    text: str


class CollectionMismatchError(Exception):
    """The existing collection was not built by Archon for this embedding model (missing vectors,
    another vector size, distance or model name), so it cannot be searched."""


class LibraryUnreachableError(Exception):
    """The Qdrant server holding the library did not answer, e.g. because it is not running."""
