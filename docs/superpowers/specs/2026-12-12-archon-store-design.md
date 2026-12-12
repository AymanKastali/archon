# Archon library store — design (plan Task 6)

Parent design: `docs/superpowers/specs/2026-12-11-archon-rag-design.md`
(Stack: "Vector store"; "Ingestion" step 5; "Answering" step 2; "Code
architecture"). Plan task: `docs/superpowers/plans/2026-12-11-archon-rag.md`,
"Task 6: Library store (Qdrant)". Embedder:
`docs/superpowers/specs/2026-12-12-archon-embedder-design.md`. Vocabulary:
`CONTEXT.md` (**Chunk**, **Contextualized text**, **Location**, **Hybrid
search**, **Candidate**). The parent design and plan still apply; this document
narrows them and records where it departs from them.

## Intent

The library store is where indexed books live. Ingestion (Task 8) puts each
book's chunks in it, with their vectors; answering (Task 12) asks it for the
chunks most likely to answer a question. It is the one place that talks to
Qdrant.

Done means:

- A book's chunks can be written, replaced when the PDF changes, and removed,
  one book at a time, without touching other books.
- Archon can ask which books are fully indexed, and with which fingerprint, so
  ingestion skips unchanged books and re-indexes a book whose last run was
  cut off.
- A question returns up to `limit` chunks, best first, found by meaning
  (dense vectors) and by exact words (BM25), fused with RRF. Searching all
  books is the normal case; a list of book titles narrows it.
- Each returned chunk comes back with its full location, so references are
  built from stored metadata, never from model output.

## Goals

- One wrapper, `library/store.py`, is the only module that imports
  qdrant-client. Callers never see Qdrant types.
- Keyword search runs inside Qdrant (server-side BM25). No extra Python
  package for sparse vectors.
- Writes are safe to repeat and safe to interrupt: a crash mid-book leaves
  that book marked "not indexed", never "indexed with half its chunks".
- Tests that need Qdrant run against the real server in Docker; the rest mock
  the client.

## Non-goals

- Embedding. The store takes vectors; the embedder (Task 5) makes them.
- Reranking (Task 7). Candidate scores are only for ordering.
- Multiple collections, sharding, replication, snapshots, quantization, gRPC,
  authentication. None is needed for fewer than 10 books on one machine.
- Migrating a collection when the embedding model changes. A mismatch is
  reported (see "Collection"); the fix is a new collection name and a re-run.
- Choosing books automatically. The UI's book picker (Task 13) passes titles.

## Interface

`src/archon/library/store.py`:

```python
@dataclass(frozen=True)
class Candidate:
    chunk: Chunk
    score: float  # order only: RRF score in hybrid mode, cosine in dense mode

class LibraryStore:
    def __init__(self, client: QdrantClient, collection_name: str, dimension: int,
                 embedding_model: str) -> None: ...
    @classmethod
    def connect(cls, url: str, collection_name: str, dimension: int,
                embedding_model: str) -> LibraryStore: ...
    @property
    def collection_name(self) -> str: ...
    def ensure_collection(self) -> None: ...
    def indexed_books(self) -> dict[str, str]: ...  # book title -> fingerprint
    def replace_book(self, book_title: str, fingerprint: str,
                     chunks: Sequence[Chunk], vectors: Sequence[list[float]]) -> None: ...
    def remove_book(self, book_title: str) -> None: ...
    def search(self, question: str, question_vector: list[float], limit: int,
               mode: SearchMode, books: Sequence[str] | None = None) -> list[Candidate]: ...
```

This matches the plan. `connect` builds the client so callers never import
qdrant-client; the constructor takes a client so unit tests can pass a mock.
No `Settings` import: ingestion and `build_answering_services()` pass
`settings.qdrant_url`, `settings.collection_name`, `TextEmbedder.dimension`,
`settings.embedding_model`,
`settings.candidate_count` and `settings.search_mode`.

## Decisions

All are *my call* unless marked otherwise: the owner asked for recommended
practice throughout, and said questions usually search **all books**
(*owner*).

### Connecting

- `connect` builds `QdrantClient(url=url, cloud_inference=True)`.
  **Departure from the plan, which does not mention it:** with the default
  `cloud_inference=False`, qdrant-client turns every `models.Document` into a
  vector on the client and needs the optional `fastembed` package. With
  `True`, the documents go to the server, which computes BM25 itself
  (Qdrant 1.15.3 or later). The name says "cloud", but it means "server-side"
  and works with a self-hosted server.
- REST, the client's default. gRPC adds a port and buys nothing at this size.
- `connect` does not contact the server. The first real call fails with
  qdrant-client's connection error if Qdrant is down; the store does not catch
  it. The caller (ingestion's command line, the API's startup) reports it.

### Collection

- `ensure_collection` creates the collection if it does not exist, and
  checks it if it does. It is safe to call on every start. It always
  (re)creates the `book_title` index, which Qdrant treats as a no-op when the
  index exists: a run cut off between creating the collection and indexing it
  is repaired by the next start instead of breaking `indexed_books`.
- Named vectors: `"dense"`, size `dimension`, cosine distance (vectors are
  already normalized, so cosine equals dot product); `"bm25"`, sparse, with
  `modifier=IDF` so Qdrant applies inverse document frequency at query time.
  HNSW and storage settings stay at Qdrant's defaults.
- Keyword payload index on `book_title`: book filters, per-book deletes and
  per-book counts all filter on it.
- If the collection exists but has no `"dense"` vector, a `"dense"` size other
  than `dimension`, a distance other than cosine, or no `"bm25"` vector with
  IDF, raise
  `CollectionMismatchError` naming the collection and what differs, and saying
  to set `ARCHON_COLLECTION_NAME` to a new name and re-ingest.
  This happens when the embedding model is changed by setting. Failing at
  startup beats failing, or silently mis-searching, at the first query.
- The collection's metadata records `embedding_model` (the model name). An
  existing collection recorded with another name, or none, also raises
  `CollectionMismatchError`: two models can make vectors of the same size
  that are still not comparable, and the size check alone would miss that.

### Points

- One point per chunk. Point id =
  `uuid5(NAMESPACE_URL, f"{book_title}:{fingerprint}:{index}")`: the same book
  always gives the same ids, so a repeat upload overwrites instead of
  duplicating. **Departure from the plan**, which left out the title: the same
  PDF saved under two names would otherwise share ids, and each title would
  overwrite the other on every run (found in the final review).
- Vectors: `"dense"` = the embedder's vector; `"bm25"` =
  `models.Document(text=chunk.contextualized_text, model="Qdrant/bm25")`.
  Chunks and questions go through the same BM25 model, as Qdrant requires.
- Payload, flat, all JSON-native: `book_title`, `page_start`, `page_end`,
  `printed_page_start`, `printed_page_end`, `chapter`, `section` (null when
  unknown), `heading_path`, `text`, `fingerprint`, `book_chunk_count`.
  `contextualized_text` is not stored: `Chunk` derives it from `heading_path`
  and `text`. Search rebuilds `Chunk` and `Location` from this payload, and a
  round trip returns equal objects.

### Writing a book

- `replace_book` raises `ValueError` if `chunks` and `vectors` differ in
  length, if `chunks` is empty, or if a chunk's location names another book. A book with no text is an ingestion error
  to report, not an empty book to store.
- Order: delete every point whose `book_title` matches, then upload the new
  points in batches of 64 (qdrant-client's default), each write with
  `wait=True` so the next step sees it. Upload uses `upsert` per batch or
  `upload_points` (left to the builder; the integration tests prove BM25 runs
  on the server either way).
- Not atomic, on purpose: Qdrant has no multi-write transactions. Safety comes
  from `indexed_books` (next section), which never reports a book whose points
  are incomplete. An interrupted run is repaired by the next one.
- `remove_book` deletes every point whose `book_title` matches, `wait=True`.
  Removing a book that is not there is not an error.

### Which books are indexed

- `indexed_books` returns title → fingerprint only for books stored
  completely. For each title (from Qdrant's facet count on `book_title`,
  exact, with a limit well above 10), it reads one point's `fingerprint` and
  `book_chunk_count`, and reports the book only if the title's point count
  equals `book_chunk_count`. A book cut off mid-upload, or mid-delete, has the
  wrong count, is left out, and is re-indexed on the next run.
- Before any book is indexed, the result is `{}`.

### Searching

- `hybrid` (default): one `query_points` call with two prefetches, dense
  (`question_vector`, using `"dense"`) and keyword
  (`models.Document(text=question, model="Qdrant/bm25")`, using `"bm25"`),
  each with `limit=limit`, fused by `FusionQuery(fusion=Fusion.RRF)`, final
  `limit=limit`. Qdrant's docs start prefetches at 100; here `limit` is the
  candidate count (20 by default, lowered from 50 for reranker latency), still
  over three times the 6 sources the reranker keeps. Whether a deeper prefetch
  than the candidate count improves recall is for the evaluation to show.
- `dense`: one dense query, for comparing modes in evaluation (Task 14).
- `books`: `None` or empty means all books. *(My call: an empty picker in
  the UI reads as "no filter", and searching all books is the owner's normal
  case.)* Otherwise a `MatchAny` filter on `book_title`, applied to both
  prefetches so neither side fills its quota with excluded books.
- Payload is returned, vectors are not. Results come back best first.
- An empty collection, or a filter that matches nothing, returns `[]`.

### Running Qdrant

- `docker-compose.yml` gets one service now: `qdrant`, image
  `qdrant/qdrant:v1.20.3` (pinned, as the plan says), port
  `127.0.0.1:6333:6333` (reachable from this machine only; the plan said
  6333), named volume `qdrant_storage` mounted at `/qdrant/storage`,
  `restart: unless-stopped`. Later tasks add Langfuse, the API and the UI.

## Import contracts

Added to `pyproject.toml` with this task:

```toml
[[tool.importlinter.contracts]]
name = "Only the store imports qdrant-client"
type = "protected"
protected_modules = ["qdrant_client"]
allowed_importers = ["archon.library.store"]
```

The `library/` layers contract already lists `(store)` above
`(chunking) | (embedder)`. The store imports `chunks` and `locations`, both
below it, and `SearchMode` from `settings`, the bottom layer.

## Testing

Test-first, per `CLAUDE.md`. Vectors come from the `fake_embedder` fixture
(dimension 8); chunks are built in the tests, never from real books.

**Unit tests** (`tests/library/test_store.py`, `QdrantClient` replaced by a
recording stub or `unittest.mock`):

- `test_hybrid_search_builds_rrf_query_with_book_filter`: two prefetches
  (dense and BM25 `Document`), RRF fusion, the `MatchAny` filter on both.
- `test_empty_book_list_searches_all_books`: no filter is sent.
- `test_replace_book_rejects_mismatched_vectors`
- `test_replace_book_rejects_a_book_without_chunks`
- `test_replace_book_rejects_chunks_of_another_book`: deleting under one
  title and storing under another would orphan points.
- `test_dense_search_filters_by_book`
- `test_point_without_payload_is_reported`
- `test_collection_without_recorded_model_is_rejected`
- `test_collection_without_keyword_vectors_is_rejected`
- `test_collection_with_keyword_vectors_without_idf_is_rejected`
- `test_collection_with_other_distance_is_rejected`
- `test_existing_collection_gets_its_book_index`
- `test_indexed_books_reports_a_complete_book`,
  `test_indexed_books_leaves_out_a_book_missing_chunks`,
  `test_indexed_books_leaves_out_a_book_removed_after_counting`: the
  completeness rule, pinned without a server.
- `test_connect_sends_documents_to_the_server`: `cloud_inference=True`.

**Integration tests** (marked `integration` and `qdrant`; skipped when
`QdrantClient(url).get_collections()` fails, except under CI, where they
fail; each test uses a fresh collection named `test_<uuid4 hex>` and deletes
it afterwards). `make test-qdrant` runs them, and so does the `qdrant-tests`
pre-push hook; CI starts a Qdrant service container for it, so the store's
guarantees are checked on every pull request:

- `test_replace_book_then_indexed_books`
- `test_replace_book_drops_old_chunks`
- `test_interrupted_book_is_not_reported_as_indexed` (points written with a
  `book_chunk_count` larger than the number written)
- `test_search_returns_chunk_with_its_location` (round trip equals the
  original `Chunk`, with and without a chapter and a section)
- `test_hybrid_search_finds_exact_keyword` (a chunk containing "Raft" ranks
  first for "Raft leader election", even with meaningless fake vectors)
- `test_book_filter_limits_results`
- `test_dense_search_ranks_the_closest_chunk_first`
- `test_search_of_empty_collection_returns_nothing`
- `test_remove_book`
- `test_ensure_collection_is_idempotent`
- `test_collection_with_other_dimension_is_rejected`
- `test_collection_for_another_embedding_model_is_rejected`
- `test_same_file_under_two_titles_keeps_both`
- `test_collection_missing_its_book_index_is_repaired`

## Left to the builder

- `upsert` in batches or `upload_points` for writing.
- Stub shape for the unit tests and test helper names.
- How `Chunk` is rebuilt from a payload (a small private function is
  expected). The payload key constants are `Final` literals read from
  TypedDicts, so the type checker rejects a key the payload does not declare.
- Docstring wording.

## Docs to sync in the same change

- Parent plan, Task 6: point to this spec and its plan; note
  `cloud_inference=True`, `book_chunk_count`, `CollectionMismatchError`, the
  `127.0.0.1` port binding and the added tests.
- `CONTEXT.md`: none; **Candidate** is already defined.
- `.env.example`: nothing new.
- Parent design: none. Stack and layering are unchanged.
