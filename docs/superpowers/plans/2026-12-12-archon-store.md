# Archon Library Store Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Store each book's chunks in Qdrant with dense and server-side BM25 vectors, replace or remove one book at a time, report which books are fully indexed, and return candidates by hybrid (RRF) or dense search.

**Architecture:** `library/store.py` is the qdrant-client wrapper. `LibraryStore` owns one collection with a `"dense"` vector and a `"bm25"` sparse vector (IDF), and a keyword index on `book_title`. Each point carries the chunk's location as a flat payload plus `fingerprint` and `book_chunk_count`, so `indexed_books` can leave out books whose last write was cut off. `search` rebuilds `Chunk`s from payloads into `Candidate`s. Qdrant runs in Docker Compose.

**Tech Stack:** Python 3.14, qdrant-client 1.20 (already declared), Qdrant server `v1.20.3` in Docker, pytest. No new dependencies.

**Spec:** `docs/superpowers/specs/2026-12-12-archon-store-design.md`. It narrows the parent plan's Task 6 (`docs/superpowers/plans/2026-12-11-archon-rag.md`). Read the spec and `CONTEXT.md` first.

## Global Constraints

- **Only `store.py` imports `qdrant_client`** (protected contract). It imports `chunks`, `locations` and `settings.SearchMode` from Archon, nothing else.
- **Interface:** exactly the spec's "Interface" block (`Candidate`, `LibraryStore` with `connect`, `ensure_collection`, `indexed_books`, `replace_book`, `remove_book`, `search`).
- **Client:** `QdrantClient(url=url, cloud_inference=True)`, so `models.Document(..., model="Qdrant/bm25")` is turned into BM25 on the server. `fastembed` is never added.
- **Names Qdrant sees:** vectors `"dense"` and `"bm25"`; BM25 model `"Qdrant/bm25"`; payload keys `book_title`, `page_start`, `page_end`, `printed_page_start`, `printed_page_end`, `chapter`, `section`, `heading_path`, `text`, `fingerprint`, `book_chunk_count`.
- **Point id:** `uuid5(NAMESPACE_URL, f"{fingerprint}:{index}")`, index = position of the chunk in the book.
- **Every write uses `wait=True`.** Batches of 64 points.
- **Connection errors are not caught.**
- **Tests never read `.env`** and never use real book text. Integration tests use `http://localhost:6333`, a fresh `test_<uuid4 hex>` collection each, deleted afterwards, and skip when Qdrant is down.
- **Python 3.14 syntax**, no `from __future__ import annotations`. Names from `CONTEXT.md`.
- **Clean code:** load the `clean-code` skill before writing `src/`.
- **Review before commit:** run the `clean-code-reviewer` agent on the uncommitted change, fix what holds up, then commit.
- **Gate:** `git add` new files first (prek checks tracked files only), then `make check` (coverage ≥ 80%) and `uv run lint-imports` with every contract KEPT; plus `uv run pytest -m integration --no-cov tests/library/test_store.py` with Qdrant up.
- **Branch:** `feat/store`, created from `main` before Task 1. The spec and this plan are uncommitted on it; Task 3 commits them.

## Review Focus

1. **An interrupted ingest reported as done:** a book with fewer points than its `book_chunk_count` must be missing from `indexed_books` (Task 1, `test_interrupted_book_is_not_reported_as_indexed`).
2. **Re-indexing a changed book leaving old chunks behind** when the new version has fewer chunks (Task 1, `test_replace_book_drops_old_chunks` writes 3 chunks, then 1).
3. **Book filter applied to only the fused query**, letting one prefetch fill with excluded books (Task 2, `test_hybrid_search_builds_rrf_query_with_book_filter` asserts the filter on both prefetches).
4. **Payload round trip losing data:** `None` chapter/section, printed page labels like `"xii"` must come back equal (Task 2, `test_search_returns_chunk_with_its_location` uses `section=None` and roman labels).
5. **Changing the embedding model with an old collection** must fail at `ensure_collection`, not at the first query (Task 1, `test_collection_with_other_dimension_is_rejected`).

---

## File Structure

```
src/archon/library/store.py        LibraryStore writes, CollectionMismatchError       (Task 1)
                                   Candidate, search                                  (Task 2)
tests/library/test_store.py        unit + integration tests                           (Tasks 1, 2)
docker-compose.yml                 qdrant service                                     (Task 1)
pyproject.toml                     qdrant-client protected contract                   (Task 1)
docs/…/plans/2026-12-11-archon-rag.md                                                 (Task 3)
```

Test helper (in `test_store.py`, used by both tasks): `make_chunks(book_title, texts) -> list[Chunk]`, building each `Chunk` directly with a `Location(book_title, page_start=i+1, page_end=i+1, printed_page_start=str(i+1), printed_page_end=str(i+1), chapter="1. Basics", section=None)` and `heading_path=location.heading_path()`. Fixture `store(fake_embedder)`: `LibraryStore.connect("http://localhost:6333", f"test_{uuid4().hex}", fake_embedder.dimension)`; `pytest.skip("Qdrant is not running …")` if a `get_collections()` probe raises; `ensure_collection()`; yield; delete the collection. Fixture-level helper `index(store, fake_embedder, title, texts, fingerprint="fp-<title>")` calls `replace_book` with `fake_embedder.embed_chunks([c.contextualized_text …])`.

---

### Task 1: Collection and writing books

**Files:**
- Create: `src/archon/library/store.py`, `tests/library/test_store.py`, `docker-compose.yml`
- Modify: `pyproject.toml` (contract after "Only the embedder imports sentence-transformers")

**Interfaces:**
- Consumes: `Chunk` (`chunks.py`), `Location` (`locations.py`), `fake_embedder` fixture.
- Produces: `class CollectionMismatchError(Exception)`; `LibraryStore.__init__(self, client, collection_name: str, dimension: int)`, `connect(cls, url, collection_name, dimension) -> LibraryStore`, `ensure_collection() -> None`, `indexed_books() -> dict[str, str]`, `replace_book(book_title, fingerprint, chunks, vectors) -> None`, `remove_book(book_title) -> None`.

- [ ] **Step 1: Compose and contract.** `docker-compose.yml`: service `qdrant`, image `qdrant/qdrant:v1.20.3`, ports `"127.0.0.1:6333:6333"`, volume `qdrant_storage:/qdrant/storage`, `restart: unless-stopped`; top-level `volumes: {qdrant_storage: {}}`. Contract in `pyproject.toml`:

```toml
[[tool.importlinter.contracts]]
name = "Only the store imports qdrant-client"
type = "protected"
protected_modules = ["qdrant_client"]
allowed_importers = ["archon.library.store"]
```

Run `docker compose up -d qdrant`. Expected: `curl -s localhost:6333/healthz` prints `healthz check passed`.

- [ ] **Step 2: Write the failing tests** in `tests/library/test_store.py`:

```python
# unit (client replaced; no server)
def test_connect_sends_documents_to_the_server(monkeypatch):
    # monkeypatch store.QdrantClient with a recorder -> called with url=..., cloud_inference=True
def test_replace_book_rejects_mismatched_vectors():
    # LibraryStore(MagicMock(), "c", 8).replace_book("B", "fp", 2 chunks, 1 vector) -> ValueError
def test_replace_book_rejects_a_book_without_chunks():
    # replace_book("B", "fp", [], []) -> ValueError, match="B"

# integration (store fixture)
def test_ensure_collection_is_idempotent(store):
    # store.ensure_collection() a second time does not raise; indexed_books() == {}
def test_collection_with_other_dimension_is_rejected(store):
    # LibraryStore.connect(url, store's collection name, 16).ensure_collection()
    #   -> CollectionMismatchError, match: collection name, "8", "16"
def test_replace_book_then_indexed_books(store, fake_embedder):
    # index "Book A" (2 texts, "fp-a") and "Book B" (1 text, "fp-b")
    # indexed_books() == {"Book A": "fp-a", "Book B": "fp-b"}
def test_replace_book_drops_old_chunks(store, fake_embedder):
    # index "Book A" with 3 texts "fp-1", then 1 text "fp-2"
    # indexed_books() == {"Book A": "fp-2"}; the collection holds exactly 1 point
    # (count via store's client in the test, or a dense search with limit 10 after Task 2)
def test_interrupted_book_is_not_reported_as_indexed(store, fake_embedder):
    # index "Book A" fully, then delete one of its points by id through the client
    # indexed_books() == {}
def test_remove_book(store, fake_embedder):
    # index "Book A" and "Book B"; remove_book("Book A"); indexed_books() == {"Book B": "fp-b"}
    # remove_book("Not There") does not raise
```

Tests reach the raw client only through the fixture's own `QdrantClient` (tests may import qdrant-client; the contract covers `archon` only).

- [ ] **Step 3: Run** `uv run pytest --no-cov tests/library/test_store.py -m "integration or not integration"`. Expected: FAIL (import error: `archon.library.store`).

- [ ] **Step 4: Implement** in `src/archon/library/store.py`, following the spec's "Connecting", "Collection", "Points", "Writing a book" and "Which books are indexed":
  - `ensure_collection`: `collection_exists` → compare `get_collection(...).config.params.vectors["dense"].size` with `dimension`, raise `CollectionMismatchError` (message names collection, both sizes, and says to set `ARCHON_COLLECTION_NAME` to a new name and re-ingest); else `create_collection` (dense `VectorParams(size, Distance.COSINE)`, sparse `{"bm25": SparseVectorParams(modifier=Modifier.IDF)}`) and `create_payload_index("book_title", KEYWORD)`.
  - `replace_book`: validate, `remove_book`, then points in batches of 64 via `upsert(..., wait=True)` or `upload_points(..., wait=True)`.
  - `indexed_books`: `facet(key="book_title", exact=True, limit=1000)`; per title, `scroll(limit=1, filter=title, with_payload=["fingerprint", "book_chunk_count"])`; keep only when the facet count equals `book_chunk_count`.
  - A module constant per Qdrant name in Global Constraints that appears more than once.

- [ ] **Step 5: Run** `uv run pytest --no-cov tests/library/test_store.py -m "integration or not integration"`. Expected: all Task 1 tests PASS. Then `git add` the new files, `make check` and `uv run lint-imports`. Expected: green, 6 contracts KEPT.

- [ ] **Step 6: Review and commit.** `clean-code-reviewer` on the uncommitted change; fix; then:

```bash
git add src/archon/library/store.py tests/library/test_store.py docker-compose.yml pyproject.toml
git commit -m "feat(library): Qdrant store writes books"
```

---

### Task 2: Search

**Files:**
- Modify: `src/archon/library/store.py`, `tests/library/test_store.py`

**Interfaces:**
- Consumes: Task 1's `LibraryStore`, `SearchMode` (`settings.py`, `Literal["hybrid", "dense"]`).
- Produces: `@dataclass(frozen=True) class Candidate: chunk: Chunk; score: float`; `search(self, question: str, question_vector: list[float], limit: int, mode: SearchMode, books: Sequence[str] | None = None) -> list[Candidate]`, best first.

- [ ] **Step 1: Write the failing tests:**

```python
# unit (client = MagicMock; query_points returns an object with .points == [])
def test_hybrid_search_builds_rrf_query_with_book_filter():
    # search("Raft", [0.1]*8, 5, "hybrid", books=["Book A"])
    # the one query_points call: 2 prefetches; using == {"dense", "bm25"};
    # the bm25 prefetch query == models.Document(text="Raft", model="Qdrant/bm25");
    # each prefetch limit == 5 and filter == Filter(must=[FieldCondition(key="book_title",
    #   match=MatchAny(any=["Book A"]))]); query == FusionQuery(fusion=Fusion.RRF); limit == 5
def test_empty_book_list_searches_all_books():
    # books=[] -> no prefetch carries a filter

# integration
def test_search_returns_chunk_with_its_location(store, fake_embedder):
    # one Chunk with Location(..., printed_page_start="xii", printed_page_end="xiv",
    #   chapter="Preface", section=None); replace_book; dense search with its own vector
    # [candidate] == results; candidate.chunk == the original Chunk
def test_hybrid_search_finds_exact_keyword(store, fake_embedder):
    # "Book A": texts "Raft elects a leader per term.", "B-trees keep keys sorted.",
    #   "Caches trade memory for speed."
    # search("Raft leader election", fake_embedder.embed_question(...), 3, "hybrid")
    # results[0].chunk.text starts with "Raft"
def test_book_filter_limits_results(store, fake_embedder):
    # index "Book A" and "Book B" (2 texts each); hybrid search books=["Book B"], limit 10
    # every result's chunk.location.book_title == "Book B"; len == 2
def test_dense_mode_works(store, fake_embedder):
    # index 3 texts; search with embed_question(text 2), mode "dense"
    # results[0].chunk.text == text 2 (fake vectors of equal text are equal)
def test_search_of_empty_collection_returns_nothing(store, fake_embedder):
    # search(...) == []
```

- [ ] **Step 2: Run** `uv run pytest --no-cov tests/library/test_store.py -m "integration or not integration"`. Expected: the new tests FAIL (`Candidate` / `search` missing); Task 1 tests still PASS.

- [ ] **Step 3: Implement** `Candidate` and `search` per the spec's "Searching": `query_points(..., with_payload=True, with_vectors=False)`; hybrid as tested; dense = `query=question_vector, using="dense", query_filter=<filter>, limit=limit`; rebuild `Chunk`/`Location` from each point's payload in one private function.

- [ ] **Step 4: Run** the same command. Expected: all PASS. Then `make check` and `uv run lint-imports`. Expected: green, `store.py` fully covered by unit + integration tests together (unit-only coverage may be lower; the 80% floor still holds).

- [ ] **Step 5: Review and commit.** `clean-code-reviewer`; fix; then:

```bash
git add src/archon/library/store.py tests/library/test_store.py
git commit -m "feat(library): hybrid and dense search over the store"
```

---

### Task 3: Docs

**Files:**
- Modify: `docs/superpowers/plans/2026-12-11-archon-rag.md` (Task 6)
- Add: the spec and this plan

- [ ] **Step 1:** In the parent plan's Task 6, add (as Task 5 does) "Done by `docs/superpowers/plans/2026-12-12-archon-store.md`, spec `docs/superpowers/specs/2026-12-12-archon-store-design.md`", and note: `cloud_inference=True`; `book_chunk_count` and complete-only `indexed_books`; `CollectionMismatchError`; port bound to `127.0.0.1`; `books=[]` means all books; the added tests. Update the contract table row for qdrant-client if it names the contract differently.

- [ ] **Step 2:** `make check`. Expected: green.

- [ ] **Step 3: Commit.**

```bash
git add docs/superpowers/specs/2026-12-12-archon-store-design.md docs/superpowers/plans/2026-12-12-archon-store.md docs/superpowers/plans/2026-12-11-archon-rag.md
git commit -m "docs: store spec and plan; sync parent plan"
```
