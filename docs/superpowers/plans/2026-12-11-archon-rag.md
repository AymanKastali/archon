# Archon RAG Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build Archon: ingest the owner's backend-engineering PDF books and answer questions in a Streamlit chat with long, cited, cross-book answers, plus evaluation and tracing.

**Architecture:** Two halves share Qdrant. *Library* (ingestion CLI): find books → fingerprint → Docling parse + HybridChunker → locate chunks → embed with bge-m3 → store dense + BM25 in Qdrant. *Answering*: a LangGraph graph `condense → retrieve → rerank → generate → assemble` streams stage and token events; FastAPI turns them into SSE; Streamlit renders them. Evaluation replays the golden set through the same graph under four pipeline variants.

**Tech Stack:** Python 3.14, uv, Docling, sentence-transformers (bge-m3, bge-reranker-v2-m3), Qdrant 1.20 (server-side BM25, RRF), LangChain-core + LangGraph, langchain-ollama (Qwen3.5-9B), FastAPI SSE, Streamlit, DeepEval, Langfuse, pytest, ruff, ty.

**Spec:** `docs/superpowers/specs/2026-12-11-archon-rag-design.md` — read it and `CONTEXT.md` before any task.

## Global Constraints

- Python 3.14 syntax only: PEP 695 generics and `type` aliases, no `from __future__ import annotations`.
- Names come from `CONTEXT.md` (Book, Library, Chunk, Location, Candidate, Source, Citation, Reference, Answer, Coverage, General-knowledge section, Golden set …). Avoid its "Avoid" column.
- References are built from chunk locations; the model only writes `[n]`.
- General-knowledge heading, exact text: `General knowledge — not from your books` (em dash). Never carries citations.
- LLM: `qwen3.5:9b` through `ChatOllama(reasoning=False)`; code depends on `BaseChatModel` only.
- Embedder `BAAI/bge-m3`, reranker `BAAI/bge-reranker-v2-m3`; device comes from settings, default `cpu`.
- One `Settings` class (pydantic-settings, `.env`); `.env.example` lists every key.
- Books under `data/books/` never reach git; tests generate tiny PDFs with fpdf2.
- Code architecture (spec, "Code architecture"): imports point down the layers; each outside library is imported only by its wrapper; wrappers take plain values, never `Settings`; only entry points call `get_settings()`; models are immutable and do no I/O. Each task adds the import contracts listed for it under "Import contracts".
- Gate after every task: `uv run ruff check . && uv run ruff format --check . && uv run ty check src/ && uv run pytest`.
- Add dependencies only with `uv add`.
- Work on a feature branch (superpowers:using-git-worktrees), not `main`.

## Review Focus

1. **Grouped or malformed citations** — the model writes `[1, 3]`, `[2][4]`, `[0]`, `[9]` with 6 sources: grouped forms expand, out-of-range numbers vanish from text and references (Task 10).
2. **Heading drift** — the model writes `## General Knowledge - not from your books` (hyphen, other case, other heading level): still recognized, and cited claims inside it are stripped; an answer with no valid citations and no heading is wrapped under the heading so general knowledge is never unmarked (Task 10).
3. **Empty library** — a question before any ingestion: the answer is the general-knowledge path with coverage *not covered*, no crash (Task 12).
4. **Ollama down or model not pulled** — `/ask` emits an `error` event with a readable message and the UI shows it instead of a stack trace (Task 14, Task 15).
5. **Book removed from `data/books/`** — re-ingestion deletes its chunks so it can no longer be cited (Task 8).

---

## File Structure

Grouped by layer (spec, "Code architecture"); imports point down.

```
src/archon/
  # Layer 4
  settings.py              Settings + get_settings()
  # Layer 3
  library/
    books.py               BookFile, find_books(), fingerprint
    locations.py           Location, OutlineEntry, read_outline(), locate()
    chunking.py            Chunk, chunk_book() (Docling wrapper)
    embedder.py            TextEmbedder (sentence-transformers wrapper, bge-m3)
    store.py               Candidate, LibraryStore (qdrant-client wrapper)
    ingestion.py           IngestionReport, ingest_library()
  # Layer 2
  answering/
    answer.py              GENERAL_KNOWLEDGE_HEADING, ChatTurn, Reference, Coverage, Answer
    sources.py             Source
    events.py              StageEvent, TokenEvent, FinalEvent, ErrorEvent
    reranker.py            Reranker (sentence-transformers wrapper, cross-encoder)
    chat_model.py          build_chat_model() (langchain-ollama wrapper)
    assembly.py            assemble_answer()
    prompts.py             condense + answer prompts
    services.py            AnsweringServices, build_answering_services()
    graph.py               AnsweringState, build_answering_graph(), stream_answer() (langgraph wrapper)
  tracing.py               tracing_callbacks() (langfuse wrapper)
  # Layer 1: entry points, the only callers of get_settings()
  ingest.py                main() for `archon-ingest`
  api.py                   FastAPI app: /ask (SSE), /books, /health
  ui.py                    Streamlit chat
  evaluation/
    golden_set.py          GoldenQuestion, ExpectedPassage, load/save
    retrieval_metrics.py   hit_rate_at_k, reciprocal_rank, ndcg_at_k
    draft.py               main() for `archon-draft-golden-set`
    run.py                 PipelineVariant, main() for `archon-eval`
tests/  mirrors src/archon/ ; tests/conftest.py holds fakes and PDF builders
docker-compose.yml, Dockerfile, .env.example, README.md
eval/golden_set.jsonl (owner-reviewed), eval/results.md (generated)
```

## Import contracts

Append each block to `pyproject.toml` in the task named. A contract that names a module that does not exist yet fails `lint-imports`, so none can be added early. `include_external_packages = true` and the top-level layers contract (with `(ingest)`) are already in place.

**Task 2** — layers inside `library/` (layers in parentheses are optional until their module exists):

```toml
[[tool.importlinter.contracts]]
name = "library: ingestion, store, chunking | embedder, locations, books"
type = "layers"
containers = ["archon.library"]
layers = ["(ingestion)", "(store)", "(chunking) | (embedder)", "(locations)", "(books)"]
```

**Tasks 4, 5, 6, 7, 11, 12, 13** — one protected contract per wrapped library, added by the task that creates its wrapper (Task 7 adds `archon.answering.reranker` to the sentence-transformers contract Task 5 created):

```toml
[[tool.importlinter.contracts]]
name = "Only chunking imports Docling"
type = "protected"
protected_modules = ["docling", "docling_core"]
allowed_importers = ["archon.library.chunking"]
```

| Task | `protected_modules` | `allowed_importers` |
|---|---|---|
| 4 | `docling`, `docling_core` | `archon.library.chunking` |
| 5 (7 extends) | `sentence_transformers` | `archon.library.embedder` (+ `archon.answering.reranker`) |
| 6 | `qdrant_client` | `archon.library.store` |
| 11 | `langchain_ollama` | `archon.answering.chat_model` |
| 12 | `langgraph` | `archon.answering.graph` |
| 13 | `langfuse` | `archon.tracing` |

**Task 7** — layers inside `answering/`:

```toml
[[tool.importlinter.contracts]]
name = "answering: graph, prompts | assembly | services, wrappers and events, models"
type = "layers"
containers = ["archon.answering"]
layers = [
    "(graph)",
    "(prompts) | (assembly) | (services)",
    "(reranker) | (chat_model) | (events)",
    "(answer) | (sources)",
]
```

**Task 15** — the UI reads the stream and nothing else (forbidden contracts also catch indirect imports, so `answer.py` must not import `chunking.py`):

```toml
[[tool.importlinter.contracts]]
name = "The UI imports only the answer and event models from answering"
type = "forbidden"
source_modules = ["archon.ui"]
forbidden_modules = [
    "archon.answering.graph", "archon.answering.services", "archon.answering.prompts",
    "archon.answering.assembly", "archon.answering.sources", "archon.answering.reranker",
    "archon.answering.chat_model", "archon.library.chunking", "archon.library.embedder",
    "archon.library.store", "archon.library.ingestion", "archon.tracing",
]
```

---

### Task 1: Settings and test scaffolding

**Files:**
- Create: `src/archon/settings.py`, `.env.example`, `tests/conftest.py`, `tests/test_settings.py`
- Modify: `pyproject.toml` (test group + pytest config + scripts), `CLAUDE.md` (Testing section)

**Interfaces:**
- Produces: `class Settings(BaseSettings)`; `get_settings() -> Settings` (`functools.cache`). Fields and defaults:

| Field | Env | Default |
|---|---|---|
| `books_dir: Path` | `ARCHON_BOOKS_DIR` | `data/books` |
| `qdrant_url: str` | `ARCHON_QDRANT_URL` | `http://localhost:6333` |
| `collection_name: str` | `ARCHON_COLLECTION_NAME` | `library` |
| `ollama_base_url: str` | `ARCHON_OLLAMA_BASE_URL` | `http://localhost:11434` |
| `chat_model: str` | `ARCHON_CHAT_MODEL` | `qwen3.5:9b` |
| `context_window_tokens: int` | `ARCHON_CONTEXT_WINDOW_TOKENS` | `16384` |
| `embedding_model: str` | `ARCHON_EMBEDDING_MODEL` | `BAAI/bge-m3` |
| `reranker_model: str` | `ARCHON_RERANKER_MODEL` | `BAAI/bge-reranker-v2-m3` |
| `model_device: str` | `ARCHON_MODEL_DEVICE` | `cpu` |
| `chunk_max_tokens: int` | `ARCHON_CHUNK_MAX_TOKENS` | `800` |
| `candidate_count: int` | `ARCHON_CANDIDATE_COUNT` | `50` |
| `source_count: int` | `ARCHON_SOURCE_COUNT` | `6` |
| `history_turns: int` | `ARCHON_HISTORY_TURNS` | `4` |
| `search_mode: SearchMode` (`type SearchMode = Literal["hybrid", "dense"]`) | `ARCHON_SEARCH_MODE` | `"hybrid"` |
| `rerank_enabled: bool` | `ARCHON_RERANK_ENABLED` | `True` |
| `judge_model: str` | `ARCHON_JUDGE_MODEL` | `qwen3.5:9b` |
| `api_url: str` | `ARCHON_API_URL` | `http://localhost:8000` |
| `langfuse_public_key: str \| None` | `LANGFUSE_PUBLIC_KEY` | `None` |
| `langfuse_secret_key: SecretStr \| None` | `LANGFUSE_SECRET_KEY` | `None` |
| `langfuse_host: str` | `LANGFUSE_HOST` | `http://localhost:3000` |

`context_window_tokens` exists because Ollama's default context (4096) truncates six 800-token sources plus a long answer.

- [ ] **Step 1: Commit the existing setup on a feature branch**

```bash
git switch -c feat/archon-rag
git add .gitignore .python-version CLAUDE.md CONTEXT.md README.md pyproject.toml uv.lock src data docs .claude/settings.json
git commit -m "chore: project setup, spec, plan and agent context"
```

- [ ] **Step 2: Add fpdf2 and configure pytest markers**

Run `uv add --group test fpdf2`. In `[tool.pytest]` set `addopts` to add `-m "not integration"` alongside the coverage flags. Add `[project.scripts]`: `archon-ingest = "archon.ingest:main"`, `archon-draft-golden-set = "archon.evaluation.draft:main"`, `archon-eval = "archon.evaluation.run:main"`. In `CLAUDE.md` Testing, add: integration tests run with `uv run pytest -m integration --no-cov` and skip when their service is down.

- [ ] **Step 3: Write the failing tests** (`tests/test_settings.py`)

```python
def test_defaults_match_spec(monkeypatch):
    for key in list(os.environ):
        if key.startswith(("ARCHON_", "LANGFUSE_")):
            monkeypatch.delenv(key)
    settings = Settings(_env_file=None)
    assert settings.chat_model == "qwen3.5:9b"
    assert settings.embedding_model == "BAAI/bge-m3"
    assert settings.reranker_model == "BAAI/bge-reranker-v2-m3"
    assert settings.model_device == "cpu"
    assert settings.search_mode == "hybrid"
    assert settings.rerank_enabled is True

def test_env_overrides(monkeypatch):
    monkeypatch.setenv("ARCHON_SEARCH_MODE", "dense")
    monkeypatch.setenv("ARCHON_RERANK_ENABLED", "false")
    settings = Settings(_env_file=None)
    assert settings.search_mode == "dense"
    assert settings.rerank_enabled is False

def test_env_example_documents_every_field():
    keys = {line.split("=")[0] for line in Path(".env.example").read_text().splitlines()
            if "=" in line and not line.startswith("#")}
    expected = {f.validation_alias or f"ARCHON_{name.upper()}"
                for name, f in Settings.model_fields.items()}
    assert keys == expected
```

- [ ] **Step 4: Run** `uv run pytest tests/test_settings.py -v` — Expected: FAIL (`archon.settings` missing).
- [ ] **Step 5: Implement `Settings` and `.env.example`** — `model_config = SettingsConfigDict(env_prefix="ARCHON_", env_file=".env", extra="ignore")`; Langfuse fields use `validation_alias`. `.env.example` lists every key with its default and a one-line comment.
- [ ] **Step 6: Run** the gate — Expected: all green.
- [ ] **Step 7: Commit** `feat: settings`.

---

### Task 2: Books and fingerprints

**Files:** Create `src/archon/library/__init__.py`, `src/archon/library/books.py`, `tests/library/test_books.py`; add PDF builder to `tests/conftest.py`; modify `pyproject.toml` (Import contracts: Task 2).

**Interfaces:**
- Produces: `@dataclass(frozen=True) class BookFile: title: str; path: Path; fingerprint: str`; `find_books(books_dir: Path) -> list[BookFile]` (sorted by title, `*.pdf` only, case-insensitive suffix); `fingerprint(path: Path) -> str` (SHA-256 hex, streamed in 1 MiB blocks).
- Book title = file stem with `_` and `-` replaced by spaces (the owner names files; PDF metadata titles are unreliable). Builder's call.
- Conftest produces: `make_pdf(path: Path, pages: list[str], outline: list[tuple[int, str, int]] = ()) -> Path` using fpdf2 (`outline` items are `(level, title, page_number)` written with `start_section`).

- [ ] **Step 1: Write failing tests:** `test_find_books_lists_only_pdfs_sorted_by_title` (a `.txt` and `Notes.PDF` in dir → titles `["Notes", "designing data intensive"]` from `designing_data-intensive.pdf` … assert exact list); `test_fingerprint_changes_when_content_changes`; `test_fingerprint_is_stable_for_same_content`; `test_missing_books_dir_returns_empty_list`.
- [ ] **Step 2: Run** — FAIL.
- [ ] **Step 3: Implement** `find_books`, `fingerprint`, `BookFile`.
- [ ] **Step 4: Run** gate — PASS.
- [ ] **Step 5: Commit** `feat(library): find books and fingerprint them`.

---

### Task 3: Locations

**Files:** Create `src/archon/library/locations.py`, `tests/library/test_locations.py`.

**Interfaces:**
- Produces:
  - `@dataclass(frozen=True) class Location: book_title: str; page_start: int; page_end: int; chapter: str | None = None; section: str | None = None` with `def label(self) -> str`.
  - `@dataclass(frozen=True) class OutlineEntry: level: int; title: str; page: int` (1-based page).
  - `read_outline(pdf_path: Path) -> list[OutlineEntry]` via `pypdfium2.PdfDocument(...).get_toc()`; empty list on PDFs without bookmarks.
  - `locate(book_title: str, pages: Sequence[int], headings: Sequence[str], outline: Sequence[OutlineEntry]) -> Location`.
- `locate` rule (spec "Chunk locations"): page range = min/max of `pages`. If `outline` is non-empty, chapter = last level-1 entry with `page <= page_start`, section = last level-2 entry with `page <= page_start` and at/after that chapter's page; else chapter = `headings[0]` if present, section = `headings[-1]` if `len(headings) > 1`; else both `None`.
- `label()` format: `"{book} — {chapter} › {section}, p. {n}"` / `"pp. {a}–{b}"`, omitting missing parts. Examples: `"DDIA — Replication › Leaders and Followers, pp. 151–153"`, `"DDIA, p. 7"`.

- [ ] **Step 1: Write failing tests:** `test_outline_wins_over_headings`, `test_section_resets_at_new_chapter` (a level-2 entry from chapter 1 is not reported in chapter 2), `test_headings_used_without_outline`, `test_pages_only_when_nothing_known`, `test_label_single_page`, `test_label_page_range_with_chapter_and_section` (exact strings above), `test_read_outline_from_generated_pdf` (make_pdf with two chapters and one section → three entries with the right pages), `test_read_outline_without_bookmarks_is_empty`.
- [ ] **Step 2: Run** — FAIL.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run** gate — PASS.
- [ ] **Step 5: Commit** `feat(library): chunk locations from outline, headings or pages`.

---

### Task 4: Chunking with Docling

**Files:** Create `src/archon/library/chunking.py`, `tests/library/test_chunking.py`; modify `pyproject.toml` (Import contracts: Docling).

**Interfaces:**
- Consumes: `BookFile`, `Location`, `OutlineEntry`, `read_outline`, `locate`.
- Produces: `@dataclass(frozen=True) class Chunk: text: str; heading_path: str; location: Location` with property `contextualized_text -> str` = `f"{heading_path}\n\n{text}"`; `chunk_book(book: BookFile, tokenizer_model: str, max_tokens: int) -> list[Chunk]`; and the pure helper `build_chunk(book_title: str, text: str, headings: Sequence[str], pages: Sequence[int], outline: Sequence[OutlineEntry]) -> Chunk`.
- `heading_path` = `" › ".join([book_title, chapter, section])` skipping missing parts (uses the *located* chapter/section, so outline titles appear when present).
- `chunk_book`: `DocumentConverter().convert(book.path).document`; `HybridChunker(tokenizer=HuggingFaceTokenizer.from_pretrained(model_name=tokenizer_model, max_tokens=max_tokens), merge_peers=True)` (callers pass `settings.embedding_model` and `settings.chunk_max_tokens`); for each chunk take `chunk.text`, `chunk.meta.headings or []`, pages from `item.prov[*].page_no` over `chunk.meta.doc_items`; skip chunks with blank text or no pages. Read the outline once per book.

- [ ] **Step 1: Write failing unit tests for `build_chunk`:** `test_heading_path_uses_outline_titles`, `test_heading_path_book_only_when_unknown` (`"DDIA"`), `test_contextualized_text_prefixes_heading_path`.
- [ ] **Step 2: Write integration test** `test_chunk_book_on_generated_pdf` (`@pytest.mark.integration`): 3-page PDF with outline → every chunk has `page_start >= 1`, chapter from outline, non-empty text.
- [ ] **Step 3: Run** unit tests — FAIL.
- [ ] **Step 4: Implement.**
- [ ] **Step 5: Run** gate, then `uv run pytest -m integration --no-cov tests/library/test_chunking.py` — PASS (first run downloads Docling models).
- [ ] **Step 6: Commit** `feat(library): structure-aware chunking with Docling`.

---

### Task 5: Embedder

**Files:** Create `src/archon/library/embedder.py`, `tests/library/test_embedder.py`; modify `pyproject.toml` (Import contracts: sentence-transformers).

**Interfaces:**
- Produces: `class TextEmbedder` with `__init__(self, model_name: str, device: str)`, `dimension: int` (property), `embed_chunks(self, texts: Sequence[str]) -> list[list[float]]`, `embed_question(self, text: str) -> list[float]`. Wraps `SentenceTransformer`, `normalize_embeddings=True`, batch size 16. No `Settings` import: callers pass the model name and device.
- Conftest produces `FakeEmbedder` (same methods, dimension 8, deterministic vectors from text hash) for later tasks.

- [ ] **Step 1: Write failing test** with `SentenceTransformer` monkeypatched to a stub: `test_embed_question_returns_normalized_vector_from_model` and `test_device_is_passed_to_model` (stub records `device="cpu"`). Integration test `test_bge_m3_dimension_is_1024`.
- [ ] **Step 2–4:** run FAIL → implement → gate PASS.
- [ ] **Step 5: Commit** `feat(library): bge-m3 text embedder`.

---

### Task 6: Library store (Qdrant)

**Files:** Create `src/archon/library/store.py`, `tests/library/test_store.py`, `docker-compose.yml` (Qdrant service only for now); modify `pyproject.toml` (Import contracts: qdrant-client).

**Interfaces:**
- Consumes: `Chunk`, `Location`, `SearchMode`.
- Produces:
  - `@dataclass(frozen=True) class Candidate: chunk: Chunk; score: float`.
  - `class LibraryStore` with `__init__(self, client: QdrantClient, collection_name: str, dimension: int)`, `@classmethod connect(cls, url: str, collection_name: str, dimension: int) -> LibraryStore` (builds the `QdrantClient`, so callers never import qdrant-client), and:
    - `ensure_collection() -> None` — dense vector `"dense"` (size `dimension`, cosine), sparse vector `"bm25"` with `modifier=models.Modifier.IDF`, keyword payload index on `book_title`.
    - `indexed_books() -> dict[str, str]` — book title → fingerprint.
    - `replace_book(book_title: str, fingerprint: str, chunks: Sequence[Chunk], vectors: Sequence[list[float]]) -> None` — delete points with that title, then upsert. Point id = `uuid5(NAMESPACE_URL, f"{fingerprint}:{index}")`; sparse vector = `models.Document(text=chunk.contextualized_text, model="Qdrant/bm25")`; payload = location fields + `heading_path`, `text`, `fingerprint`.
    - `remove_book(book_title: str) -> None`.
    - `search(question: str, question_vector: list[float], limit: int, mode: SearchMode, books: Sequence[str] | None = None) -> list[Candidate]` — `hybrid`: `query_points` with two `Prefetch` (dense, bm25 `Document(text=question, model="Qdrant/bm25")`, each `limit=limit`) and `FusionQuery(fusion=Fusion.RRF)`; `dense`: dense query only. `books` → `Filter(must=[FieldCondition(key="book_title", match=MatchAny(any=books))])`.
- Compose: service `qdrant`, image `qdrant/qdrant:v1.20.3`, port 6333, named volume `qdrant_storage`.

- [ ] **Step 1: Write integration tests** (skip when `QdrantClient(url).get_collections()` fails; use a throwaway collection name per test): `test_replace_book_then_indexed_books`, `test_replace_book_drops_old_chunks`, `test_hybrid_search_finds_exact_keyword` (a chunk containing "Raft" ranks first for "Raft leader election" even with fake vectors), `test_book_filter_limits_results`, `test_dense_mode_works`, `test_remove_book`.
- [ ] **Step 2: Write unit test** with a mocked `QdrantClient`: `test_hybrid_search_builds_rrf_query_with_book_filter` (asserts the `query_points` call has two prefetches, RRF fusion, and the filter).
- [ ] **Step 3: Run** — FAIL. **Step 4: Implement.** **Step 5:** `docker compose up -d qdrant`; gate + `uv run pytest -m integration --no-cov tests/library/test_store.py` — PASS.
- [ ] **Step 6: Commit** `feat(library): Qdrant store with hybrid search`.

---

### Task 7: Reranker

**Files:** Create `src/archon/answering/__init__.py`, `src/archon/answering/reranker.py`, `tests/answering/test_reranker.py`; modify `pyproject.toml` (Import contracts: Task 7 layers; add `archon.answering.reranker` to the sentence-transformers contract).

**Interfaces:**
- Consumes: `Candidate`.
- Produces: `class Reranker` with `__init__(self, model_name: str, device: str)`, `rerank(self, question: str, candidates: Sequence[Candidate], keep: int) -> list[Candidate]` — `CrossEncoder.rank(question, [c.chunk.contextualized_text …], top_k=keep)`, returns candidates in new order with the cross-encoder score. Conftest: `FakeReranker` (reverses order, keeps `keep`).

- [ ] **Steps:** failing tests with a stub `CrossEncoder` (`test_rerank_orders_by_cross_encoder_score_and_keeps_n`, `test_rerank_empty_candidates_returns_empty` — must not call the model); FAIL → implement → gate PASS → commit `feat(answering): cross-encoder reranker`.

---

### Task 8: Ingestion command

**Files:** Create `src/archon/library/ingestion.py`, `src/archon/ingest.py`, `tests/library/test_ingestion.py`, `tests/test_ingest.py`.

**Interfaces:**
- Consumes: `find_books`, `chunk_book`, `TextEmbedder`, `LibraryStore`.
- Produces: `@dataclass class IngestionReport: added: list[str]; replaced: list[str]; skipped: list[str]; removed: list[str]; empty: list[str]`; `ingest_library(books: Sequence[BookFile], store: LibraryStore, embedder: TextEmbedder, chunk: Callable[[BookFile], list[Chunk]]) -> IngestionReport` in `library/ingestion.py`; `main() -> None` in the entry point `ingest.py` (layer 1): `get_settings()`, `find_books(settings.books_dir)`, `TextEmbedder(settings.embedding_model, settings.model_device)`, `LibraryStore.connect(settings.qdrant_url, settings.collection_name, embedder.dimension)`, `ensure_collection()`, `ingest_library(..., chunk=partial(chunk_book, tokenizer_model=settings.embedding_model, max_tokens=settings.chunk_max_tokens))`, then prints the report.
- Rules: unchanged fingerprint → skipped; new title → added; changed fingerprint → replaced; indexed title not on disk → `remove_book` and reported removed; zero chunks (e.g. scanned PDF) → reported empty, nothing stored.

- [ ] **Steps:** failing tests with `FakeEmbedder`, an in-memory fake store and a fake `chunk` callable: `test_new_book_is_added`, `test_unchanged_book_is_skipped_without_chunking`, `test_changed_book_is_replaced`, `test_deleted_book_is_removed` (Review Focus 5), `test_book_without_text_is_reported_empty`, and in `tests/test_ingest.py` `test_main_prints_report` (parts monkeypatched); FAIL → implement → gate PASS → manual check: put one real book in `data/books/`, run `uv run archon-ingest` twice, second run reports it skipped → commit `feat(library): idempotent ingestion command`.

---

### Task 9: Answer model

**Files:** Create `src/archon/answering/answer.py`, `src/archon/answering/sources.py`, `tests/answering/test_answer.py`.

**Interfaces:**
- Produces (Pydantic, frozen):
  - `sources.py`: `class Source(BaseModel): number: int; chunk: Chunk` (`Chunk`/`Location` are dataclasses; use `ConfigDict(arbitrary_types_allowed=True)` or Pydantic dataclass support). Kept out of `answer.py` so the UI, which imports `answer.py`, never pulls in Docling through `chunking.py`.
  - `answer.py`: `GENERAL_KNOWLEDGE_HEADING = "General knowledge — not from your books"` (shared by prompts and assembly, which may not import each other); `class ChatTurn(BaseModel): role: Literal["user", "assistant"]; content: str`;
  - `class Reference(BaseModel): number: int; location: Location; label: str`.
  - `class Coverage(StrEnum): COVERED = "covered"; PARTIALLY_COVERED = "partially covered"; NOT_COVERED = "not covered"`.
  - `class Answer(BaseModel): text: str; references: list[Reference]; coverage: Coverage`.
- `Answer.model_dump_json()` must round-trip (it travels in the SSE `final` event).

- [ ] **Steps:** failing test `test_answer_round_trips_through_json`; FAIL → implement → gate PASS → commit `feat(answering): answer model`.

---

### Task 10: Answer assembly (citations, references, coverage)

**Files:** Create `src/archon/answering/assembly.py`, `tests/answering/test_assembly.py`.

**Interfaces:**
- Consumes: `Source`, `Reference`, `Coverage`, `Answer`, `GENERAL_KNOWLEDGE_HEADING`.
- Produces: `assemble_answer(text: str, sources: Sequence[Source]) -> Answer`.
- Algorithm (the tests pin it):
  1. Find the general-knowledge heading line: a Markdown heading (`#`–`####`) or bold line whose text, lowercased with `—`/`–`/`-` normalized, equals the heading. Split into *book part* and *general part*.
  2. Citations match `\[(\d+(?:\s*,\s*\d+)*)\]`. In the book part, rewrite each match keeping only valid numbers (`1..len(sources)`) as separate markers (`[1, 3]` → `[1][3]`); remove the match if none remain. In the general part, remove all citation matches.
  3. Normalize the heading line to `## General knowledge — not from your books`.
  4. If the book part has no valid citation and there is no heading, the whole text becomes the general part under the heading (anti-goal: unmarked general knowledge).
  5. References: one per distinct cited number, ascending, from `sources[n-1].chunk.location`.
  6. Coverage: citations and no general part → covered; both → partially covered; general part only → not covered.

- [ ] **Step 1: Write failing tests:** `test_cited_answer_is_covered_with_references_in_order`, `test_grouped_citations_are_split` (`[1, 3]` → `[1][3]`), `test_out_of_range_citations_are_dropped` (`[0]`, `[9]` with 6 sources), `test_citations_inside_general_section_are_stripped`, `test_partial_coverage`, `test_general_only_is_not_covered`, `test_heading_variants_are_recognized` (parametrize: `## General Knowledge - not from your books`, `**General knowledge – not from your books**`, `### general knowledge — not from your books`), `test_uncited_unlabeled_text_is_wrapped_as_general_knowledge`, `test_reference_label_comes_from_location`.
- [ ] **Step 2–4:** FAIL → implement → gate PASS.
- [ ] **Step 5: Commit** `feat(answering): assemble answers with citations, references and coverage`.

---

### Task 11: Prompts and chat model

**Files:** Modify `pyproject.toml` (Import contracts: langchain-ollama); create `src/archon/answering/prompts.py`, `src/archon/answering/chat_model.py`, `tests/answering/test_prompts.py`, `tests/answering/test_chat_model.py`.

**Interfaces:**
- Produces:
  - `condense_messages(question: str, history: Sequence[ChatTurn]) -> list[BaseMessage]` (`ChatTurn` from `answer.py`).
  - `answer_messages(question: str, sources: Sequence[Source]) -> list[BaseMessage]` — system message carries the rules; sources rendered as `[n] {heading_path}\n{text}` blocks.
  - `build_chat_model(model_name: str, base_url: str, context_window_tokens: int) -> BaseChatModel` → `ChatOllama(model=model_name, base_url=base_url, reasoning=False, num_ctx=context_window_tokens, temperature=0.2)`.
- The answer system prompt must state: answer as a long, structured Markdown synthesis across sources; cite `[n]` after every claim taken from source *n*; never write book titles, chapters or page numbers; if the sources do not cover all or part of the question, say so and add a final section headed exactly `## General knowledge — not from your books` without citations; when no sources are given, write only that section. Wording otherwise left to the builder.

- [ ] **Steps:** failing tests `test_answer_prompt_numbers_sources_and_names_heading`, `test_answer_prompt_with_no_sources_requests_general_section_only`, `test_condense_prompt_includes_history_turns`, `test_chat_model_has_reasoning_off_and_context_window`; FAIL → implement → gate PASS → commit `feat(answering): prompts and chat model`.

---

### Task 12: Answering graph with streaming events

**Files:** Create `src/archon/answering/events.py`, `src/archon/answering/services.py`, `src/archon/answering/graph.py`, `tests/answering/test_services.py`, `tests/answering/test_graph.py`; modify `pyproject.toml` (Import contracts: langgraph).

**Interfaces:**
- Consumes: `LibraryStore.search`, `TextEmbedder.embed_question`, `Reranker.rerank`, `BaseChatModel`, prompts, `assemble_answer`, `Settings`.
- Produces:
  - `events.py`: `type Stage = Literal["condensing", "searching", "reranking", "writing"]`; Pydantic `StageEvent(stage)`, `TokenEvent(text)`, `FinalEvent(answer: Answer)`, `ErrorEvent(message)`; `type AnswerEvent = StageEvent | TokenEvent | FinalEvent | ErrorEvent`.
  - `services.py`: `@dataclass(frozen=True) class AnsweringServices: store: LibraryStore; embedder: TextEmbedder; reranker: Reranker; chat_model: BaseChatModel; settings: Settings`; `build_answering_services(settings: Settings) -> AnsweringServices` — the one place that builds the parts: `TextEmbedder(settings.embedding_model, settings.model_device)`, `LibraryStore.connect(settings.qdrant_url, settings.collection_name, embedder.dimension)`, `Reranker(settings.reranker_model, settings.model_device)`, `build_chat_model(settings.chat_model, settings.ollama_base_url, settings.context_window_tokens)`.
  - `graph.py`: `class AnsweringState(TypedDict)` (question, history, books, standalone_question, candidates, sources, answer_text, answer); `build_answering_graph(services: AnsweringServices) -> CompiledStateGraph`; `async def stream_answer(graph, question: str, history: Sequence[ChatTurn], books: Sequence[str] | None, callbacks: Sequence[BaseCallbackHandler] = ()) -> AsyncIterator[AnswerEvent]`.
- Nodes: `condense` (skipped — standalone = question — when history is empty; otherwise one LLM call over the last `history_turns` turns), `retrieve` (`candidate_count`, `search_mode`), `rerank` (if `rerank_enabled` keep `source_count` via reranker, else first `source_count` candidates; number sources from 1), `generate` (`chat_model.astream`, each chunk written as `TokenEvent` through `get_stream_writer()`), `assemble`. Each node first writes its `StageEvent` (assemble writes none). `stream_answer` runs `graph.astream(..., stream_mode=["custom", "values"], config={"callbacks": [...]})`, yields custom events as they arrive and a `FinalEvent` from the last state's `answer`.

- [ ] **Step 1: Write failing tests** with fakes (`GenericFakeChatModel` from `langchain_core.language_models.fake_chat_models`, `FakeEmbedder`, `FakeReranker`, a fake store returning fixed candidates): `test_events_arrive_in_stage_order` (`searching, reranking, writing`, tokens, final — no `condensing` without history), `test_follow_up_is_condensed_first`, `test_tokens_concatenate_to_final_text`, `test_rerank_disabled_keeps_fusion_order`, `test_empty_library_yields_not_covered_answer` (store returns `[]`; Review Focus 3), `test_book_filter_reaches_store`; in `test_services.py`, `test_build_answering_services_passes_settings_to_each_part` (the four constructors monkeypatched to record their arguments).
- [ ] **Step 2–4:** FAIL → implement → gate PASS.
- [ ] **Step 5: Commit** `feat(answering): LangGraph answering pipeline with streamed events`.

---

### Task 13: Tracing with Langfuse

**Files:** Create `src/archon/tracing.py`, `tests/test_tracing.py`; modify `docker-compose.yml`, `pyproject.toml` (Import contracts: langfuse).

**Interfaces:**
- Produces: `tracing_callbacks(public_key: str | None, secret_key: SecretStr | None, host: str) -> list[BaseCallbackHandler]` (a wrapper, so plain values; entry points pass the `langfuse_*` settings) — `[]` when keys are unset; otherwise initialise `Langfuse(public_key, secret_key, host)` once and return `[langfuse.langchain.CallbackHandler()]`. LangGraph node names (`condense`, `retrieve`, `rerank`, `generate`) become the span names.
- Compose: add the Langfuse v3 stack from the official `docker-compose.yml` (github.com/langfuse/langfuse, main branch) — `langfuse-web`, `langfuse-worker`, `postgres`, `clickhouse`, `redis`, `minio` — keeping only services the official file marks required, ports bound to `127.0.0.1`, `LANGFUSE_INIT_*` variables so a project and keys exist on first start (values from `.env`). Add those `LANGFUSE_INIT_*` keys to `.env.example`; extend the Task 1 test's expected key set to allow compose-only keys under a `# compose` comment block.

- [ ] **Steps:** failing tests `test_no_keys_means_no_callbacks`, `test_keys_produce_langfuse_handler` (Langfuse client monkeypatched); FAIL → implement → gate PASS → manual check: `docker compose up -d`, ask one question via a scratch script calling `stream_answer` with callbacks, see one trace with four spans at `http://localhost:3000` → commit `feat: Langfuse tracing`.

---

### Task 14: FastAPI service

**Files:** Create `src/archon/api.py`, `tests/test_api.py`.

**Interfaces:**
- Consumes: `build_answering_services`, `build_answering_graph`, `stream_answer`, `tracing_callbacks`, `LibraryStore.indexed_books`.
- Produces: `create_app(services: AnsweringServices | None = None) -> FastAPI` (when `None`, a lifespan calls `build_answering_services(get_settings())`); module-level `app = create_app()` built lazily so importing does not load models; routes:
  - `POST /ask` body `class AskRequest(BaseModel): question: str (min_length=1); history: list[ChatTurn] = []; books: list[str] | None = None` → `EventSourceResponse`; each event's SSE `event` name is `stage` / `token` / `final` / `error` and `data` is the event's JSON.
  - `GET /books` → `list[str]` of indexed book titles.
  - `GET /health` → `{"status": "ok"}`.
- Errors during streaming (connection refused, Ollama 404 model not found) become one `ErrorEvent` with a sentence naming the cause (`"Ollama is not reachable at …"`, `"Model qwen3.5:9b is not pulled; run: ollama pull qwen3.5:9b"`), then the stream ends.

- [ ] **Steps:** failing tests with `TestClient` and fake services: `test_ask_streams_stage_token_final_events`, `test_ask_rejects_empty_question` (422), `test_books_lists_indexed_titles`, `test_ollama_down_yields_error_event` (fake chat model raising `httpx.ConnectError`; Review Focus 4); FAIL → implement → gate PASS → commit `feat: FastAPI /ask with server-sent events`.

---

### Task 15: Streamlit chat

**Files:** Create `src/archon/ui.py`, `tests/test_ui.py`; modify `pyproject.toml` (Import contracts: Task 15).

**Interfaces:**
- Consumes: `/ask`, `/books`, `Answer`, `ChatTurn`, event models, `Settings.api_url`. Imports from `answering/` only `answer.py` and `events.py`.
- Produces: `read_answer_events(lines: Iterable[str]) -> Iterator[AnswerEvent]` (pure SSE parser over `event:`/`data:` lines; testable) and the Streamlit script.
- UI: sidebar multiselect of books (all by default; filter sent only when narrowed); `st.chat_message` history kept in `st.session_state`; while streaming, an `st.status` shows the current stage and a placeholder grows with tokens; on `final`, render the answer text, then a "References" list (`[n] label`), and a coverage badge (*covered* / *partially covered* / *not covered*); on `error`, `st.error(message)`. History sent to the API is the last `history_turns` turns.

- [ ] **Steps:** failing tests `test_read_answer_events_parses_all_event_types`, `test_read_answer_events_ignores_keepalive_comments`, and an `AppTest` test `test_error_event_is_shown` (API mocked with `respx` or monkeypatched `httpx.stream`; add `respx` to the test group only if used); FAIL → implement → gate PASS → manual check: `uv run fastapi run src/archon/api.py` + `uv run streamlit run src/archon/ui.py`, ask a real question, see streaming text, references, coverage → commit `feat: Streamlit chat`.

---

### Task 16: Retrieval metrics and golden set

**Files:** Create `src/archon/evaluation/__init__.py`, `golden_set.py`, `retrieval_metrics.py`, `tests/evaluation/test_retrieval_metrics.py`, `tests/evaluation/test_golden_set.py`.

**Interfaces:**
- Produces:
  - `class ExpectedPassage(BaseModel): book_title: str; page_start: int; page_end: int` with `matches(location: Location) -> bool` (same book and overlapping pages).
  - `class GoldenQuestion(BaseModel): question: str; expected_answer: str; expected_passages: list[ExpectedPassage]; covered: bool`.
  - `load_golden_set(path: Path) -> list[GoldenQuestion]` / `save_golden_set(path: Path, questions: Sequence[GoldenQuestion]) -> None` (JSONL).
  - `type Relevance = Sequence[bool]` (relevance of each retrieved item, in rank order); `hit_rate_at_k(relevance, k) -> float`, `reciprocal_rank(relevance) -> float`, `ndcg_at_k(relevance, k, relevant_count: int) -> float` (binary gains, log2 discount, ideal = `min(relevant_count, k)` ones).
- Matching by book + page overlap (not chunk ids) keeps the golden set valid after re-chunking. Builder's call.

- [ ] **Steps:** failing tests with hand-computed values: `test_hit_rate`, `test_reciprocal_rank_second_position_is_half`, `test_reciprocal_rank_no_hit_is_zero`, `test_ndcg_perfect_ranking_is_one`, `test_ndcg_known_value` (`[False, True, True]`, k=3, relevant_count=2 → `(1/log2(3) + 1/log2(4)) / (1 + 1/log2(3))`), `test_passage_matches_overlapping_pages_same_book_only`, `test_golden_set_round_trip`; FAIL → implement → gate PASS → commit `feat(evaluation): golden set and retrieval metrics`.

---

### Task 17: Drafting the golden set

**Files:** Create `src/archon/evaluation/draft.py`, `tests/evaluation/test_draft.py`, `eval/README.md`.

**Interfaces:**
- Consumes: `LibraryStore` (scroll stored chunks), `GoldenQuestion`, DeepEval `Synthesizer`, `OllamaModel`.
- Produces: `sample_chunks(store: LibraryStore, per_book: int, seed: int) -> list[Chunk]` (add `LibraryStore.all_chunks() -> list[Chunk]` via `scroll`); `golden_from_draft(chunk: Chunk, question: str, expected_answer: str) -> GoldenQuestion` (expected passage = the chunk's location, `covered=True`); `main()` writes `eval/golden_set.draft.jsonl` with ~25 drafted questions (5 per book, capped) using `Synthesizer(model=OllamaModel(model=settings.judge_model, base_url=settings.ollama_base_url)).generate_goldens_from_contexts(contexts=[[c.contextualized_text] for c in chunks])`.
- `eval/README.md` tells the owner: review every draft, fix questions and expected passages, add ~5 uncovered questions with `covered: false` and no passages, save as `eval/golden_set.jsonl`. The eval refuses to run on the draft file.

- [ ] **Steps:** failing tests `test_sample_chunks_spreads_across_books_and_is_seeded`, `test_golden_from_draft_points_at_chunk_location`; FAIL → implement → gate PASS → commit `feat(evaluation): draft golden-set questions from the library`.
- [ ] **Owner step (not automated):** run `uv run archon-draft-golden-set`, review, save `eval/golden_set.jsonl`, commit it.

---

### Task 18: Evaluation run with ablations

**Files:** Create `src/archon/evaluation/run.py`, `tests/evaluation/test_run.py`.

**Interfaces:**
- Consumes: `build_answering_services`, `build_answering_graph`, `stream_answer`, `GoldenQuestion`, metrics, DeepEval metrics.
- Produces:
  - `@dataclass(frozen=True) class PipelineVariant: name: str; search_mode: SearchMode; rerank_enabled: bool` with `apply(self, services: AnsweringServices) -> AnsweringServices` → `dataclasses.replace(services, settings=services.settings.model_copy(update={"search_mode": …, "rerank_enabled": …}))`; `VARIANTS = (hybrid+rerank "full pipeline", hybrid "no rerank", dense+rerank "dense + rerank", dense "dense only")`. Ablations are settings changes: `main()` calls `build_answering_services(get_settings())` once, so models load once.
  - `score_retrieval(questions: Sequence[GoldenQuestion], sources_by_question: Sequence[Sequence[Source]], k: int) -> RetrievalScores` (mean hit rate@k, MRR, nDCG@k over covered questions only).
  - `abstention_accuracy(questions, answers: Sequence[Answer]) -> float` — share of `covered=False` questions answered *not covered*.
  - `render_results(retrieval: Mapping[str, RetrievalScores], answer_scores: Mapping[str, float], abstention: float) -> str` — Markdown tables for the README.
  - `main()`: retrieval metrics for all four variants (retrieve + rerank only, no generation); full answers, the four DeepEval answer metrics (`FaithfulnessMetric`, `AnswerRelevancyMetric`, `ContextualPrecisionMetric`, `ContextualRecallMetric`, judge `OllamaModel`) and abstention for the full pipeline only; writes `eval/results.md` with run date and model names, and a line stating that a 9B judge is weak and scores are indicative.
- Answer metrics run only on the full pipeline to keep a run under an hour on this laptop. Builder's call.

- [ ] **Steps:** failing tests `test_score_retrieval_ignores_uncovered_questions`, `test_abstention_accuracy`, `test_render_results_has_one_row_per_variant`, `test_variant_changes_only_settings` (same store, embedder, reranker and chat model objects); FAIL → implement → gate PASS → manual run `uv run archon-eval` once the golden set exists → commit `feat(evaluation): eval run with pipeline ablations`.

---

### Task 19: Containers and README

**Files:** Create `Dockerfile`, `.dockerignore`; modify `docker-compose.yml`, `README.md`.

**Interfaces:**
- Dockerfile: `python:3.14-slim` + uv (`COPY --from=ghcr.io/astral-sh/uv`), `uv sync --frozen --no-dev`, one image used by two services.
- Compose adds `api` (`fastapi run src/archon/api.py --port 8000`) and `ui` (`streamlit run src/archon/ui.py --server.port 8501`, `ARCHON_API_URL=http://api:8000`); `api` gets `ARCHON_QDRANT_URL=http://qdrant:6333`, `ARCHON_OLLAMA_BASE_URL=http://host.docker.internal:11434` with `extra_hosts: ["host.docker.internal:host-gateway"]`, a volume for the Hugging Face cache, and `data/books` mounted read-only.
- README: what Archon is; architecture diagram (Mermaid: ingestion and answering flows); stack table with one-line "why" per tool; quick start (`ollama pull qwen3.5:9b`, `cp .env.example .env`, `docker compose up -d`, `uv run archon-ingest`, open `http://localhost:8501`); evaluation section embedding `eval/results.md`; design notes (references from locations, general-knowledge section, GPU budget); link to the spec.

- [ ] **Steps:** `docker compose build` succeeds; `docker compose up -d` → `curl localhost:8000/health` returns `{"status":"ok"}` and the UI answers a question end to end; gate PASS → commit `chore: containers and README`.
- [ ] **Final:** run superpowers:verification-before-completion, then superpowers:finishing-a-development-branch.
