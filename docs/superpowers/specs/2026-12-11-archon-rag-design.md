# Archon: backend-engineering RAG assistant — design

Date: 2026-12-11 · Status: approved by owner, pending implementation plan

## Intent

Archon answers backend-engineering questions (system design, distributed
systems, clean code, related topics) from a small library of reference books the
owner supplies as PDFs. It is the owner's study and reference tool first, and a
portfolio piece second: it must demonstrate a complete, current (late-2026) RAG
pipeline built with the tools most production RAG systems use, written as clean,
readable code, without over-engineering.

## Goals

- Ask a question in a Streamlit chat; receive a **long, synthesized answer** that
  combines ideas across several books, with **numbered inline citations** and a
  **reference list at the bottom** (book, chapter, section, page range) so the
  owner can verify each claim.
- Chats are saved: the sidebar lists past chats to reopen, rename or delete,
  and follow-ups use the chat's earlier exchanges (chat UI spec:
  `docs/superpowers/specs/2026-12-13-archon-chat-ui-design.md`).
- Every RAG stage is present, real, and measurable: structure-aware parsing,
  chunking, dense + keyword (hybrid) retrieval, fusion, reranking, grounded
  generation, evaluation, tracing.
- Runs fully locally and free on the owner's laptop; containerized from day one
  so it can be hosted later.
- Evaluation produces hard numbers suitable for the README.

## Non-goals (v1)

- Agents, tool calling, web search, multi-step research loops.
- HyDE, multi-query expansion, semantic caching, guardrail frameworks
  (NeMo/Guardrails AI), parent-child retrieval, late chunking, LLM-written
  contextual chunk summaries. Each may be added later **only if** the eval set
  shows a gap it would close.
- User accounts, multi-tenancy, uploading books through the UI.
- OCR of scanned PDFs (books are expected to be text PDFs).

## Anti-goals (failure even if it works)

- **Invented references.** The model never writes book/chapter/page itself; the
  app builds references from retrieved chunk metadata.
- Framework magic hiding the pipeline: each stage must be a small, named,
  readable unit a reviewer can follow.
- Unmarked general knowledge presented as if it came from the books.
- Over-engineering beyond what the list above calls for.

## Constraints

- Python **3.14**, latest stable packages; tooling uv, ruff, ty, pytest,
  pydantic-settings.
- Hardware: RTX 4070 laptop, **8 GB VRAM**, 30 GB RAM, 16 cores, Docker.
- Fewer than 10 PDF books, supplied by the owner; **never committed to git**
  (copyright). They live in `data/books/` (git-ignored).
- Free, local LLM. Code talks to it through a provider-neutral chat-model
  interface so hosting can later swap to vLLM or a cloud API.
- **Latency:** about 1–2 minutes per answer is acceptable, with text streaming
  once reranking finishes. Quality wins over speed within that budget.
- **Language:** books and questions are English only.

## Stack (decided)

Chosen for industry adoption (PyPI downloads, GitHub stars, 2025–26 surveys,
checked 2026-12-11) balanced against fit.

| Stage | Choice |
|---|---|
| PDF parsing | **Docling** (headings, tables, code blocks, page provenance) |
| Chunking | Docling **HybridChunker**, ~400–800 tokens measured with the embedder's tokenizer, heading path `Book › Chapter › Section` prepended to every chunk |
| Embeddings | **bge-m3** via sentence-transformers |
| Vector store | **Qdrant** (Docker): dense vectors + server-side **BM25** sparse vectors, **RRF** fusion, payload filters by book |
| Reranker | **bge-reranker-v2-m3** via sentence-transformers CrossEncoder |
| LLM | **Qwen3.5-9B** (`qwen3.5:9b`, Q4) on **Ollama**, thinking mode **off** |
| Orchestration | **LangChain-core** components + a small **LangGraph** graph |
| Answer format | Streamed Markdown with `[n]` citations, post-processed into a Pydantic `Answer` (see "Streaming and coverage") |
| API | **FastAPI** `/ask`, Server-Sent Events; `/chats` |
| Chat storage | **SQLite** (standard-library `sqlite3`), one file owned by the API |
| UI | **Streamlit** chat (`st.chat_message`, streaming, saved chats in the sidebar) |
| Evaluation | **DeepEval** (faithfulness, answer relevancy, contextual precision/recall) with Ollama as judge, plus retrieval metrics hit-rate@k, MRR, nDCG@k |
| Tracing | **Langfuse**, self-hosted via Docker Compose, LangChain callback |
| Logging | **structlog**, Rich tracebacks; console or JSON lines on standard error |
| Tooling | uv, ruff, ty, pytest, pydantic-settings, Docker Compose |

## How it works

### Ingestion (CLI command, run once and whenever books change)

1. Read every PDF in `data/books/`.
2. Skip any book whose content fingerprint (SHA-256 of the file) is already
   indexed; re-index a changed book by replacing its chunks.
   Remove every stored book whose file is gone from the folder, complete or
   left incomplete by an interrupted run; an incomplete book whose file is
   still there is read again.
3. Docling parses the book into a structured document.
4. HybridChunker splits it along the book's own structure; each chunk keeps
   `book_title, chapter, section, page_start, page_end` and its heading path.
5. Each chunk is embedded with bge-m3 (dense) and stored in Qdrant with a BM25
   sparse vector of the same contextualized text, plus the metadata payload.

The run ends with a per-book report (added, replaced, skipped, removed, and
each book not added with its reason) and an exit status that says whether
every book was accepted. A book that cannot be read is reported, not fatal.

### Answering a question (LangGraph)

1. **Condense**: if there is chat history, rewrite the follow-up into a
   standalone question (one LLM call). Last N turns of history are kept;
   past answers are cut to their opening before they go to condense.
2. **Retrieve**: Qdrant hybrid query (dense + BM25 prefetch, RRF fusion),
   ~20 candidates, optionally filtered to books the user selected in the UI.
   Twenty, not more: the reranker reads each in 1–2 s on CPU (measured), so
   this keeps an answer inside the latency budget. The evaluation measures
   what a larger count would gain.
3. **Rerank**: bge-reranker-v2-m3 keeps the top 5–8.
4. **Generate**: Qwen3.5-9B receives numbered sources and writes Markdown,
   citing `[n]` after each claim drawn from source *n*.
5. **Assemble**: the app drops any citation number that was not among the
   provided sources and builds the reference list from chunk locations.
6. **Coverage**: whatever part of the question the sources do not cover —
   all of it or only some of it — the answer says so plainly and handles it in a
   final section headed exactly **"General knowledge — not from your books"**,
   which carries no citations.

### Streaming and coverage

One LLM call per answer, streamed as plain Markdown (no JSON), so the owner sees
text as it is written. Structured output is not used for the answer because it
cannot stream readable text and the coverage verdict is only known at the end.

`/ask` returns Server-Sent Events:

- `stage` — progress (`condensing`, `searching`, `reranking`, `writing`).
- `token` — answer text as it is generated.
- `final` — the assembled Pydantic `Answer`: full text, references, coverage.
- `error` — a readable message (e.g. Ollama unreachable, model not pulled);
  the stream ends after it.

After generation the app parses the text: valid `[n]` citations before the
general-knowledge heading become references; citations inside that section are
stripped. Coverage is derived, not asked of the model: *covered* (citations, no
general-knowledge section), *partially covered* (both), *not covered* (only the
general-knowledge section).

### Chunk locations

Fully automatic, in order of preference: the PDF outline (bookmarks) for chapter
and section, then Docling's detected headings, then page numbers only. A
reference always shows book and pages; chapter and section appear when known.
References show printed page numbers (PDF page labels), falling back to
positions; see the locations spec
(`docs/superpowers/specs/2026-12-12-archon-locations-design.md`).

### Serving

`docker compose up` starts Qdrant, the FastAPI service and the Streamlit UI;
`--profile tracing` adds Langfuse and its dependencies. Ollama runs on the host
(see builder calls). Streamlit calls FastAPI; FastAPI streams the answer. The
containers are detailed in
`docs/superpowers/specs/2026-12-14-archon-containers-design.md`.

### Evaluation

The detailed design is `docs/superpowers/specs/2026-12-13-archon-evaluation-design.md`.

- A golden set of ~30 hand-reviewed questions (with expected source passages),
  including ~5 the books do not cover. DeepEval's synthesizer drafts
  candidates from the books; the owner reviews every question and its expected
  passages before any score is published.
- Retrieval metrics run without an LLM judge and are cheap; answer metrics use
  the local model as judge. The README states plainly that a 9B judge is weak
  and scores are indicative.
- Eval runs from one command and writes a results table for the README.
- **Ablations**: the eval compares pipeline variants — dense-only vs hybrid,
  with vs without rerank — so each stage's value is shown with numbers. Search
  mode and reranking are therefore switchable through settings.

### Observability

Every request produces one Langfuse trace with spans for condense, retrieve,
rerank and generate, including token counts and latency.

## Code architecture

Agreed with the owner on 2026-12-11. It answers two questions for anyone
reading or adding code: which layer a module belongs to, and which way its
imports may point. Diagram:
`.archify/architecture-archon-module-layers-20261211-155447/archon-module-layers.html`.

### Layers

Imports point down only. Modules on the same line never import each other.

| Layer | Modules (under `src/archon/`) | May import |
|---|---|---|
| 1. Entry points | `entrypoints/`: `api.py`, `ui.py`, `ingest.py` (`archon-ingest`), `evaluation/` (independent of each other) | every layer below |
| 2. Chats | `chats/` (`chat.py` models, `store.py` the `ChatStore` interface, `sqlite_store.py` its SQLite implementation) | every layer below |
| 3. Answering, tracing | `answering/`, `tracing.py` (independent of each other) | library, logs, settings |
| 4. Library | `library/` | logs, settings |
| 5. Logs | `logs.py` | settings |
| 6. Settings | `settings.py` | nothing in Archon |

Inside each package imports point down too:

- `answering/`: `graph.py` → `prompts.py` | `assembly.py` | `services.py` →
  `cross_encoder_reranker.py` → `reranker.py` | `chat_model.py` | `events.py` →
  `answer.py` | `sources.py`.
- `library/`: `services.py` → `ingestion.py` | `qdrant_store.py` |
  `sentence_transformer_embedder.py` → `store.py` | `embedder.py` → `books/`.
- `library/books/` (from a PDF to located chunks): `chunking.py` → `structure.py` |
  `chunks.py` → `locations.py` → `files.py` → `text.py`.
- `chats/`: `sqlite_store.py` → `store.py` → `chat.py`.

import-linter enforces all of this, including that only the builders
(`library/services.py`, `answering/services.py`, the API for the chat store)
import an implementation. A broken contract is fixed by moving code,
never by loosening the contract.

### How code is written

- **Each outside service sits behind an interface.** Code that stores, embeds,
  reranks or keeps chats names a `typing.Protocol`; each implementation
  inherits it explicitly, lives in its own module named after its technology,
  and is built in one place from the settings. Another database or model
  library is a new implementation that passes the interface's contract tests,
  with no change to its callers.

  | Interface | Implementation | Contract tests |
  |---|---|---|
  | `LibraryStore` (`library/store.py`) | `QdrantLibraryStore` (`library/qdrant_store.py`) | `tests/library/test_library_store_contract.py` |
  | `TextEmbedder` (`library/embedder.py`) | `SentenceTransformerEmbedder` (`library/sentence_transformer_embedder.py`) | — |
  | `Reranker` (`answering/reranker.py`) | `CrossEncoderReranker` (`answering/cross_encoder_reranker.py`) | — |
  | `ChatStore` (`chats/store.py`) | `SqliteChatStore` (`chats/sqlite_store.py`) | `tests/chats/test_chat_store_contract.py` |

  The chat model needs no interface of ours: LangChain's `BaseChatModel` is one.
  Chunking needs none either: ingestion takes a plain `chunk_book` function.
- **Each outside library is imported only by its wrapper.** The wrapper turns
  the library's types into Archon's (`Chunk`, `Candidate`, `Location`, …), so
  nothing above it sees the library.

  | Library | Wrapper |
  |---|---|
  | pypdfium2 | `library/books/structure.py` |
  | docling, docling-core | `library/books/chunking.py` |
  | sentence-transformers | `library/sentence_transformer_embedder.py`, `answering/cross_encoder_reranker.py` |
  | qdrant-client | `library/qdrant_store.py` |
  | sqlite3 (standard library) | `chats/sqlite_store.py` |
  | langchain-ollama | `answering/chat_model.py` |
  | langgraph | `answering/graph.py` |
  | langfuse | `tracing.py` |
  | structlog, rich | `logs.py` |

  langchain-core is not wrapped: `BaseChatModel` and its messages are the
  provider-neutral interface this spec asks for, so `answering/` uses them
  directly.
- **Models are immutable and do no I/O:** `Location`, `Chunk`, `Candidate`,
  `Source` (frozen dataclasses); `Reference`, `Answer`, `ChatTurn` and the
  stream events (frozen Pydantic models).
- **Only entry points call `get_settings()`.** Wrappers take plain values
  (model name, device, URL), never `Settings`. Inside `answering/`, the
  `Settings` object arrives in `AnsweringServices`, and the graph reads its
  tuning values (candidate count, search mode, rerank on/off) from there.
- **Every entry point calls `configure_logging(settings.log_level,
  settings.log_format)` first,** right after `get_settings()`. Library and
  answering modules log events; unconfigured, structlog would print every
  one, debug included, on standard output.
- **Builders pick the implementations.** `library/services.py` builds the text
  embedder and the library store (`build_text_embedder`,
  `connect_library_store`, and `connect_library_store_for_ingestion`, which also
  creates or checks the store's index). `build_answering_services(settings)` in
  `answering/services.py` uses them and adds the reranker and chat model into an
  `AnsweringServices`; the API and the evaluation call it, `archon-ingest` calls
  the library builders. Tests build `AnsweringServices` from fakes.
- **Ablations are settings changes.** The evaluation builds the services once
  and gives each pipeline variant a copy with a changed `Settings`
  (`search_mode`, `rerank_enabled`). `answering/` has no variant-specific code.
- **The UI talks to the API over HTTP only.** From `answering/` it imports only
  `answer.py` and `events.py` (to read the stream), and from `chats/` only
  `chat.py`, so the chat UI never loads Docling, the models, Qdrant or the chat
  database. The API owns the chats: it saves an exchange only once its answer
  is final.

### Enforcement (import-linter, `pyproject.toml`)

- A layers contract for `archon`, and one each for `answering/`, `library/`,
  `library/books/` and `chats/`; an independence contract for `entrypoints/`.
- A protected contract that lets only the builders (`library/services.py`,
  `answering/services.py`, and the API for the chat store) import the store,
  embedder, reranker and chat store implementations.
- A protected contract per wrapped library: only its wrapper may import it.
- A forbidden contract that keeps `entrypoints/ui.py` away from the chat store, the rest of `answering/`,
  `library/` and `tracing.py`.

Each contract is added by the plan task that creates its first module, because
import-linter rejects a contract that names a module that does not exist yet.

## GPU memory budget

Qwen3.5-9B Q4 takes ~6.6 GB of the 8 GB. bge-m3 (~2.3 GB) and the reranker do
not fit alongside it, so embedder and reranker run on **CPU** by default
(configurable device setting). Ingestion may use the GPU while Ollama is idle.

## Decided by the builder (Claude's calls, owner may override)

- File-level SHA-256 fingerprint for idempotent ingestion.
- Book PDFs git-ignored under `data/books/`.
- Embedder and reranker default to CPU (see budget above).
- Settings via pydantic-settings with a `.env` file; `.env.example` committed.
- Streamed Markdown answer + SSE instead of structured JSON output (see
  "Streaming and coverage").
- Partial coverage gets a labeled general-knowledge section for the uncovered
  part, consistent with the owner's choice for fully uncovered questions.
- Chunk locations sourced automatically (outline → headings → pages).
- Eval includes ablations (dense vs hybrid, rerank on/off).
- Python 3.14 verified: every dependency installs and imports on 3.14.10.
- Ollama runs natively on the host for now: Docker on this machine has no NVIDIA
  container runtime, so a containerized Ollama would be CPU-only. Compose runs
  Qdrant, the API, the UI and (with a profile) Langfuse; Ollama joins Compose
  once the runtime is installed or for hosting.

## Left to the builder / implementation plan

- Exact chunk size within the range, top-k values, history length — tuned
  against the eval set.
- Prompt wording.
- Module names inside the layers above, following the ubiquitous language in
  `CONTEXT.md`.
- Test strategy details (TDD per the owner's workflow).
