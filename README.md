# Archon

A local RAG assistant that answers backend-engineering questions (system
design, distributed systems, clean code) from a small library of reference
books, with long answers synthesized across books and a reference list that
points to book, chapter, section and pages.

> **Status:** design and implementation plan done; the pipeline is not built
> yet. The development environment, git hooks and CI are in place.

## How it will work

```mermaid
flowchart LR
    books[/"Book PDFs<br/>data/books/"/]
    qdrant[("Qdrant<br/>dense + BM25 vectors,<br/>chunk locations")]
    ollama(["Ollama on the host<br/>Qwen3.5-9B, GPU"])
    langfuse[("Langfuse<br/>traces")]

    subgraph ingestion ["Ingestion: one CLI run"]
        direction LR
        ingest["Skip unchanged books<br/>(SHA-256)"] --> parse["Docling<br/>parse"] --> chunk["HybridChunker<br/>chapter, section, pages"] --> embed["bge-m3<br/>embed (CPU)"]
    end

    owner(("Owner")) -- question --> ui["Streamlit<br/>chat UI"] -- "POST /ask" --> api["FastAPI<br/>Server-Sent Events"]

    subgraph answering ["Answering graph (LangGraph)"]
        direction LR
        condense["Condense<br/>follow-up"] --> retrieve["Retrieve<br/>hybrid, RRF"] -- "~20 candidates" --> rerank["Rerank<br/>bge-reranker (CPU)"] -- "top 5–8" --> generate["Generate<br/>cites [n] only"] -- Markdown --> assemble["Assemble<br/>references, coverage"]
    end

    books --> ingest
    embed -- upsert --> qdrant
    api --> condense
    retrieve -- "hybrid query" --> qdrant
    generate -- "prompt, streamed reply" --> ollama
    assemble -- "final Answer" --> api
    api -. trace .-> langfuse
```

- **References are never written by the model.** It cites `[n]`; the app maps
  each number to the retrieved chunk's book, chapter, section and pages.
- **General knowledge is labeled.** Anything the books do not cover goes in a
  final "General knowledge — not from your books" section without citations.
- **Runs locally and free** on an 8 GB GPU: Ollama on the host, everything else
  in Docker Compose.

| Stage | Tool |
|---|---|
| Parsing and chunking | Docling, HybridChunker |
| Embeddings | bge-m3 (sentence-transformers) |
| Vector store | Qdrant: dense + BM25, RRF fusion |
| Reranker | bge-reranker-v2-m3 |
| LLM | Qwen3.5-9B on Ollama, via LangChain |
| Orchestration | LangGraph |
| API and UI | FastAPI (Server-Sent Events), Streamlit |
| Evaluation | DeepEval, plus hit-rate, MRR, nDCG and stage ablations |
| Tracing | Langfuse (self-hosted) |

Details: [design](docs/superpowers/specs/2026-12-11-archon-rag-design.md) ·
[implementation plan](docs/superpowers/plans/2026-12-11-archon-rag.md) ·
[vocabulary](CONTEXT.md).

## Development

Requires [uv](https://docs.astral.sh/uv/) and Python 3.14 (uv installs it).

```bash
make install   # dependencies + git hooks
make check     # every check CI runs, exactly as CI runs it
make           # list every target
```

| Tool | Role |
|---|---|
| uv | dependencies and virtual environment (`uv add <pkg>`) |
| ruff | linting and formatting |
| ty | type checking |
| bandit | security lint of the source |
| import-linter | dependency direction between modules (contracts in `pyproject.toml`) |
| pytest + pytest-cov | tests; coverage must stay at 80% or more |
| prek | git hooks from `.pre-commit-config.yaml` |
| pip-audit | dependency vulnerability scan (`make audit`) |

`.pre-commit-config.yaml` is the single source of truth for checks. On every
commit the hooks run ruff, ty, bandit, import-linter, lock-file sync, secret detection, workflow
linting (actionlint, zizmor) and a guard that rejects PDF files; on every push
they run the unit tests and the dependency audit. CI runs `make check`, which
runs every one of those hooks on all files, so a push that passes locally
passes CI. Dependabot proposes weekly updates.

## Books

Books are copyrighted and never committed. Put your PDFs in `data/books/`
(git-ignored). Tests use small generated fixtures only.

### Ingesting the books

```bash
docker compose up -d qdrant
make ingest            # or: uv run archon-ingest
```

The library then matches the folder: new books are added, changed ones
replaced, unchanged ones skipped in seconds, and books whose file is gone are
removed. Each step is logged on standard error (colored lines on a terminal;
`ARCHON_LOG_FORMAT=json` for one JSON object per line, `ARCHON_LOG_LEVEL=debug`
for more detail), and the report goes to standard output, so
`make ingest 2> ingest.log` keeps a record of the run. The report lists every
book under what happened to it:

| Heading | Meaning |
|---|---|
| Added / Replaced | the book is in the library and searchable (✓) |
| Unchanged, skipped | already indexed with the same content |
| Removed | the file is gone from the folder, so its chunks were deleted |
| Not added: no text layer | a scanned PDF: run OCR on it, then ingest again |
| Not added: the PDF could not be read | the reason is shown; an earlier version, if any, stays searchable |

Exit status: `0` every book was accepted, `2` the run finished but some book
was not added, `1` the run did not finish: it could not start (missing folder,
Qdrant down), crashed, or was stopped with Ctrl+C. Run it again to finish; a
book left half-stored is read again.

Parsing and embedding run on the CPU by default, because the chat model fills
the GPU. While Ollama is idle, ingesting on the GPU is faster:
`ARCHON_MODEL_DEVICE=cuda uv run archon-ingest`.
