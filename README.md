# Archon

A local RAG assistant that answers backend-engineering questions (system
design, distributed systems, reliability, architecture) from a small library of
reference books. Answers are synthesized across books, and every claim cites
the book, chapter, section and printed pages it came from.

It runs entirely on one laptop with an 8 GB GPU: no cloud API, no cost per
question, and the books never leave the machine.

## How it works

```mermaid
flowchart LR
    books[/"Book PDFs<br/>data/books/"/]
    qdrant[("Qdrant<br/>dense + BM25 vectors,<br/>chunk locations")]
    ollama(["Ollama in Docker<br/>Qwen3.5-9B, GPU"])
    langfuse[("Langfuse<br/>traces (optional)")]

    subgraph ingestion ["Ingestion: one command"]
        direction LR
        ingest["Skip unchanged books<br/>(SHA-256)"] --> parse["Docling<br/>parse"] --> chunk["HybridChunker<br/>chapter, section, pages"] --> embed["bge-m3<br/>embed (CPU)"]
    end

    reader(("Reader")) -- question --> ui["Streamlit<br/>chat page"] -- "POST /ask" --> api["FastAPI<br/>Server-Sent Events"]

    subgraph answering ["Answering graph (LangGraph)"]
        direction LR
        condense["Condense<br/>follow-up"] --> retrieve["Retrieve<br/>hybrid, RRF"] -- "20 candidates" --> rerank["Rerank<br/>bge-reranker (CPU)"] -- "top 6" --> generate["Generate<br/>cites [n] only"] -- Markdown --> assemble["Assemble<br/>references, coverage"]
    end

    books --> ingest
    embed -- upsert --> qdrant
    api --> condense
    retrieve -- "hybrid query" --> qdrant
    generate -- "prompt, streamed reply" --> ollama
    assemble -- "final answer" --> api
    api -. trace .-> langfuse
```

1. **Ingestion** reads each PDF with Docling and splits it into chunks of up to
   800 tokens. Each chunk keeps its location: book, chapter, section and printed
   pages. bge-m3 embeds every chunk as a dense vector for meaning; Qdrant adds a
   BM25 keyword vector for exact terms, computed on the server, and stores both.
2. **Answering** rewrites a follow-up question so it stands alone, then searches
   both vectors and fuses the rankings (RRF). A cross-encoder reranks the 20
   candidates, and the best 6 become the numbered sources the model answers
   from.
3. **The answer streams** to the chat page token by token. The model cites
   sources as `[n]` only; the app turns each `[n]` into a reference.

Three rules shape the answers:

- **References are never written by the model.** Each `[n]` maps to the
  retrieved chunk's stored location, and any number the model invents is
  dropped. A reference cannot point to a page that was not retrieved.
- **General knowledge is labeled.** Whatever the books do not cover goes in a
  final "General knowledge — not from your books" section, without citations.
- **Coverage is stated.** Each answer is marked covered, partially covered or
  not covered by the books.

## Stack

| Stage | Tool | Why |
|---|---|---|
| Parsing and chunking | Docling, HybridChunker | keeps the book's structure, so chunks know their chapter, section and pages |
| Embeddings | bge-m3 (sentence-transformers) | strong multilingual dense embeddings that run well on a CPU |
| Vector store | Qdrant | computes BM25 itself, and runs dense and BM25 search in one query, fused server-side with RRF |
| Reranker | bge-reranker-v2-m3 | a cross-encoder reads question and passage together: sharper than vector similarity |
| LLM | Qwen3.5-9B on Ollama, through LangChain | the strongest model that fits 8 GB of VRAM; LangChain keeps the provider swappable |
| Orchestration | LangGraph | each answering step is a small, named, testable node |
| API and UI | FastAPI (Server-Sent Events), Streamlit | the answer streams as it is written; the page is a few hundred lines of Python |
| Evaluation | DeepEval, plus hit rate, MRR, nDCG and stage ablations | measures retrieval and answers separately, and what each stage adds |
| Tracing | Langfuse, self-hosted (optional) | every answer's steps, prompts and timings, on this machine |

## Quick start

You need Docker with the [NVIDIA Container
Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html)
and an NVIDIA GPU with 8 GB of VRAM. Ollama runs in its own container on the
GPU; Archon's containers run the rest on the CPU.

1. **Check that Docker reaches the GPU:**

   ```bash
   docker compose run --rm ollama --version   # fails if Docker has no GPU
   ```

   Docker Desktop on Linux runs containers in a VM without the GPU: use the
   Docker Engine instead (`docker context use default`).

2. **Add your books.** Put the PDFs in `data/books/`. Books are copyrighted, so
   the folder is git-ignored.

3. **Configure.** `cp .env.example .env`. The defaults work; every key is
   explained there.

4. **Start Archon:**

   ```bash
   make up    # Qdrant, Ollama and its model, the API, the chat page
   ```

   The first start pulls Qwen3.5-9B (about 7 GB) and downloads the embedding
   and reranking models (about 5 GB), each kept in a volume, so `make up`
   returns only once everything is ready. `make logs` shows the progress.

5. **Index the books** (about 15–25 minutes per book on a CPU):

   ```bash
   docker compose run --rm api archon-ingest
   ```

6. **Ask.** Open <http://localhost:8501>.

`make down` stops everything. The library, the saved chats and the models stay
in Docker volumes for the next `make up`. If another project's Ollama already
holds port 11434, set `OLLAMA_PORT` (and the port in `ARCHON_OLLAMA_BASE_URL`)
in `.env`. Every port is bound to this machine
only.

To trace answers in Langfuse, set the `LANGFUSE_*` keys in `.env`, then start
the tracing stack with `docker compose --profile tracing up -d`. Langfuse is at
<http://localhost:3000>.

## Running without Docker

For development, run Archon on the host with [uv](https://docs.astral.sh/uv/)
and keep Qdrant and Ollama in Docker:

```bash
make install                  # dependencies and git hooks
make services                 # Qdrant and Ollama, without the API and the chat page
make ingest                   # index data/books/
make api                      # terminal 1: the API on http://127.0.0.1:8000
make ui                       # terminal 2: the chat page on http://localhost:8501
```

On the host, the embedder can use the GPU while Ollama is idle, which makes
ingesting much faster: `ARCHON_MODEL_DEVICE=cuda make ingest`.

### What ingesting reports

After an ingest, the library matches the folder: new books are added, changed ones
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

## Evaluation

Archon is scored against a golden set of hand-reviewed questions: 3 per book,
each with the pages that answer it, plus 6 questions the books do not cover.
The evaluation measures the two halves of RAG separately:

- **Retrieval**, without any LLM: hit rate, MRR and nDCG at 6 sources, with
  bootstrap confidence intervals. It runs for each pipeline variant (dense
  only, hybrid, with and without the reranker), so each stage's value shows as
  a number.
- **Answers**, on the full pipeline: faithfulness to the sources, answer
  relevancy, contextual precision and recall (DeepEval, with the local model
  as judge), plus checks that need no judge: abstention on uncovered
  questions, citation hit rate, coverage and latency.

A 9B model is a weak judge, so the answer scores are indicative, not
authoritative. The results will be published in `eval/results.md` once the
reviewed golden set has run; [`eval/README.md`](eval/README.md) explains how the golden set is drafted,
reviewed and run (`make eval-retrieval`, `make eval`).

## Design notes

- **The GPU budget.** Qwen3.5-9B fills the 8 GB GPU, so the embedder and
  reranker run on the CPU, and thinking mode stays off. Most of an answer's
  time is the model writing.
- **Locations, not model output.** Chunk locations come from the PDF's outline,
  then its headings, then its page labels, so references show the printed page
  numbers a reader can look up.
- **Every outside service sits behind an interface** (library store, embedder,
  reranker, chat store), so unit tests run without Qdrant, Ollama or models.

Details: [design](docs/superpowers/specs/2026-12-11-archon-rag-design.md) ·
[containers](docs/superpowers/specs/2026-12-14-archon-containers-design.md) ·
[evaluation](docs/superpowers/specs/2026-12-13-archon-evaluation-design.md) ·
[implementation plan](docs/superpowers/plans/2026-12-11-archon-rag.md) ·
[vocabulary](CONTEXT.md).

## Development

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
commit the hooks run ruff, ty, bandit, import-linter, lock-file sync, secret
detection, workflow linting (actionlint, zizmor) and a guard that rejects PDF
files; on every push they run the unit tests, the Qdrant integration tests and
the dependency audit. CI runs `make check`, which runs every one of those hooks
on all files, so a push that passes locally passes CI. Dependabot proposes
weekly updates for Python packages, GitHub Actions and Docker images.

Unit tests mock every edge and use small generated fixtures, never real book
text. Tests that need running services are marked `integration`
(`make test-all`).
