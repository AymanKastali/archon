# Archon embedder — design (plan Task 5)

Parent design: `docs/superpowers/specs/2026-12-11-archon-rag-design.md`
(Stack: "Embeddings"; "Ingestion" step 5; "GPU memory budget"; "Code
architecture"). Plan task: `docs/superpowers/plans/2026-12-11-archon-rag.md`,
"Task 5: Embedder". Chunks: `docs/superpowers/specs/2026-12-12-archon-chunking-design.md`.
Vocabulary: `CONTEXT.md` (**Chunk**, **Contextualized text**, **Question**,
**Hybrid search**). The parent design and plan still apply; this document
narrows them and records where it departs from them.

## Intent

Dense search finds passages by meaning, not by shared words. To do that, every
chunk and every question becomes a vector from the same model, bge-m3, and
Qdrant (Task 6) compares them. The embedder is the one place that turns text
into those vectors.

Done means: given the contextualized texts of a book's chunks, Archon returns
one normalized 1024-number vector per text, in the same order. Given a
question, it returns one vector in the same space. It also reports the vector
size, so the store can create its collection without hard-coding 1024.

The owner is not in a rush: ingestion may take an hour or more on the CPU. The
GPU stays with the chat model (8 GB budget, parent design).

## Goals

- One small wrapper, `library/embedder.py`, is the only module that imports
  sentence-transformers on the library side (the reranker, Task 7, is the
  other allowed importer).
- Chunks and questions are embedded the way the model expects each to be
  embedded. If the model is ever swapped by setting, that still holds.
- Tests run without downloading the model. A shared fake embedder lets the
  store, ingestion and answering tasks test without it too.

## Non-goals

- **bge-m3's own sparse and multi-vector outputs.** Keyword search is Qdrant's
  server-side BM25 (parent design), and sentence-transformers gives bge-m3's
  dense output only.
- Embedding cache, multi-process or multi-GPU encoding, ONNX or OpenVINO
  backends, quantized vectors. None is needed for fewer than 10 books with no
  time pressure. Each may come later if ingestion time becomes a problem.
- Choosing the device automatically. The device is always passed in.

## Interface

`src/archon/library/embedder.py`:

```python
class TextEmbedder:
    def __init__(self, model_name: str, device: str) -> None: ...
    @property
    def dimension(self) -> int: ...
    def embed_chunks(self, contextualized_texts: Sequence[str]) -> list[list[float]]: ...
    def embed_question(self, question: str) -> list[float]: ...
```

This matches the plan, except that the parameters are named for what callers
pass: a chunk's contextualized text and the (standalone) question. The
embedder takes strings, not `Chunk`s. It needs only the text, and this keeps it
free of the chunk model. No `Settings` import: ingestion (Task 8) and
`build_answering_services()` (Task 12) pass `settings.embedding_model` and
`settings.model_device`. No new settings keys.

## Decisions

All are *my call*: the owner asked for recommended practice throughout.

### Model and device

- The model loads once, in `__init__`, as
  `SentenceTransformer(model_name, device=device)`. Callers build one embedder
  and reuse it for the whole run or for the API's lifetime.
- The first run downloads bge-m3 (about 2.3 GB) into the Hugging Face cache.
  Later runs load it from there. A download or load failure is not caught: the
  library's error reaches the caller, which decides how to report it.
- `trust_remote_code` stays off (bge-m3 does not need it).
- The model's own maximum input length is kept (8192 tokens for bge-m3).
  Chunks are capped at 800 tokens of the same tokenizer plus a short heading
  path, so a chunk is never cut off.

### Chunks and questions are encoded differently

- `embed_chunks` calls `encode_document`, and `embed_question` calls
  `encode_query`. sentence-transformers 5+ applies the model's own document
  and query prompts through these methods. bge-m3 needs no prompt, so its
  vectors are identical to plain `encode`. A model that does use prompts
  (e5, Qwen3-Embedding) gets the right one without code changes. Older BGE
  models needed a hand-written "Represent this sentence…" prefix on queries,
  which is exactly what these methods replace.

### Vectors

- `normalize_embeddings=True` on both calls, so every vector has length 1.
  Cosine and dot-product scores then agree, and scores are comparable across
  books.
- Precision stays `float32` (the default). Vectors are returned as plain
  `list[float]` (`.tolist()`), the form qdrant-client takes. NumPy never
  leaves the wrapper.
- `embed_chunks` returns one vector per input, in input order. An empty input
  returns `[]`.
- **Batch size 16** for chunks, as the plan says: small enough for modest
  memory use on CPU with 800-token inputs, large enough to keep the cores
  busy.
- `dimension` comes from `get_embedding_dimension()`. The older
  `get_sentence_embedding_dimension()` is deprecated in sentence-transformers
  6, so it is not used. If the model reports no fixed size (`None`), the
  constructor raises `ValueError` naming the model. A collection cannot be
  created without a size, so this fails at startup, not at the first insert.

### Progress

- The embedder prints no progress bar (`show_progress_bar=False`): a library
  wrapper should not write to the terminal. Ingestion (Task 8) reports
  progress per book, for example "Embedding *Designing Data-Intensive
  Applications* (1,240 chunks)…", which is enough to see a long run is
  moving.

## Import contracts

Added to `pyproject.toml` with this task:

```toml
[[tool.importlinter.contracts]]
name = "Only the embedder and reranker import sentence-transformers"
type = "protected"
protected_modules = ["sentence_transformers"]
allowed_importers = ["archon.library.embedder"]
```

Task 7 adds `archon.answering.reranker` to `allowed_importers` and returns the
name to match. Until then the name says "Only the embedder imports
sentence-transformers". The `library/` layers contract already lists
`(embedder)` beside `(chunking)`.

## Testing

Test-first, per `CLAUDE.md`.

**Unit tests** (`tests/library/test_embedder.py`) replace
`archon.library.embedder.SentenceTransformer` with a stub that records how it
was built and called, and returns fixed NumPy arrays:

- `test_model_is_loaded_with_given_name_and_device`
- `test_dimension_comes_from_model`
- `test_model_without_fixed_dimension_is_rejected`
- `test_embed_chunks_encodes_documents_normalized_in_batches_of_16`
- `test_embed_chunks_returns_one_list_per_text_in_order`
- `test_embed_chunks_of_nothing_returns_empty_list`
- `test_embed_question_encodes_query_normalized`

**Integration test** (marked `integration`; it downloads the model on first
run):

- `test_bge_m3_embeds_into_1024_normalized_dimensions`: real model on
  `cpu`. Checks the dimension, that each vector's length is 1 (to 1e-5), and
  that a question about leader election scores closer to a chunk about leader
  election than to one about indexing.

**Shared fake** in `tests/conftest.py`: `FakeEmbedder`, with the same public
methods, `dimension = 8`, and deterministic normalized vectors derived from
SHA-256 of the text. It does not use Python's `hash()`, which changes between
processes. Later tasks (store, ingestion, answering services) use it in place
of the real model. It gets its own small test that the same text gives the
same vector and that vectors have length 1. Tests get it through a
`fake_embedder` fixture, the way `make_pdf` is shared today, not by importing
from `conftest.py`. *(My call.)*

The integration test needs no service-down skip. Like the chunking
integration test, it is only marked `integration`, which `make test` skips.
*(My call.)*

## Left to the builder

- How the stub is installed (monkeypatch fixture shape) and test helper names.
- Whether the empty-input case needs an explicit guard or sentence-transformers
  already returns an empty result (the test decides).
- Docstring wording.

## Docs to sync in the same change

- Parent plan, Task 5: point to this spec and its plan, as Task 4 does; note
  `encode_document`/`encode_query` and the parameter names.
- Parent design: none needed. The stack, device default and layering are
  unchanged.
