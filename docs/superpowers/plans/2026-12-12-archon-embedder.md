# Archon Embedder Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Turn chunks' contextualized texts and questions into normalized bge-m3 vectors in one shared space, and report the vector size.

**Architecture:** `library/embedder.py` is the sentence-transformers wrapper. `TextEmbedder` loads the model once on the given device, embeds chunks with `encode_document` and questions with `encode_query` (both normalized), and returns plain `list[float]`. Unit tests replace `SentenceTransformer` with a stub. A `fake_embedder` fixture in `tests/conftest.py` gives later tasks deterministic vectors without the model.

**Tech Stack:** Python 3.14, sentence-transformers 6.3 (already declared), NumPy (comes with it), pytest. No new dependencies.

**Spec:** `docs/superpowers/specs/2026-12-12-archon-embedder-design.md`. It narrows the parent plan's Task 5 (`docs/superpowers/plans/2026-12-11-archon-rag.md`). Read the spec and `CONTEXT.md` first.

## Global Constraints

- **Only `embedder.py` imports `sentence_transformers`** (enforced by a protected contract). It imports nothing from Archon.
- **Interface:** `TextEmbedder(model_name: str, device: str)`, `dimension -> int`, `embed_chunks(contextualized_texts: Sequence[str]) -> list[list[float]]`, `embed_question(question: str) -> list[float]`.
- **Encoding:** chunks → `encode_document(..., batch_size=16, normalize_embeddings=True, show_progress_bar=False)`. Questions → `encode_query(..., normalize_embeddings=True, show_progress_bar=False)`. No hand-written prompt or prefix. Precision and max input length stay at the library defaults. `trust_remote_code` stays off.
- **Dimension** comes from `get_embedding_dimension()`, never the deprecated `get_sentence_embedding_dimension()`. `None` → `ValueError` naming the model, raised in `__init__`.
- **Load and download errors are not caught.**
- **Unit tests never download a model.** Only the `integration` test loads bge-m3.
- **Python 3.14 syntax**, no `from __future__ import annotations`. Names from `CONTEXT.md`.
- **Clean code:** load the `clean-code` skill before writing `src/`.
- **Review before commit:** run the `clean-code-reviewer` agent on the uncommitted change, fix what holds up, then commit.
- **Gate:** `make check` (coverage ≥ 80%, `embedder.py` at 100% from unit tests alone) and `uv run lint-imports` with every contract KEPT.
- **Branch:** `feat/embedder`, already created from `main`. The spec and this plan are uncommitted on it; Task 3 commits them.

## Review Focus

1. **NumPy leaking out:** vectors must be lists of plain Python `float`, not `np.float32` or arrays, or Qdrant payloads and JSON break later (Task 1, `test_vectors_are_plain_python_floats`).
2. **A question returning a nested `[[...]]`** instead of one flat vector (Task 1, `test_embed_question_encodes_query_normalized` asserts a flat list).
3. **Texts of very different lengths in one batch:** sentence-transformers sorts by length internally. Vectors must still come back in input order (Task 1, `test_batched_vectors_match_one_at_a_time`, integration).
4. **A tuple or other non-list sequence of texts** is accepted (Task 1, `test_embed_chunks_returns_one_list_per_text_in_order` passes a tuple).
5. **Fake vectors for a chunk and a question of the same text must be equal**, so store tests can make a question find a chunk exactly (Task 2, `test_fake_embedder_embeds_chunk_and_question_alike`).

---

## File Structure

```
src/archon/library/embedder.py     TextEmbedder                                 (Task 1)
tests/library/test_embedder.py     stubbed unit tests + integration tests        (Task 1)
                                   fake embedder tests                           (Task 2)
tests/conftest.py                  FakeEmbedder, fake_embedder fixture           (Task 2)
pyproject.toml                     sentence-transformers protected contract      (Task 1)
docs/…/plans/2026-12-11-archon-rag.md                                            (Task 3)
```

---

### Task 1: TextEmbedder

**Files:**
- Create: `src/archon/library/embedder.py`, `tests/library/test_embedder.py`
- Modify: `pyproject.toml` (add the contract after "Only chunking imports Docling")

**Interfaces:**
- Consumes: nothing from Archon.
- Produces: `class TextEmbedder` with `__init__(self, model_name: str, device: str) -> None`, property `dimension -> int`, `embed_chunks(self, contextualized_texts: Sequence[str]) -> list[list[float]]`, `embed_question(self, question: str) -> list[float]`.

- [ ] **Step 1: Write the stub fixture and failing unit tests** in `tests/library/test_embedder.py`. The fixture `stub_model` monkeypatches `archon.library.embedder.SentenceTransformer` with a class that records its constructor's `model_name_or_path` and keyword arguments, and the keyword arguments of each `encode_document` and `encode_query` call. `get_embedding_dimension()` returns a configurable value (default 3). `encode_document(texts, **kwargs)` returns `np.array([[i, 0.0, 0.0] for i in range(len(texts))], dtype=np.float32)` (shape `(0, 3)` for no texts). `encode_query(text, **kwargs)` returns `np.array([1.0, 0.0, 0.0], dtype=np.float32)`.

```python
def test_model_is_loaded_with_given_name_and_device(stub_model):
    TextEmbedder("BAAI/bge-m3", "cpu")
    # stub_model.model_name == "BAAI/bge-m3"; stub_model.init_kwargs == {"device": "cpu"}
def test_dimension_comes_from_model(stub_model):
    # stub dimension 1024 -> TextEmbedder(...).dimension == 1024
def test_model_without_fixed_dimension_is_rejected(stub_model):
    # stub dimension None -> pytest.raises(ValueError, match="BAAI/bge-m3")
def test_embed_chunks_encodes_documents_normalized_in_batches_of_16(stub_model):
    # embed_chunks(["a", "b"]) -> last encode_document kwargs include
    #   batch_size=16, normalize_embeddings=True, show_progress_bar=False; no encode_query call
def test_embed_chunks_returns_one_list_per_text_in_order(stub_model):
    # embed_chunks(("a", "b", "c")) == [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.0, 0.0, 0.0]]
def test_embed_chunks_of_nothing_returns_empty_list(stub_model):
    # embed_chunks([]) == []
def test_embed_question_encodes_query_normalized(stub_model):
    # embed_question("What is Raft?") == [1.0, 0.0, 0.0]  (flat list)
    # encode_query got the string itself, normalize_embeddings=True, show_progress_bar=False;
    # no encode_document call
def test_vectors_are_plain_python_floats(stub_model):
    # every element of embed_chunks(["a"])[0] and embed_question("q") has type float
```

- [ ] **Step 2: Write the integration tests** in the same file, marked `@pytest.mark.integration`, sharing one module-scoped `TextEmbedder("BAAI/bge-m3", "cpu")` fixture so the model loads once.

```python
def test_bge_m3_embeds_into_1024_normalized_dimensions(bge_m3):
    # dimension == 1024; every vector from embed_chunks and embed_question has len 1024
    #   and math.hypot(*vector) == pytest.approx(1.0, abs=1e-5)
    # question "How does a cluster elect a leader?" scores higher (dot product) against
    #   "Raft elects one leader per term by majority vote." than against
    #   "A B-tree index keeps keys sorted on disk pages."
def test_batched_vectors_match_one_at_a_time(bge_m3):
    # texts: one short sentence, one ~300-word passage, one medium sentence (in that order)
    # each embed_chunks(texts)[i] == pytest.approx(embed_chunks([texts[i]])[0], abs=1e-4)
```

- [ ] **Step 3: Run** `uv run pytest tests/library/test_embedder.py -v`. Expected: FAIL, `ModuleNotFoundError: No module named 'archon.library.embedder'`.

- [ ] **Step 4: Implement `TextEmbedder` in `src/archon/library/embedder.py`.** Module docstring in the style of `chunking.py`. Keep `CHUNK_BATCH_SIZE = 16` as a named module constant. Read the dimension once in `__init__` and store it. Convert results with `.tolist()`. If the empty case already returns `[]` without a guard, add none.

- [ ] **Step 5: Add the contract** to `pyproject.toml`:

```toml
[[tool.importlinter.contracts]]
name = "Only the embedder imports sentence-transformers"
type = "protected"
protected_modules = ["sentence_transformers"]
allowed_importers = ["archon.library.embedder"]
```

- [ ] **Step 6: Run** `uv run pytest tests/library/test_embedder.py -v` and then `uv run pytest -m integration --no-cov tests/library/test_embedder.py -v` (the first run downloads about 2.3 GB). Expected: all PASS.

- [ ] **Step 7: Run the gate** `make check` and `uv run lint-imports`. Expected: all green, `embedder.py` at 100%, every contract KEPT.

- [ ] **Step 8: Review, then commit.** Run `clean-code-reviewer` on the uncommitted change and fix what holds up.

```bash
git add src/archon/library/embedder.py tests/library/test_embedder.py pyproject.toml
git commit -m "feat(library): bge-m3 text embedder"
```

---

### Task 2: Shared fake embedder

**Files:**
- Modify: `tests/conftest.py`, `tests/library/test_embedder.py`

**Interfaces:**
- Consumes: `TextEmbedder`'s public methods (Task 1); the fake mirrors them.
- Produces: `class FakeEmbedder` in `tests/conftest.py` with `dimension = 8`, `embed_chunks(contextualized_texts: Sequence[str]) -> list[list[float]]`, `embed_question(question: str) -> list[float]`. Fixture `fake_embedder() -> FakeEmbedder`. Tasks 6, 8 and 12 take the fixture; nothing imports the class.

The fake's vector for a text: the first 8 bytes of `hashlib.sha256(text.encode()).digest()`, each mapped to `byte - 127.5`, divided by the vector's length. Never Python's `hash()`, which changes between processes. `embed_question(text)` gives the same vector as `embed_chunks([text])[0]`.

- [ ] **Step 1: Write the failing tests** in `tests/library/test_embedder.py`.

```python
def test_fake_embedder_is_deterministic(fake_embedder):
    # embed_chunks(["Raft"]) == embed_chunks(["Raft"]); differs from embed_chunks(["Paxos"])
def test_fake_embedder_vectors_are_normalized_to_its_dimension(fake_embedder):
    # len == fake_embedder.dimension == 8; math.hypot(*vector) == pytest.approx(1.0)
def test_fake_embedder_embeds_chunk_and_question_alike(fake_embedder):
    # embed_question("Raft") == embed_chunks(["Raft"])[0]
```

- [ ] **Step 2: Run** `uv run pytest tests/library/test_embedder.py -k fake -v`. Expected: FAIL, `fixture 'fake_embedder' not found`.

- [ ] **Step 3: Implement `FakeEmbedder` and the `fake_embedder` fixture** in `tests/conftest.py`, with a docstring saying it stands in for `TextEmbedder` so tests never load bge-m3.

- [ ] **Step 4: Run** `uv run pytest tests/library/test_embedder.py -v`. Expected: PASS.

- [ ] **Step 5: Run the gate** `make check`. Expected: all green.

- [ ] **Step 6: Review, then commit.** Run `clean-code-reviewer` on the uncommitted change and fix what holds up.

```bash
git add tests/conftest.py tests/library/test_embedder.py
git commit -m "test: shared fake embedder"
```

---

### Task 3: Sync the parent plan, commit the docs

**Files:**
- Modify: `docs/superpowers/plans/2026-12-11-archon-rag.md`
- Add: the embedder spec and this plan

- [ ] **Step 1: Edit the parent plan.**
  - **Task 5:** replace its body with "Done by `docs/superpowers/plans/2026-12-12-archon-embedder.md` (spec: `docs/superpowers/specs/2026-12-12-archon-embedder-design.md`)", then a Produces line with `TextEmbedder`'s interface from Task 1 above (parameter names `contextualized_texts` and `question`; `encode_document`/`encode_query`, normalized, batch 16) and the `fake_embedder` fixture (dimension 8, shared through the fixture, not imported).
  - **Import contracts table, row 5:** the contract name is "Only the embedder imports sentence-transformers"; Task 7 renames it to "Only the embedder and reranker import sentence-transformers" when it adds `archon.answering.reranker`.
  - **Task 6:** `LibraryStore.connect(..., dimension=embedder.dimension)`; tests use `fake_embedder` for vectors.
  - **Task 8:** builds one `TextEmbedder(settings.embedding_model, settings.model_device)` per run and prints one progress line per book before embedding it, for example `Embedding <title> (<n> chunks)…`.

- [ ] **Step 2: Run** `make check`. Expected: all green.

- [ ] **Step 3: Commit**

```bash
git add docs/superpowers
git commit -m "docs: embedder spec and plan; sync parent plan"
```

Then follow the branch flow: push, open a PR, wait for CI, merge, switch to `main` and pull, delete the branch.
