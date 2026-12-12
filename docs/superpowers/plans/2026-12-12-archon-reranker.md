# Archon Reranker Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Re-score search candidates against the question with the bge-reranker-v2-m3 cross-encoder and keep the best `keep`, best first, each carrying its 0–1 score.

**Architecture:** `answering/reranker.py` is the second sentence-transformers wrapper and the first module of the `answering/` package. `Reranker` loads `CrossEncoder` once on the given device with `max_length=1024`. It ranks the candidates' contextualized texts with `CrossEncoder.rank`, then maps each result's `corpus_id` back to its `Candidate`, replacing the score. Unit tests replace `CrossEncoder` with a stub. A `fake_reranker` fixture in `tests/conftest.py` lets Task 12 test without the model.

**Tech Stack:** Python 3.14, sentence-transformers 6.3 (already declared), pytest. No new dependencies.

**Spec:** `docs/superpowers/specs/2026-12-12-archon-reranker-design.md`. It narrows the parent plan's Task 7 (`docs/superpowers/plans/2026-12-11-archon-rag.md`). Read the spec and `CONTEXT.md` first.

## Global Constraints

- **Only `embedder.py` and `reranker.py` import `sentence_transformers`** (protected contract). `reranker.py` imports only `Candidate` from Archon (`archon.library.store`).
- **Interface:** `Reranker(model_name: str, device: str)`, `rerank(question: str, candidates: Sequence[Candidate], keep: int) -> list[Candidate]`.
- **Model:** `CrossEncoder(model_name, device=device, max_length=1024)`. `trust_remote_code` and the activation stay at library defaults (sigmoid → scores 0–1). Load and download errors are not caught.
- **Scoring:** `rank(question, [c.chunk.contextualized_text for c in candidates], top_k=keep, batch_size=16, show_progress_bar=False)`. Results map back by `corpus_id`; the score becomes a plain Python `float` via `dataclasses.replace`.
- **No minimum score** (owner's decision): always the top `keep`. No `keep` validation (settings guarantees a positive `source_count`).
- **Empty candidates → `[]`** without calling the model.
- **Unit tests never download a model.** Only the `integration` test loads bge-reranker-v2-m3.
- **Python 3.14 syntax**, no `from __future__ import annotations`. Names from `CONTEXT.md`.
- **Clean code:** load the `clean-code` skill before writing `src/`.
- **Review before commit:** run the `clean-code-reviewer` agent on the uncommitted change, fix what holds up, then commit.
- **Gate:** `make check` after `git add` (coverage ≥ 80%, `reranker.py` at 100% from unit tests alone) with every import contract KEPT.
- **Branch:** `feat/reranker`, already created from `main`. The spec and this plan are uncommitted on it; Task 3 commits them.

## Review Focus

1. **NumPy leaking out:** `rank` returns `np.float32` scores. `Candidate.score` must be a plain `float`, or JSON and Pydantic models break later (Task 1, `test_reranked_scores_are_plain_python_floats`).
2. **Two candidates with the same text** (the same passage indexed under two books, or a repeated boilerplate paragraph): mapping back must use `corpus_id`, not text, so each keeps its own location (Task 1, `test_rerank_maps_results_back_by_position_not_text`).
3. **A tuple of candidates** is accepted, and the caller's sequence is left untouched (Task 1, `test_rerank_orders_by_cross_encoder_score_and_keeps_n` passes a tuple and checks it afterwards).
4. **Fewer candidates than `keep`** returns all of them, reordered (Task 1, `test_rerank_keeps_all_when_fewer_than_keep`).
5. **The real model's scale:** a model config that overrides the sigmoid would give unbounded logits (Task 1 integration test asserts 0 ≤ score ≤ 1).

---

## File Structure

```
src/archon/answering/__init__.py     empty package marker                         (Task 1)
src/archon/answering/reranker.py     Reranker                                     (Task 1)
src/archon/library/store.py          Candidate.score comment                      (Task 1)
tests/answering/test_reranker.py     stubbed unit tests + integration test        (Task 1)
                                     fake reranker test                           (Task 2)
tests/conftest.py                    FakeReranker, fake_reranker fixture          (Task 2)
pyproject.toml                       answering layers; sentence-transformers rename (Task 1)
docs/…/plans/2026-12-11-archon-rag.md                                             (Task 3)
```

`tests/answering/` gets no `__init__.py` (the `tests/library/` convention; `INP001` is ignored for tests).

---

### Task 1: Reranker

**Files:**
- Create: `src/archon/answering/__init__.py`, `src/archon/answering/reranker.py`, `tests/answering/test_reranker.py`
- Modify: `pyproject.toml`, `src/archon/library/store.py:41` (comment only)

**Interfaces:**
- Consumes: `Candidate(chunk: Chunk, score: float)` from `archon.library.store`; `Chunk.contextualized_text`.
- Produces: `class Reranker` with `__init__(self, model_name: str, device: str) -> None` and `rerank(self, question: str, candidates: Sequence[Candidate], keep: int) -> list[Candidate]`.

- [ ] **Step 1: Write the stub fixture, a `make_candidate` helper and the failing unit tests** in `tests/answering/test_reranker.py`.

  `make_candidate(text: str, book_title: str = "DDIA", score: float = 0.0) -> Candidate` builds a `Location` (pages 1–1, chapter `"1. Basics"`) and a `Chunk` with `heading_path=location.heading_path()`, like `make_chunks` in `tests/library/test_store.py`.

  The fixture `stub_cross_encoder` monkeypatches `archon.answering.reranker.CrossEncoder` with a class that records its constructor's `model_name_or_path` and keyword arguments, and each `rank` call's query, documents and keyword arguments. It has a `scores: dict[str, float]` mapping a document's text to its score (default 0.0). `rank(query, documents, **kwargs)` returns `[{"corpus_id": i, "score": np.float32(score)}]` for every document, sorted best first and cut to `kwargs["top_k"]`, the way the real `rank` does.

```python
def test_model_is_loaded_with_given_name_device_and_max_length(stub_cross_encoder):
    Reranker("BAAI/bge-reranker-v2-m3", "cpu")
    # model_name == "BAAI/bge-reranker-v2-m3"; init kwargs == {"device": "cpu", "max_length": 1024}

def test_rerank_orders_by_cross_encoder_score_and_keeps_n(stub_cross_encoder):
    # candidates = tuple of make_candidate("Raft"), ("B-trees"), ("Leader election"), search scores 0.9/0.8/0.7
    # stub scores by contextualized_text: Raft 0.4, B-trees 0.1, Leader election 0.9
    # rerank(..., keep=2) -> chunks [Leader election, Raft], scores [0.9, 0.4] (pytest.approx)
    # the input tuple is unchanged

def test_rerank_scores_contextualized_text_in_batches_of_16(stub_cross_encoder):
    # rank received query == question, documents == [c.chunk.contextualized_text ...] in input order,
    # kwargs == {"top_k": 2, "batch_size": 16, "show_progress_bar": False}

def test_reranked_scores_are_plain_python_floats(stub_cross_encoder):
    # every type(c.score) is float

def test_rerank_maps_results_back_by_position_not_text(stub_cross_encoder):
    # two candidates with the same text, book_title "DDIA" and "Database Internals";
    # results carry both locations, one each

def test_rerank_keeps_all_when_fewer_than_keep(stub_cross_encoder):
    # 2 candidates, keep=6 -> 2 back, best first

def test_rerank_empty_candidates_returns_empty(stub_cross_encoder):
    # rerank("q", [], keep=6) == []; stub recorded no rank call
```

- [ ] **Step 2: Run** `uv run pytest tests/answering/test_reranker.py -v --no-cov`. Expected: FAIL, `ModuleNotFoundError: No module named 'archon.answering'`.

- [ ] **Step 3: Implement.** Load the `clean-code` skill first.
  - `src/archon/answering/__init__.py`: empty.
  - `src/archon/answering/reranker.py`: module docstring; constants `MAX_PAIR_TOKENS = 1024` (comment: a chunk's 800 tokens plus heading path plus question, same tokenizer as bge-m3) and `PAIR_BATCH_SIZE = 16` (comment: modest CPU memory at 1024 tokens a pair). `Reranker.__init__` builds the `CrossEncoder`; `rerank` returns `[]` for no candidates, otherwise calls `rank` and maps each result to `replace(candidates[result["corpus_id"]], score=float(result["score"]))`. Docstrings say scores run 0–1, best first, no minimum.
  - `src/archon/library/store.py:41`: the `score` comment says RRF or cosine from search, the cross-encoder's 0–1 score after reranking.
  - `pyproject.toml`: rename the sentence-transformers contract to "Only the embedder and reranker import sentence-transformers" and add `"archon.answering.reranker"` to its `allowed_importers`; append the answering layers contract from the spec's "Import contracts" after the library layers contract.

- [ ] **Step 4: Run** `uv run pytest tests/answering/test_reranker.py -v --no-cov`. Expected: 7 passed.

- [ ] **Step 5: Add the integration test** to the same file, marked `@pytest.mark.integration`:

```python
def test_bge_reranker_puts_the_answering_passage_first():
    # Reranker("BAAI/bge-reranker-v2-m3", "cpu"); three make_candidate texts, written by hand:
    #   leader election (nodes vote; a candidate with a majority becomes leader),
    #   B-tree indexing (pages, branching factor), HTTP caching (Cache-Control, ETag)
    # question "How do the nodes of a cluster choose a leader?", keep=3
    # first result is the leader-election candidate; every 0.0 <= score <= 1.0
```

- [ ] **Step 6: Run** `uv run pytest tests/answering/test_reranker.py -m integration -v --no-cov` (downloads ~2.3 GB once). Expected: 1 passed.

- [ ] **Step 7: Measure latency once.** In the scratchpad, a script builds a `Reranker` on `cpu`, makes 50 candidates of about 800 tokens of filler text each, and times one `rerank(question, candidates, keep=6)` after a warm-up call. Expected: a few seconds. Keep the number for Task 3. Nothing is committed.

- [ ] **Step 8: Run the gate:** `git add -A src tests pyproject.toml && make check`. Expected: all hooks pass, `reranker.py` at 100%, every import contract KEPT.

- [ ] **Step 9: Review, then commit.** Run `clean-code-reviewer` on the staged change and fix what holds up.

```bash
git commit -m "feat(answering): cross-encoder reranker"
```

---

### Task 2: Shared fake reranker

**Files:**
- Modify: `tests/conftest.py`, `tests/answering/test_reranker.py`

**Interfaces:**
- Consumes: `Reranker.rerank`'s signature (Task 1); `Candidate` (to `replace` scores).
- Produces: `class FakeReranker` in `tests/conftest.py` with `rerank(question: str, candidates: Sequence[Candidate], keep: int) -> list[Candidate]`, and fixture `fake_reranker() -> FakeReranker`. Task 12 takes the fixture; nothing imports the class.

The fake reverses the candidates, keeps the first `keep`, and gives them descending scores (`1.0`, `0.9`, … or any strictly descending values in 0–1), so its output keeps the real contract and differs from search's order.

- [ ] **Step 1: Write the failing test** in `tests/answering/test_reranker.py`:

```python
def test_fake_reranker_reverses_keeps_n_and_scores_best_first(fake_reranker):
    # candidates A, B, C (make_candidate); rerank("q", candidates, keep=2)
    # chunks == [C, B]; scores strictly descending, each within 0..1
```

- [ ] **Step 2: Run** `uv run pytest tests/answering/test_reranker.py -k fake -v --no-cov`. Expected: FAIL, `fixture 'fake_reranker' not found`.

- [ ] **Step 3: Implement `FakeReranker` and the `fake_reranker` fixture** in `tests/conftest.py`, beside `FakeEmbedder`, with a docstring saying it stands in for `Reranker` so tests never load the cross-encoder.

- [ ] **Step 4: Run** `uv run pytest tests/answering/test_reranker.py -m "not integration" -v --no-cov`. Expected: 8 passed.

- [ ] **Step 5: Gate, review, commit.** `git add -A tests && make check`; run `clean-code-reviewer`; fix what holds up.

```bash
git commit -m "test: shared fake reranker"
```

---

### Task 3: Sync the parent plan, commit the docs

**Files:**
- Modify: `docs/superpowers/plans/2026-12-11-archon-rag.md`
- Add: the reranker spec and this plan

- [ ] **Step 1: Edit the parent plan.**
  - **Task 7:** replace its body with "Done by `docs/superpowers/plans/2026-12-12-archon-reranker.md` (spec: `docs/superpowers/specs/2026-12-12-archon-reranker-design.md`)", then a Produces line with `Reranker`'s interface from Task 1 (`CrossEncoder(..., max_length=1024)`, `rank` on contextualized text, batch 16, scores 0–1 replacing `Candidate.score`, always the top `keep` with no minimum score, empty in → empty out without the model), the `fake_reranker` fixture, and the measured CPU time for 50 candidates from Task 1 Step 7.
  - **Import contracts table, row 5:** say Task 7 has renamed the contract and added the reranker (done).
  - **Task 12:** `build_answering_services()` builds `Reranker(settings.reranker_model, settings.model_device)`; the graph passes `settings.source_count` as `keep`, and with `rerank_enabled=False` takes the first `source_count` candidates without calling the reranker.

- [ ] **Step 2: Run** `git add docs/superpowers && make check`. Expected: all green.

- [ ] **Step 3: Commit**

```bash
git commit -m "docs: reranker spec and plan; sync parent plan"
```

Then follow the branch flow: push, open a PR, wait for CI, merge, switch to `main` and pull, delete the branch locally and on the remote.

---

## Execution notes

Decisions made while running this plan. They replace the plan's text where the two differ; the spec carries the same changes.

- **No `max_length=1024`.** Review found it repeated `chunk_max_tokens`. Padding is per batch, so the model's own limit (8192) costs nothing for normal chunks. Test renamed `test_model_is_loaded_with_given_name_and_device`.
- **Latency:** 50 candidates of ~900 tokens took 98 s on CPU (about 1.9 s each), not "a few seconds". The owner chose `candidate_count` 20 (was 50). Task 3 also changed settings, `.env.example`, the settings spec, the parent design and the README.
