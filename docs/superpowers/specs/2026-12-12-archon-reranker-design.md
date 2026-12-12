# Archon reranker — design (plan Task 7)

Parent design: `docs/superpowers/specs/2026-12-11-archon-rag-design.md`
("Answering a question" step 3; "GPU memory budget"; "Code architecture").
Plan task: `docs/superpowers/plans/2026-12-11-archon-rag.md`, "Task 7:
Reranker". Candidates: `docs/superpowers/specs/2026-12-12-archon-store-design.md`.
Vocabulary: `CONTEXT.md` (**Candidate**, **Rerank**, **Source**, **Question**,
**Contextualized text**). The parent design and plan still apply; this
document narrows them and records where it departs from them.

## Intent

Hybrid search is fast but rough. It returns about 20 candidates that look
related to the question. Some of them only share words with it. A
cross-encoder reads the question and each candidate together and judges how
well that passage answers it. That is slower, but much more accurate. The
reranker runs this judgement and keeps the best few. Those few become the
numbered sources the chat model cites.

Done means: given a question and the candidates from search, Archon returns
the `keep` best candidates, best first, each carrying its cross-encoder score.

## Goals

- One small wrapper, `answering/reranker.py`, is the second and last module
  allowed to import sentence-transformers (the embedder is the first).
- It creates the `answering/` package and that package's import contract.
- Tests run without downloading the model. A shared fake reranker lets the
  services and graph tasks (Task 12) test without it too.

## Non-goals

- **A minimum relevance score.** The reranker always keeps the top `keep`
  candidates, even when every score is low. *Owner's decision:* the chat model
  judges coverage itself. Whatever the sources do not cover goes under
  "General knowledge — not from your books". Nobody can choose a threshold
  sensibly before the golden set exists. The evaluation (Tasks 16–18) will show
  whether one would help. If it would, a threshold is one setting added later.
- Turning reranking off. That is `rerank_enabled` in the graph (Task 12): it
  skips the reranker and takes the first `source_count` candidates. The
  reranker has no off switch of its own.
- Choosing the device automatically, ONNX or OpenVINO backends, multi-process
  scoring, caching scores.

## Interface

`src/archon/answering/reranker.py`:

```python
class Reranker:
    def __init__(self, model_name: str, device: str) -> None: ...
    def rerank(
        self, question: str, candidates: Sequence[Candidate], keep: int
    ) -> list[Candidate]: ...
```

This is the plan's interface, unchanged. No `Settings` import:
`build_answering_services()` (Task 12) passes `settings.reranker_model` and
`settings.model_device`. The graph passes `settings.source_count` as `keep`.
No new settings keys.

## Decisions

All are *my call* unless marked otherwise. The owner asked for recommended
practice throughout.

### Model and device

- The model loads once, in `__init__`, as `CrossEncoder(model_name,
  device=device)`. Callers build one reranker and reuse it for the API's
  lifetime.
- **The model's own input limit is kept** (8192 tokens for
  bge-reranker-v2-m3). The plan first set `max_length=1024` to fit a chunk
  of up to 800 tokens plus its heading path and the question. Review found
  that this repeated `chunk_max_tokens` in a second place, which would
  silently cut chunks short if that setting were raised. Padding is per batch
  (measured), so a high limit costs nothing for normal chunks. The chunker
  already caps their length. *(My call, made during implementation.)*
- The first run downloads bge-reranker-v2-m3 (about 2.3 GB) into the Hugging
  Face cache. Load failures are not caught: the library's error reaches the
  caller.
- `trust_remote_code` stays off (the model does not need it).

### Scoring

- `rerank` calls `CrossEncoder.rank(question, texts, top_k=keep,
  batch_size=16, show_progress_bar=False)`, where `texts` are the candidates'
  `chunk.contextualized_text`. The model sees the same text that was embedded
  and keyword-indexed, heading path included, so a passage is judged under
  the topic it sits in.
- **Scores run from 0 to 1.** For a single-score model like
  bge-reranker-v2-m3, sentence-transformers applies a sigmoid by default.
  That puts scores on a fixed scale a person can read, and a future
  threshold, if the evaluation asks for one, would need that scale. The
  default is kept, not set explicitly.
- **Batch size 16**, as in the embedder: each pair is up to about 900 tokens on
  CPU, so 16 keeps memory modest and still keeps the cores busy. The
  default 20 candidates take two batches.
- Each returned candidate is the input candidate with its `score` replaced by
  the cross-encoder score (`dataclasses.replace`). `Candidate` stays frozen.
  Its comment changes to say what the score means at each stage: RRF or
  cosine from search, the cross-encoder's score after reranking.
- Order is by score, best first, as `rank` returns it. `rank` gives each
  result's `corpus_id`, the index of the input candidate, and the reranker
  maps it back to that candidate.

### Edge cases

- **No candidates** (an empty library, or a book filter that matches
  nothing): returns `[]` without calling the model.
- **Fewer candidates than `keep`**: all of them come back, reordered.
- **`keep` below 1** is not checked here. Settings already makes
  `source_count` a positive integer, and that is the only value passed.

### Latency

The parent design accepts 1–2 minutes per answer. This design first expected
50 candidates to take seconds. Measured on the owner's CPU (i7-13620H), the
cross-encoder takes about 1.9 s per candidate of ~900 tokens and 0.9 s at ~450
tokens. Batch size makes no difference. 50 long candidates took 98 s.
*Owner's decision:* `candidate_count` now defaults to 20 instead of 50, about
20–40 s of reranking. The evaluation measures what a larger count would gain,
and raising it is one setting.

## Import contracts

Added to `pyproject.toml` with this task, from the parent plan's "Import
contracts":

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

The sentence-transformers contract adds `archon.answering.reranker` to
`allowed_importers` and is renamed "Only the embedder and reranker import
sentence-transformers". The top-level layers contract already lists
`(answering)` above `(library)`, so the reranker may import `Candidate` from
`archon.library.store`.

## Testing

Test-first, per `CLAUDE.md`.

**Unit tests** (`tests/answering/test_reranker.py`) replace
`archon.answering.reranker.CrossEncoder` with a stub that records how it was
built and called, and ranks by fixed scores:

- `test_model_is_loaded_with_given_name_and_device`
- `test_rerank_orders_by_cross_encoder_score_and_keeps_n` (the plan's test):
  candidates come back best first, `keep` of them, each with the stub's score
  and its own chunk.
- `test_rerank_scores_contextualized_text_in_batches_of_16`: the stub
  received the question, each candidate's `contextualized_text` in input
  order, `top_k=keep`, `batch_size=16` and no progress bar.
- `test_rerank_keeps_all_when_fewer_than_keep`
- `test_rerank_empty_candidates_returns_empty` (the plan's test): the stub
  is never called.

**Integration test** (marked `integration`; it downloads the model on first
run): `test_bge_reranker_puts_the_answering_passage_first`. It uses the real
model on `cpu` and three small handwritten candidates: one about leader
election, one about B-tree indexing, one about HTTP caching. For the question
"How do the nodes of a cluster choose a leader?", the leader-election
candidate comes first, and every score lies between 0 and 1. Like the
embedder's integration test, it is only marked `integration`, with no
service-down skip.

**Shared fake** in `tests/conftest.py`: `FakeReranker`, with the same
`rerank` method, exposed through a `fake_reranker` fixture like
`fake_embedder`. It reverses the candidates and keeps `keep` of them, as the
plan says. It also gives them descending scores, so that it keeps the real
contract (best first, scores in order) and Task 12's tests can tell its
output from search's order. It gets its own small test.

## Left to the builder

- How the stub is installed and the test helpers' names. A `make_candidate`
  helper in the test module is enough. Later tasks can move it to the conftest
  when they need it.
- The fake's exact score values.
- Docstring wording.

## Docs to sync in the same change

- Parent plan, Task 7: point to this spec and its plan, as Tasks 4–6 do. Note
  that `keep` always means the top `keep`, with no minimum score, and that
  scores run from 0 to 1. Add the measured CPU time.
- `candidate_count` default 50 → 20: settings, `.env.example`, the settings
  spec, the parent design ("Answering a question" step 2) and the README
  diagram.
- Parent plan, "Import contracts" table row 5: done by this task.
