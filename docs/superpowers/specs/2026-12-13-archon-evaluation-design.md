# Archon evaluation — design

Covers parent-plan Tasks 16–18 (`docs/superpowers/plans/2026-12-11-archon-rag.md`)
as one group: golden set, retrieval metrics, drafting, and the evaluation run
with ablations. The owner handed every decision here to the builder; each one
marked **(call)** is the builder's, made following common RAG-evaluation
practice, and may be revisited.

## Why

Archon is a portfolio project. A reviewer reading the README should see
**evidence, not claims**:

1. **Each pipeline stage earns its place.** Hybrid search and reranking cost
   complexity and latency; the ablation table shows what each one buys.
2. **Answers stay grounded.** Archon's rules (citations only from sources,
   general knowledge labeled, "not covered" when the books are silent) are
   measured, not asserted.
3. **The method is honest.** A hand-reviewed golden set, standard metrics,
   confidence intervals, and stated caveats (small set, weak local judge).

## Goals

- A golden set of ~33 questions: 27 the books cover (3 per book, 9 books) and
  6 they do not, each covered question with its expected passage(s).
- `archon-draft-golden-set`: drafts candidate questions from the library for
  the owner to review.
- `archon-eval`: one command that scores the pipeline and writes
  `eval/results.md`, ready to embed in the README.
- Retrieval metrics for four pipeline variants; answer metrics, abstention,
  citation hit rate and latency for the full pipeline.

## Non-goals

- A larger golden set, multi-hop or multi-book questions, follow-up (chat
  history) questions. Every golden question is asked alone, against all books.
- A cloud or second judge model. The judge is configurable by name, but only
  Ollama models are built (provider swap stays a one-module change in
  `chat_model.py`, as today).
- Tuning the pipeline from the results (candidate count, chunk size, prompts).
  That is follow-up work the results may motivate.
- Confident AI / DeepEval's hosted dashboard, or any upload of results.
- Running the evaluation in CI. It needs Ollama, the books and an hour; CI
  runs only its unit tests.

## Anti-goals

- **Book text in git.** Books are copyrighted. The committed golden set holds
  questions, short expected answers and page ranges only, never passage text.
  Files that hold passage text (the draft, per-question run details) are
  git-ignored.
- **Publishing unreviewed scores.** `archon-eval` refuses the draft file; it
  runs only on `eval/golden_set.json`, which the owner saves after review.
- **Evaluation-only code paths in answering.** Variants are settings changes
  (existing rule); the evaluation calls the same retrieval and answering code
  the API does.
- **Phoning home.** DeepEval telemetry is turned off; nothing leaves the
  machine.

## Vocabulary (add to `CONTEXT.md`, Quality side)

| Term | Meaning | Avoid |
|---|---|---|
| **Expected passage** | A book and page-position range a golden question's answer is found on. | ground truth chunk |
| **Golden question** | One entry of the golden set: question, expected answer, expected passages, and whether the books cover it. | test case, sample |
| **Draft golden set** | Machine-drafted golden questions awaiting the owner's review; never scored. | |
| **Pipeline variant** | A named setting of search mode and reranking that the evaluation compares. | config, experiment |
| **Judge model** | The chat model DeepEval uses to score answers. | evaluator, grader |
| **Abstention** | Answering *not covered* to a question the books do not cover. | refusal |
| **Citation hit rate** | Share of covered questions whose answer cites at least one source on an expected passage. | |

## Decisions

### Golden set

- **Size (call):** 27 covered (3 per book) + 6 uncovered = 33. Big enough for
  stable retrieval means with a stated interval; small enough to review by
  hand in about an hour. The draft holds 4 per book (36) so the owner can drop
  a weak one per book rather than repair it.
- **Matching by book + page overlap** (parent plan): an expected passage
  matches a source when the book title is the same and the page-position
  ranges overlap. It survives re-chunking.
- **Format (call): one indented JSON array** (`eval/golden_set.json`), not
  JSONL: the owner edits it by hand, and JSONL lines holding a long answer are
  hard to read and diff.
- **Uncovered questions (call):** fixed in the drafting code, technical but
  outside the books, so the model is tempted to answer from general knowledge:
  1. How do I center an element both vertically and horizontally with CSS grid?
  2. What is the difference between React's useEffect and useLayoutEffect?
  3. How do I write a reusable Terraform module for an AWS VPC?
  4. How does free-threaded CPython change the global interpreter lock?
  5. What does Kotlin's suspend keyword compile down to on the JVM?
  6. How do I configure a matrix build in GitHub Actions?

  Each is `covered: false`, no expected passages, `expected_answer: ""`.

### Drafting (`archon-draft-golden-set`)

- **Sampling:** a new `LibraryStore.book_chunks(book_title) -> list[Chunk]`
  (scroll by book filter; in the contract suite). The draft samples per book
  with a fixed seed from **content chunks** only: at least 200 tokens' worth of
  text (call: ≥ 800 characters) and a chapter whose title is not front or back
  matter (call: skip titles matching contents, preface, foreword,
  acknowledgments, index, glossary, bibliography, references, about the
  author, case-insensitive).
- **Generation:** DeepEval's `Synthesizer.generate_goldens_from_contexts`, one
  context per chunk (its contextualized text), `max_goldens_per_context=1`,
  with expected output. **(call)** Evolutions off or minimal and the
  synthesizer's own filtration on, with the judge model as both generator and
  critic: a 9B model writes clearer questions without multi-step evolutions.
  Builder verifies the 4.3.7 config objects (`EvolutionConfig`,
  `FiltrationConfig`) and picks the settings that do this.
- **Output:** `eval/golden_set.draft.json` (git-ignored). Each entry holds the
  golden question fields **plus review aids**: the passage text, its heading
  path and its printed page range. The final file drops the review aids.
- **Review guide:** `eval/README.md`, written for someone who has never
  evaluated a RAG system. Per draft entry: read the passage; keep the question
  only if the passage alone answers it and a reader of the book would
  plausibly ask it; fix the expected answer to match the passage; keep 3 per
  book; leave the uncovered questions as they are. Then save as
  `eval/golden_set.json` (the eval strips review aids on load, or a small
  `--finalize` step does it; builder's call) and commit.

### Pipeline variants and retrieval metrics

- **Variants** (parent plan): `full pipeline` (hybrid + rerank), `no rerank`
  (hybrid), `dense + rerank`, `dense only`. Each is
  `dataclasses.replace(services, settings=…model_copy(update=…))`; services are
  built once.
- **Shared retrieval code (call):** the graph's retrieve and rerank logic moves
  into public functions in `answering/` (e.g. `search_candidates(services,
  question, books)` and `pick_sources(services, question, candidates)`), which
  the graph nodes call through `asyncio.to_thread` and the evaluation calls
  directly. No duplicated retrieval in the evaluation, no generation needed to
  score retrieval.
- **Metrics per variant, covered questions only, k = `source_count` (6):**
  hit rate@k, MRR, nDCG@k (binary relevance, parent-plan definitions), plus
  **candidate recall@`candidate_count`** (share of covered questions with a
  matching candidate before reranking), per search mode: it shows the ceiling
  reranking works under.
- **Uncertainty (call):** each retrieval mean is reported with a 95% percentile
  bootstrap interval (1,000 resamples over questions, fixed seed, stdlib
  `random`). With 27 questions, a reviewer must see which differences are
  noise.
- **Retrieval latency:** p50 and p95 seconds per variant (search + rerank,
  measured per question).

### Answer metrics (full pipeline only)

- Answers come from `stream_answer` on the real graph: the same code the API
  runs, no history, all books.
- **DeepEval metrics on covered questions:** faithfulness, answer relevancy,
  contextual precision, contextual recall. `retrieval_context` is the sources'
  texts. To know the sources, the evaluation needs them from the run: **(call)**
  it records the full pipeline's sources from `pick_sources` for the same
  question rather than changing `Answer`; the graph is deterministic up to
  search and reranking, so these are the sources the answer saw. Builder
  confirms that assumption holds (no randomness in search/rerank) or exposes
  the sources another way that keeps `Answer` unchanged for the API.
- **Which text each metric scores (call):** faithfulness scores
  `Answer.book_part` only. The general-knowledge section is meant to be
  unsupported by the sources, and scoring it would penalize Archon for
  following its own rule. Answer relevancy scores the full `Answer.text`,
  because the owner reads all of it. Contextual precision and recall do not read
  the answer at all; they use the question, the expected answer and the
  sources.
- **False abstentions in the means (call):** a covered question answered
  *not covered* has an empty book part, which DeepEval would score as
  perfectly faithful. Such answers are left out of the faithfulness mean only.
  They stay in the other three means and are counted by the false abstention
  rate. The results file states the number left out.
- **Judge-free checks (strict reading of coverage, call):**
  - **Abstention accuracy:** share of uncovered questions answered
    `coverage == not covered`. A *partially covered* answer to an uncovered
    question is a failure: it cited a book for something the books do not hold.
  - **False abstention rate:** share of covered questions answered
    *not covered*. A *partially covered* answer is not a false abstention.
  - **Coverage breakdown:** how many covered questions came back *covered*,
    *partially covered* or *not covered*, shown under Table 2 so the strict
    numbers can be read in context.
  - **Citation hit rate** (defined above), from `Answer.references` locations.
- **Answer latency:** p50 / p95 seconds per full answer.
- **Judge (call):** DeepEval talks to the judge through a small
  `DeepEvalBaseLLM` adapter over LangChain's `BaseChatModel` (structured output
  via `with_structured_output` when DeepEval passes a schema), not DeepEval's
  own `OllamaModel`. Reasons: thinking stays off (`reasoning=False`, a project
  rule `OllamaModel` does not apply), provider-neutral access stays in one
  place, and the judge runs at temperature 0. `build_chat_model` gains a
  `temperature` parameter; the answer model keeps 0.2. The judge model name is
  `Settings.judge_model` (default `qwen3.5:9b`, the same model as the answerer;
  the 8 GB GPU holds one 9B model, so a stronger local judge is not an option).
- **Concurrency (call):** DeepEval's async evaluation limited to one or two
  concurrent judge calls: one GPU serves them, and parallel calls only time out.

### Results (`eval/results.md`, committed)

- Header: run date, git commit, golden-set size and SHA-256, chat and judge
  models, embedding and reranker models, `candidate_count`, `source_count`,
  `chunk_max_tokens`.
- Table 1, retrieval: one row per variant; columns hit rate@6, MRR, nDCG@6
  (each `0.81 [0.67–0.93]`), candidate recall@20, p50/p95 latency.
- Table 2, answers (full pipeline): the four DeepEval means, abstention
  accuracy, false abstention rate, citation hit rate, p50/p95 latency.
- Caveats, in plain words: a 9B judge scoring its own model's answers is
  biased and weak, so answer scores are indicative; 27 covered questions means
  small differences are noise (see intervals); questions were machine-drafted
  then hand-reviewed.
- **Per-question details** (`eval/runs/<timestamp>.json`, git-ignored): each
  question's ranked source locations per variant, answer text, coverage,
  metric scores and judge reasons, for debugging a bad score.

### Command line

- `archon-eval` scores everything; `archon-eval --retrieval-only` skips
  generation and judging (minutes instead of about an hour) and writes only
  Table 1. Both refuse to run without `eval/golden_set.json`, with a sentence
  pointing at `eval/README.md`.
- Make targets: `eval-draft`, `eval`, `eval-retrieval`.
- Both commands follow `archon-ingest`'s conventions: logging configured from
  settings, readable one-line stops for expected failures (Qdrant or Ollama
  down, empty library, missing golden set), `crashed` log event otherwise.
- DeepEval telemetry off: the commands set DeepEval's opt-out environment
  variable before importing it (builder verifies the 4.3.7 variable name) and
  `.env.example` documents it.

## Architecture

```
src/archon/entrypoints/evaluation/
  golden_set.py         ExpectedPassage, GoldenQuestion, load/save, UNCOVERED_QUESTIONS
  retrieval_metrics.py  Relevance, hit_rate_at_k, reciprocal_rank, ndcg_at_k, bootstrap interval
  variants.py           PipelineVariant, VARIANTS
  deepeval_judge.py     the DeepEvalBaseLLM adapter, DeepEval metric construction (only DeepEval importer besides draft)
  draft.py              archon-draft-golden-set
  run.py                archon-eval: retrieval scoring, answer scoring, orchestration
  results.py            render_results (Markdown), the per-question details file
```

Module split beyond `golden_set.py` and `retrieval_metrics.py` (parent plan)
is the builder's, as long as each module is one named step.

- `evaluation` joins the entry points' independence contract.
- **DeepEval imports are protected:** only the evaluation modules that wrap it
  (adapter, drafting) import `deepeval`. DeepEval stays in the `eval`
  dependency group; the evaluation commands are not part of the runtime image.
- Only `run.py` and `draft.py` call `get_settings()`.
- Settings: no new fields expected; `judge_model` exists. A new field would be
  documented in `.env.example`.
- `eval/` holds `README.md`, `golden_set.json`, `results.md` (committed) and
  the git-ignored `golden_set.draft.json` and `runs/`.

## Testing

Test-first, mocking the edges as elsewhere:

- Metrics: hand-computed values (parent-plan test list), bootstrap interval
  contains the mean and is reproducible with the seed.
- Golden set: round trip, passage matching (same book and overlap only), draft
  file refused, review aids dropped.
- Sampling: spreads across books, seeded, skips short and front/back-matter
  chunks.
- Variants change only settings (same service objects).
- Retrieval scoring, abstention, false abstention, citation hit rate: tiny
  hand-built questions, sources and answers.
- Results rendering: one row per variant, caveats present.
- Judge adapter: a fake `BaseChatModel` returns structured output for a
  schema and plain text without one.
- `book_chunks` in the library-store contract suite (Qdrant, marked `qdrant`).
- No unit test runs DeepEval metrics or the synthesizer against a model.

## Owner steps (not automated)

1. `make eval-draft`, review per `eval/README.md`, save `eval/golden_set.json`.
2. `make eval`, commit `eval/golden_set.json` and `eval/results.md`.

The PR ships the code with the draft step run once if the library is
ingested; the scored results may land in the same PR after review or in
Task 19's README PR.

## Left to the builder

- Exact synthesizer configuration, review-aid stripping mechanism, module
  split inside `evaluation/`, bootstrap helper's shape, how the evaluation
  obtains the full pipeline's sources (within the constraint above).
- How nDCG counts relevant items when several sources overlap one expected
  passage, whether `--retrieval-only` overwrites or updates `results.md`, how
  to oversample when the synthesizer filters drafts out, and where the shared
  retrieval functions sit inside `answering/`.
