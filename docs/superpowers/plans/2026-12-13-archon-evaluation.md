# Evaluation Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Two commands. `archon-draft-golden-set` drafts golden questions from the library for the owner to review. `archon-eval` scores four pipeline variants on retrieval, and the full pipeline on answers, and writes `eval/results.md`.

**Architecture:** A new entry-point package `archon/entrypoints/evaluation/`.
- The retrieve and rerank steps move out of the graph's private nodes into `answering/retrieval.py`, so the graph and the evaluation share them.
- DeepEval is reached only through `evaluation/deepeval_judge.py` (the judge adapter and metrics) and `evaluation/draft.py` (the synthesizer).
- The judge is a LangChain chat model at temperature 0, with thinking off.

**Tech Stack:** Python 3.14, DeepEval 4.3.7 (`eval` group), LangChain `BaseChatModel`, Pydantic 2, stdlib `random`/`statistics`/`argparse`.

**Spec:** `docs/superpowers/specs/2026-12-13-archon-evaluation-design.md` (and parent plan Tasks 16–18 in `docs/superpowers/plans/2026-12-11-archon-rag.md`).

## Global Constraints

- **No book text in git:** `eval/golden_set.draft.json` and `eval/runs/` are git-ignored, and `eval/golden_set.json` holds no passage text.
- **Golden-set counts:**
  - the draft holds 4 per book;
  - the final set holds 3 per book (27) plus 6 uncovered questions;
  - every question is asked alone (no history), against all books.
- **Retrieval metrics:**
  - k = `settings.source_count` (6), covered questions only;
  - candidate recall at `settings.candidate_count` (20);
  - each mean comes with a 95% percentile bootstrap interval: 1,000 resamples, seed 0.
- **Variants, in this order:**
  1. `full pipeline` (hybrid + rerank)
  2. `no rerank` (hybrid)
  3. `dense + rerank`
  4. `dense only`
- **Which text each answer metric scores:**
  - faithfulness scores `Answer.book_part` and leaves out answers whose coverage is `NOT_COVERED`;
  - answer relevancy scores `Answer.text`;
  - contextual precision and recall use the question, the expected answer and the sources.
- **Judge-free checks:**
  - abstention = `coverage == Coverage.NOT_COVERED`, strictly; a false abstention is only `NOT_COVERED` on a covered question.
- **Judge:** `build_chat_model(..., temperature=0.0)` with `Settings.judge_model`; at most 2 concurrent judge calls.
- **DeepEval telemetry off:** `DEEPEVAL_TELEMETRY_OPT_OUT=YES` is set in `evaluation/__init__.py` before any DeepEval import. Verify the variable name against 4.3.7's `deepeval/telemetry.py`; it is documented in `.env.example`.
- **Where DeepEval and settings are used:**
  - only `evaluation.deepeval_judge` and `evaluation.draft` import `deepeval`;
  - only `evaluation.run` and `evaluation.draft` call `get_settings()`.
- **Clean code:** follow the `clean-code` skill for `src/`. Names follow `CONTEXT.md`, which gets the spec's vocabulary rows.
- **One PR:** one clean-code review of the whole change, then a single commit and one PR. The owner merges.

## Review Focus

1. **Empty library, or Qdrant down, when drafting or evaluating:** a one-line stop (`archon-ingest` style), no traceback. Tested in Task 5 and Task 8.
2. **A golden set file that is missing, still in draft shape, or holds no covered questions:** a readable stop naming `eval/README.md`. A golden set is never scored on a draft. Tested in Task 3 and Task 8.
3. **A book with fewer content chunks than the sample asks for:** take all of them, with no crash and no duplicates. Tested in Task 5.
4. **An answer that fails (an Ollama error event) during the run:** recorded as a failed question and counted in the results, while the other questions still run. Tested in Task 8.
5. **An expected passage spanning several chunks:** nDCG counts each matching source as relevant, so the ideal count is the number of matching sources available, capped at k. Hit rate and MRR are unaffected. Tested in Task 6.

---

### Task 1: Shared retrieval functions

**Files:**
- Create: `src/archon/answering/retrieval.py`, `tests/answering/test_retrieval.py`
- Modify: `src/archon/answering/graph.py` (`retrieve` and `rerank` nodes call the new functions), `pyproject.toml` (answering layers: add a `(retrieval)` line under `(graph)`)

**Interfaces:**
- Produces:
  - `search_candidates(services: AnsweringServices, question: str, books: Sequence[str] | None) -> list[Candidate]`: embeds the question and searches `candidate_count` candidates in `settings.search_mode`.
  - `pick_sources(services: AnsweringServices, question: str, candidates: Sequence[Candidate]) -> list[Source]`: reranks to `source_count` when `rerank_enabled`, otherwise keeps the first `source_count` in search order; numbered from 1.
  - Both are synchronous. The graph calls them through `asyncio.to_thread`, and reports its stages itself.

- [ ] **Tests** (reuse `FakeStore`, `fake_embedder` and `fake_reranker` from `tests/answering/test_graph.py` and `tests/conftest.py`; move `FakeStore`/`make_candidate` into `tests/answering/conftest.py`):
  - `test_search_candidates_uses_mode_and_count`: the store records `limit == candidate_count` and `mode == "dense"` when the settings say dense.
  - `test_pick_sources_reranks_when_enabled`: order follows the fake reranker.
  - `test_pick_sources_keeps_search_order_when_disabled`
  - `test_pick_sources_numbers_from_one`
- [ ] Run `uv run pytest tests/answering/test_retrieval.py -q` → FAIL (module missing).
- [ ] Implement. Graph nodes keep `_report_stage` and `to_thread`; `_numbered_sources` moves to `retrieval.py`.
- [ ] Run `uv run pytest tests/answering -q && uv run lint-imports` → PASS. Every existing graph test stays green unchanged.

### Task 2: Stored chunks of one book

**Files:**
- Modify: `src/archon/library/store.py`, `src/archon/library/qdrant_store.py`, `tests/library/test_library_store_contract.py`

**Interfaces:**
- Produces: `LibraryStore.book_chunks(book_title: str) -> list[Chunk]`. It returns every stored chunk of the book in page order, `[]` for a title not stored, and raises `LibraryUnreachableError` like every other method.

- [ ] **Contract tests:**
  - `test_book_chunks_returns_only_that_book_in_page_order`: index "Book A" with 3 chunks and "Book B" with 1; `[c.text for c in store.book_chunks("Book A")]` equals the three texts in order.
  - `test_book_chunks_of_unknown_title_is_empty`
- [ ] Run `uv run pytest -m qdrant --no-cov tests/library/test_library_store_contract.py -q` → FAIL.
- [ ] Implement with `scroll` under the book filter, paging until `next_page_offset is None`; rebuild chunks the way `search` does; sort by `location.page_start`.
- [ ] Run the same command → PASS (Qdrant running).

### Task 3: Golden set, retrieval metrics and the evaluation package

**Files:**
- Create:
  - `src/archon/entrypoints/evaluation/__init__.py` (sets the telemetry opt-out; docstring)
  - `golden_set.py`, `retrieval_metrics.py`
  - `tests/entrypoints/evaluation/test_golden_set.py`, `tests/entrypoints/evaluation/test_retrieval_metrics.py`
- Modify:
  - `pyproject.toml`: add `archon.entrypoints.evaluation` to the entry points' independence contract.
  - `.gitignore`: add `eval/golden_set.draft.json` and `eval/runs/`.
  - `CONTEXT.md`: add the spec's vocabulary rows.
  - `.env.example`: add `DEEPEVAL_TELEMETRY_OPT_OUT=YES` with a comment.

**Interfaces:**
- Produces in `golden_set.py`:
  - `GOLDEN_SET_PATH = Path("eval/golden_set.json")`, `DRAFT_PATH = Path("eval/golden_set.draft.json")`.
  - `ExpectedPassage(BaseModel, frozen)`: `book_title: str; page_start: int; page_end: int`, with `matches(location: Location) -> bool` (same book and overlapping page positions).
  - `GoldenQuestion(BaseModel, frozen, extra="forbid")`: `question: str; expected_answer: str; expected_passages: tuple[ExpectedPassage, ...]; covered: bool`.
  - `DraftGoldenQuestion(GoldenQuestion, extra="forbid")`: adds the review aids `heading_path: str`, `printed_pages: str`, `passage_text: str` and `reviewed: bool = False`. Its method `to_golden() -> GoldenQuestion` drops them.
  - `load_golden_set(path: Path) -> list[GoldenQuestion]`. It raises `GoldenSetError` (its message names the path and points at `eval/README.md`) when the file is missing, an entry has draft fields, or no question is covered.
  - `save_golden_set(path: Path, questions: Sequence[GoldenQuestion]) -> None` writes an indented JSON array, UTF-8, with a trailing newline.
  - `load_draft(path) -> list[DraftGoldenQuestion]`, `save_draft(path, drafts) -> None`.
  - `finalize_draft(drafts: Sequence[DraftGoldenQuestion]) -> list[GoldenQuestion]` keeps the reviewed drafts and drops the review aids.
- Produces in `retrieval_metrics.py`:
  - `type Relevance = Sequence[bool]`
  - `hit_rate_at_k(relevance, k) -> float`
  - `reciprocal_rank(relevance) -> float`
  - `ndcg_at_k(relevance, k, relevant_count: int) -> float`
  - `Interval(NamedTuple)`: `mean, low, high`
  - `bootstrap_interval(values: Sequence[float], resamples: int = 1000, seed: int = 0) -> Interval`: a 95% percentile interval; for a single value or all-equal values, low == mean == high.

- [ ] **Tests** (parent-plan values):
  - `test_hit_rate`
  - `test_reciprocal_rank_second_position_is_half`
  - `test_reciprocal_rank_no_hit_is_zero`
  - `test_ndcg_perfect_ranking_is_one`
  - `test_ndcg_known_value`: `[False, True, True]`, k=3, relevant_count=2 → `(1/log2(3) + 1/log2(4)) / (1 + 1/log2(3))`
  - `test_ndcg_no_relevant_is_zero`
  - `test_bootstrap_interval_brackets_mean_and_is_seeded`: same input twice gives equal intervals; `low <= mean <= high`; mean of `[0, 1, 1, 1]` is 0.75.
  - `test_passage_matches_overlapping_pages_same_book_only`: pages 10–12 match a location on 12–13, not one on 13–14, and not the same pages in another book.
  - `test_golden_set_round_trip`
  - `test_load_refuses_missing_file`
  - `test_load_refuses_draft_entries`: a file saved with `save_draft` raises `GoldenSetError`.
  - `test_load_refuses_set_without_covered_questions`
  - `test_finalize_keeps_only_reviewed_and_drops_review_aids`: the result has no `passage_text` in its JSON.
- [ ] Run `uv run pytest tests/entrypoints/evaluation -q` → FAIL.
- [ ] Implement, then run `uv run pytest tests/entrypoints/evaluation -q && uv run lint-imports` → PASS.

### Task 4: Judge model and DeepEval adapter

**Files:**
- Create: `src/archon/entrypoints/evaluation/deepeval_judge.py`, `tests/entrypoints/evaluation/test_deepeval_judge.py`
- Modify:
  - `src/archon/answering/chat_model.py` (`temperature` parameter) and its tests.
  - `src/archon/answering/services.py`: passes `ANSWER_TEMPERATURE`.
  - `pyproject.toml`: protected contract "Only the evaluation's DeepEval wrappers import deepeval", with allowed importers `archon.entrypoints.evaluation.deepeval_judge` and `archon.entrypoints.evaluation.draft`.

**Interfaces:**
- Produces:
  - `build_chat_model(model_name, base_url, context_window_tokens, temperature: float) -> BaseChatModel`. Existing callers pass `ANSWER_TEMPERATURE` (0.2); the judge passes `JUDGE_TEMPERATURE = 0.0` (defined in `deepeval_judge.py`).
  - `LangChainJudge(DeepEvalBaseLLM)` wraps a `BaseChatModel` and a model name:
    - `generate(prompt: str, schema: type[BaseModel] | None = None)` returns `chat_model.with_structured_output(schema).invoke(prompt)` when a schema is given, else `chat_model.invoke(prompt).text`; `a_generate` is the async twin.
    - `get_model_name()` returns the name; `load_model()` returns the chat model.
    - Verify these method names and the return contract against 4.3.7's `DeepEvalBaseLLM`.
  - `build_judge(model_name: str, base_url: str, context_window_tokens: int) -> LangChainJudge`.
  - `answer_metrics(judge: LangChainJudge) -> AnswerMetrics`: a frozen dataclass of the four DeepEval metric instances (faithfulness, answer relevancy, contextual precision, contextual recall), each `async_mode=True` and `include_reason=True`.
  - `JUDGE_CONCURRENCY = 2`, used with `AsyncConfig(max_concurrent=JUDGE_CONCURRENCY)`.

- [ ] **Tests** (a `GenericFakeChatModel` subclass; for structured output, a fake whose `with_structured_output` returns a runnable yielding a schema instance):
  - `test_judge_returns_schema_instance_when_schema_given`
  - `test_judge_returns_text_without_schema`
  - `test_judge_async_matches_sync`
  - `test_build_chat_model_uses_given_temperature`: `build_chat_model(..., temperature=0.0).temperature == 0.0`
- [ ] Run → FAIL. Implement, then run `uv run pytest tests/entrypoints/evaluation tests/answering -q && uv run lint-imports` → PASS.

### Task 5: Drafting the golden set

**Files:**
- Create: `src/archon/entrypoints/evaluation/draft.py`, `tests/entrypoints/evaluation/test_draft.py`, `eval/README.md`
- Modify:
  - `pyproject.toml`: `archon-draft-golden-set = "archon.entrypoints.evaluation.draft:main"`
  - `Makefile`: `eval-draft` runs `uv run archon-draft-golden-set`; `eval-finalize` runs it with `--finalize`.

**Interfaces:**
- Consumes: `LibraryStore.indexed_books`/`book_chunks` (Task 2), `DraftGoldenQuestion`/`save_draft`/`finalize_draft` (Task 3), `build_judge` (Task 4).
- Produces:
  - `DRAFTS_PER_BOOK = 4`; `MIN_CONTENT_CHARACTERS = 800`.
  - `NON_CONTENT_CHAPTER = re.compile(r"contents|preface|foreword|acknowledg|index|glossary|bibliography|references|about the author", re.IGNORECASE)`
  - `UNCOVERED_QUESTIONS`: the spec's 6 questions, verbatim.
  - `is_content_chunk(chunk: Chunk) -> bool`: the text has at least 800 characters and a chapter that does not match the pattern. A chunk without a chapter is not content.
  - `sample_chunks(store: LibraryStore, per_book: int, seed: int) -> list[Chunk]`: per indexed book (sorted titles), `random.Random(seed).sample` of its content chunks, or all of them when there are fewer.
  - `draft_from_chunk(chunk: Chunk, question: str, expected_answer: str) -> DraftGoldenQuestion`: one expected passage at the chunk's page positions; `printed_pages` from the printed range (`"123–125"`); `covered=True`; `reviewed=False`.
  - `uncovered_drafts() -> list[DraftGoldenQuestion]`: `covered=False`, no passages, `expected_answer=""`, empty review aids, `reviewed=True`.
  - `main()` drafts:
    - Synthesizer: `Synthesizer(model=judge, ...)`, then `generate_goldens_from_contexts(contexts=[[c.contextualized_text] for c in chunks], max_goldens_per_context=1, include_expected_output=True)`. Evolutions minimal, filtration with the judge as critic; verify the config classes in 4.3.7.
    - Each golden is mapped back to its chunk by context. A chunk the synthesizer filtered out is dropped and logged.
    - Writes `DRAFT_PATH` with the drafts plus `uncovered_drafts()`, then prints how many it wrote per book.
  - `main()` with `--finalize`: `save_golden_set(GOLDEN_SET_PATH, finalize_draft(load_draft(DRAFT_PATH)))`, then prints the counts.
  - Expected failures stop with one line, `archon-ingest` style (a private `_stop_unfinished` in this module): Qdrant unreachable, an empty library ("ingest the books first: make ingest"), Ollama down (`chat_model_failure_message`), or a missing draft on `--finalize`.
- `eval/README.md`, for someone new to RAG evaluation:
  - what the golden set is for;
  - the review checklist per entry: read `passage_text`; keep the question only if the passage alone answers it and a reader would ask it; correct `expected_answer` to the passage; set `reviewed: true` on 3 per book; leave the 6 uncovered entries;
  - then `make eval-finalize`, `make eval-retrieval`, `make eval`;
  - and which files are committed or ignored, and why.

- [ ] **Tests** (a fake store with `indexed_books`/`book_chunks`):
  - `test_sample_chunks_spreads_across_books_and_is_seeded`: 2 books × 10 content chunks, per_book=4: 4 from each, and an equal result for the same seed.
  - `test_sample_takes_all_when_book_has_fewer_content_chunks`
  - `test_short_and_front_matter_chunks_are_not_content`: a 799-character chunk, chapter "Preface", chapter `None`.
  - `test_draft_from_chunk_points_at_chunk_location`
  - `test_uncovered_drafts_are_reviewed_and_uncovered`
  - `test_draft_on_empty_library_stops_with_one_line`: `main()` with a patched store builder, `SystemExit(1)`, and stderr names `make ingest`.
- [ ] Run → FAIL. Implement, then run `uv run pytest tests/entrypoints/evaluation -q && uv run lint-imports` → PASS.

### Task 6: Pipeline variants and scoring

**Files:**
- Create: `src/archon/entrypoints/evaluation/variants.py`, `scoring.py`, and their tests `tests/entrypoints/evaluation/test_variants.py`, `test_scoring.py`

**Interfaces:**
- Consumes: `search_candidates`/`pick_sources` (Task 1), `GoldenQuestion`/`ExpectedPassage` (Task 3), the metrics and `bootstrap_interval` (Task 3), `Answer`/`Coverage`.
- Produces in `variants.py`:
  - `@dataclass(frozen=True) PipelineVariant(name: str, search_mode: SearchMode, rerank_enabled: bool)` with `apply(services) -> AnsweringServices`, which replaces only `settings`.
  - `VARIANTS` in the Global Constraints order; `FULL_PIPELINE = VARIANTS[0]`.
- Produces in `scoring.py`:
  - `QuestionRetrieval(frozen)`: `question: GoldenQuestion; candidates: tuple[Candidate, ...]; sources: tuple[Source, ...]; seconds: float`.
  - `retrieve_for_question(services, question: GoldenQuestion) -> QuestionRetrieval`, timed with `Stopwatch`.
  - `source_relevance(question, locations: Sequence[Location]) -> list[bool]`: whether each location matches any expected passage.
  - `RetrievalScores(frozen)`: `hit_rate: Interval; mrr: Interval; ndcg: Interval; candidate_recall: float; latency: Latency`.
  - `Latency(NamedTuple)`: `p50: float; p95: float`.
  - `latency_of(seconds: Sequence[float]) -> Latency` uses `statistics.quantiles(n=100, method="inclusive")`; a single value gives p50 == p95.
  - `score_retrieval(retrievals: Sequence[QuestionRetrieval], k: int) -> RetrievalScores` scores covered questions only. nDCG's `relevant_count` is the number of matching candidates, capped at k (Review Focus 5).
  - `abstention_accuracy(questions, answers: Sequence[Answer]) -> float`
  - `false_abstention_rate(questions, answers) -> float`
  - `citation_hit_rate(questions, answers) -> float`: covered questions with at least one reference matching an expected passage.
  - `coverage_breakdown(questions, answers) -> dict[Coverage, int]`, over covered questions.
  - `faithfulness_eligible(answer: Answer) -> bool`: true when coverage is not `NOT_COVERED`.

- [ ] **Tests:**
  - `test_variant_changes_only_settings`: same store, embedder, reranker and chat model objects; settings differ only in `search_mode`/`rerank_enabled`.
  - `test_variants_are_named_in_order`
  - `test_score_retrieval_ignores_uncovered_questions`
  - `test_score_retrieval_counts_several_matching_sources`: an expected passage spanning two sources at ranks 1 and 2 gives nDCG 1.0.
  - `test_candidate_recall_counts_matches_before_rerank`
  - `test_abstention_accuracy`: 2 uncovered, one `NOT_COVERED` and one `PARTIALLY_COVERED` → 0.5.
  - `test_false_abstention_rate_ignores_partially_covered`
  - `test_citation_hit_rate`
  - `test_coverage_breakdown_counts_covered_questions_only`
  - `test_latency_of_single_value`
- [ ] Run → FAIL. Implement, then run `uv run pytest tests/entrypoints/evaluation -q` → PASS.

### Task 7: Results file and per-question details

**Files:**
- Create: `src/archon/entrypoints/evaluation/results.py`, `tests/entrypoints/evaluation/test_results.py`

**Interfaces:**
- Consumes: `RetrievalScores`, `Latency`, `Interval`, `Coverage` (Task 6).
- Produces:
  - `RunDescription(frozen)`:
    - `run_date: date; git_commit: str; golden_set_size: int; golden_set_sha256: str`
    - `chat_model: str; judge_model: str; embedding_model: str; reranker_model: str`
    - `candidate_count: int; source_count: int; chunk_max_tokens: int`
  - `AnswerScores(frozen)`:
    - `faithfulness: float; answer_relevancy: float; contextual_precision: float; contextual_recall: float`
    - `abstention_accuracy: float; false_abstention_rate: float; citation_hit_rate: float`
    - `coverage: dict[Coverage, int]; latency: Latency; left_out_of_faithfulness: int; failed_questions: int`
  - `render_results(run: RunDescription, retrieval: Mapping[str, RetrievalScores], answers: AnswerScores | None) -> str` renders Markdown:
    - a header with the run description;
    - Table 1, one row per variant, cells formatted `0.81 [0.67–0.93]`;
    - Table 2 and the coverage breakdown line, only when `answers` is given;
    - the caveats paragraph.
  - `CAVEATS`: exact copy:
    > Answer scores come from a 9-billion-parameter local judge grading answers written by the same model, so they are biased and indicative only. With {covered} covered questions, differences smaller than the intervals shown are noise. Questions were drafted by the same model from the books, then reviewed by hand.
  - `write_details(path: Path, details: Sequence[Mapping[str, object]]) -> None` writes an indented JSON file and creates the folder.

- [ ] **Tests:**
  - `test_render_results_has_one_row_per_variant`
  - `test_render_results_formats_interval`: `Interval(0.8125, 0.6667, 0.9259)` renders `0.81 [0.67–0.93]`.
  - `test_render_results_without_answers_has_no_answer_table`
  - `test_render_results_states_caveats_and_left_out_count`
  - `test_write_details_creates_folder`
- [ ] Run → FAIL. Implement, then run `uv run pytest tests/entrypoints/evaluation -q` → PASS.

### Task 8: The `archon-eval` command

**Files:**
- Create:
  - `src/archon/entrypoints/evaluation/answer_evaluation.py`, `run.py`, `command_line.py` (the stop both commands share)
  - `tests/entrypoints/evaluation/test_answer_evaluation.py`, `test_run.py`
- Modify:
  - `deepeval_judge.py` (judging answers with one metric), `variants.py` (retrieval through each variant), `results.py` (typed details records, `write_results`, the metric names, `n/a` for a mean over no answers), `draft.py` (the shared stop), and their tests
  - `pyproject.toml`: `archon-eval = "archon.entrypoints.evaluation.run:main"`
  - `Makefile`: `eval` runs `uv run archon-eval`; `eval-retrieval` runs it with `--retrieval-only`.
  - The parent spec's Evaluation section: a one-line pointer to the evaluation design.

**Interfaces:**
- Consumes: everything above, plus `build_answering_services`, `build_answering_graph`, `stream_answer`, and `AskedQuestion(question=…)`.
- Produces in `deepeval_judge.py` (so no other module imports DeepEval):
  - `JudgedAnswer(frozen)`: `question; scored_text; expected_answer; source_texts: tuple[str, ...]`.
  - `MetricVerdict(frozen)`: `score: float; reason: str | None`.
  - `type AnswerMetric = BaseMetric`, the name the rest of the evaluation uses for a metric.
  - `async judge_answers(metric, answers) -> list[MetricVerdict]`: one verdict per answer, in order; each answer is judged by its own copy of the metric (`copy_metrics`), at most `JUDGE_CONCURRENCY` at a time. Calls `a_measure` directly rather than `deepeval.evaluate`, which prints, caches and gives no per-answer reasons in a simple form. A judge failure is raised.
- Produces in `variants.py`:
  - `VariantRetrieval(frozen)`: `scores: RetrievalScores; retrievals: tuple[QuestionRetrieval, ...]`.
  - `score_retrieval_by_variant(services, questions) -> dict[str, VariantRetrieval]`, keyed by variant name in `VARIANTS` order. The full pipeline's retrievals supply the sources for the answer metrics.
- Produces in `answer_evaluation.py`:
  - `AnswerOutcome(frozen, eq=False)`: `retrieval: QuestionRetrieval; answer: Answer | None; error: str | None; seconds: float`; `question` comes from the retrieval, so an answer can never be judged against another question's sources.
  - `async answer_questions(services, retrievals) -> list[AnswerOutcome]`: one at a time; an `ErrorEvent` sets `error` and the loop continues; each answer is logged as `question_answered`.
  - `QuestionResult(frozen)`: `outcome; verdicts: dict[str, MetricVerdict]` (by metric name; empty when not judged). `AnswerEvaluation(frozen)`: `scores: AnswerScores; results: tuple[QuestionResult, ...]`.
  - `async score_answers(outcomes, metrics: AnswerMetrics) -> AnswerEvaluation`: raises `NothingAnsweredError` (the first failure's sentence) when every answer failed; a judge mean over no answers is `None`; judges covered, answered questions only; faithfulness scores `book_part` and leaves out `NOT_COVERED`; the other three score the full text; the judge-free checks run over every answered question; failed questions are counted.
- Produces in `run.py`:
  - `main()`: parses `--retrieval-only`; `get_settings()`, `configure_logging`, `load_golden_set(GOLDEN_SET_PATH)`, builds services once, then retrieval, then optionally answers; writes `eval/results.md` and `eval/runs/<UTC timestamp>.json`; prints the paths. It handles errors the way `archon-ingest` does:
    - `GoldenSetError`, `LibraryUnreachableError` and an empty library stop with one line;
    - `NothingAnsweredError` (every answer failed, such as Ollama down) stops with the first failure's sentence; the judge's Ollama failures stop with `chat_model_failure_message`;
    - anything else is logged as a `crashed` event and exits with 1.
  - `current_commit_hash()` reads `git rev-parse --short HEAD` through `subprocess.run` with a fixed argument list, and returns `"unknown"` when it fails.

- [x] **Tests** (fake services from `tests/answering/conftest.py`; `judge_answers` patched with a fake):
  - `test_judge_answers_gives_one_verdict_per_answer_in_order`, `test_judge_answers_hands_the_metric_each_answer_as_a_test_case`
  - `test_evaluate_retrieval_scores_every_variant`, `test_render_results_shows_a_mean_nothing_was_scored_on_as_not_available`, `test_write_results_creates_folder`
  - `test_answer_questions_records_error_and_continues`: the second answer's chat model raises `ConnectionError`; outcome 2 has `error`, outcome 3 is answered.
  - `test_score_answers_uses_book_part_for_faithfulness`, `test_score_answers_leaves_not_covered_out_of_faithfulness`, `test_score_answers_judges_covered_questions_only`, `test_score_answers_counts_failed_questions_and_skips_them`, `test_score_answers_keeps_each_question_verdicts`, `test_score_answers_without_judged_answers_has_no_judge_means`, `test_score_answers_refuses_when_nothing_was_answered`
  - `test_main_refuses_missing_golden_set`: `SystemExit(1)`, and stderr names `eval/README.md`.
  - `test_main_on_empty_library_stops_with_one_line`, `test_main_with_library_unreachable_stops_with_one_line`, `test_main_stops_when_no_question_is_answered`, `test_main_stops_when_the_judge_is_unreachable`, `test_main_logs_an_unknown_judge_failure_as_a_crash`
  - `test_main_retrieval_only_writes_results_without_answer_table`, `test_main_scores_answers_and_writes_their_details`
  - `test_current_commit_hash_outside_a_checkout_is_unknown`
- [x] Run → FAIL. Implement, then run `make check` → PASS (coverage ≥ 80%).
- [ ] **Manual runs:** `make ingest` if needed, then `make eval-draft`, and check the draft (36 + 6 entries, passage text present). Mark 3 per book `reviewed: true` only on a scratch copy to smoke-test `make eval-finalize` and `make eval-retrieval`, then delete the smoke-test outputs. The owner does the real review.

### Task 9: Review, commit, PR

- [ ] Dispatch the `clean-code-reviewer` agent on the uncommitted change (spec, plan and code); fix what it finds; run `make check` → PASS.
- [ ] Single commit `feat(evaluation): archon-eval run with pipeline ablations` (the golden set, drafting and scoring shipped in #21), then push `feat/eval-run` and open the PR (`pr` skill). The body notes the owner steps: draft, review, finalize, run `make eval`, commit `eval/golden_set.json` and `eval/results.md`.
- [ ] Wait for CI, then hand the PR to the owner. Do not merge.
