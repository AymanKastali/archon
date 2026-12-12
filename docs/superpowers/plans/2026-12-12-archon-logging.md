# Archon Logging Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Every command narrates its work as structlog log events on standard error, in a colored console format or JSON lines, with outside libraries' warnings in the same format and Rich tracebacks on a crash; the ingestion's progress lines become timed log events.

**Architecture:** A new bottom-layer module `src/archon/logs.py` is the only importer of structlog and Rich. It offers `configure_logging(level, log_format)`, called once by each entry point after reading settings, and `get_logger(name)`, used by every other module. It routes the standard library's `logging` (outside libraries, Python warnings) through one structlog `ProcessorFormatter` on a single stderr handler. `library/ingestion.py` logs its own events and loses its `report_progress` callback; `ingest.py` configures logging, logs `models_loaded` and `crashed`.

**Tech Stack:** Python 3.14, structlog (new), Rich (new direct dependency; already installed through `fastapi[standard]`), pytest with `structlog.testing.capture_logs`.

**Spec:** `docs/superpowers/specs/2026-12-12-archon-logging-design.md`. Read it and `CONTEXT.md` first.

## Global Constraints

- **Only `archon.logs` imports `structlog` and `rich`** (protected import contract). Tests may import `structlog.testing`.
- **Layers:** `entry points → answering | tracing → library → logs → settings`. `logs.py` imports only `LogLevel` and `LogFormat` from `settings.py` and never calls `get_settings()`.
- **Logs go to standard error only.** Standard output carries only a command's own output (the ingestion report).
- **Unchanged wording:** the report, the `archon-ingest: …` lines (startup errors, unknown argument, Ctrl+C), `--help`, and the exit statuses 0 / 1 / 2.
- **Settings:** `ARCHON_LOG_LEVEL` = `debug` | `info` | `warning` | `error`, default `info`; `ARCHON_LOG_FORMAT` = `console` | `json`, default `console`.
- **Levels:** loggers under `archon` follow the setting; every other logger (including `py.warnings`) shows from `max(WARNING, setting)` up.
- **Console:** local time as `%H:%M:%S`, colors only when stderr is a TTY, Rich tracebacks with `show_locals=False`.
- **JSON:** keys `timestamp` (ISO 8601, UTC), `level`, `logger`, `event`, plus fields; exceptions as a structured `exception` field (`dict_tracebacks`).
- **`seconds`** fields: `time.perf_counter` differences rounded to one decimal.
- **Python 3.14 syntax**, no `from __future__ import annotations`. Names from `CONTEXT.md`.
- **Clean code:** load the `clean-code` skill before writing `src/`.
- **Review before commit:** run the `clean-code-reviewer` agent on each task's uncommitted `src/` change, fix what holds up, then commit.
- **Gate:** `git add`, then `make check`, every import contract KEPT. Commits end with `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`.
- **Never read, create or edit `.env`.** Edit `.env.example` with the Edit tool (a shell command naming it is blocked by a hook).
- **Branch:** `feat/logging`. The spec is staged; the plan is uncommitted; Task 1 commits both.

## Review Focus

1. **Logs redirected to a file** (`2> ingest.log`) carry no color escape codes (Task 1, `test_console_format_has_no_colors_when_stderr_is_not_a_terminal`).
2. **huggingface_hub keeps its own handler and still propagates**, so without care each of its warnings prints twice (Task 1, `test_library_with_its_own_handler_logs_once_in_the_shared_format`).
3. **A title with quotes or non-ASCII characters** still gives one parseable JSON line (Task 1, `test_json_format_keeps_non_ascii_fields_parseable`).
4. **Standard output holds only the report** while events are logged around it, so `> report.txt` stays clean (Task 3, `test_main_logs_to_stderr_and_prints_only_the_report_to_stdout`).
5. **A crash in JSON format** still gives JSON lines with a structured `exception`, and exit status 1 (Task 3, `test_main_logs_crashed_and_exits_1_on_an_unexpected_error`).

---

### Task 1: Logging module and settings

**Files:**
- Create: `src/archon/logs.py`
- Modify: `src/archon/settings.py` (two types, two fields)
- Modify: `pyproject.toml` (dependencies via `uv add`, layers contract, new protected contract)
- Modify: `tests/conftest.py` (reset logging around every test)
- Modify: `.env.example`, `CONTEXT.md`, `CLAUDE.md`, `docs/superpowers/specs/2026-12-11-archon-rag-design.md`
- Test: `tests/test_logs.py`, `tests/test_settings.py`

**Interfaces:**
- Produces, in `archon.settings`:
  - `type LogLevel = Literal["debug", "info", "warning", "error"]`
  - `type LogFormat = Literal["console", "json"]`
  - `Settings.log_level: LogLevel = "info"`, `Settings.log_format: LogFormat = "console"`
- Produces, in `archon.logs`:
  - `configure_logging(level: LogLevel, log_format: LogFormat) -> None`
  - `get_logger(name: str) -> structlog.stdlib.BoundLogger` (use `structlog.stdlib.get_logger`; callers write `_log = get_logger(__name__)` at module level)

- [ ] **Step 1: Add the dependencies**

Run: `uv add structlog rich`
Expected: both appear in `[project].dependencies`; `uv.lock` updated.

- [ ] **Step 2: Write the failing settings tests** in `tests/test_settings.py`

```python
def test_logging_defaults_to_info_in_console_format() -> None:
    settings = Settings(_env_file=None)
    assert settings.log_level == "info"
    assert settings.log_format == "console"

def test_unknown_log_format_is_rejected(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ARCHON_LOG_FORMAT", "xml")
    with pytest.raises(ValidationError, match="log_format"):
        Settings(_env_file=None)
```

- [ ] **Step 3: Write the failing logging tests** in `tests/test_logs.py`

Each test calls `configure_logging(...)`, logs, then reads `capsys.readouterr()`. A helper `json_events(err: str) -> list[dict]` parses each non-empty stderr line with `json.loads`.

- `test_console_format_renders_an_event_and_its_fields_on_one_line`: `configure_logging("info", "console")`; `get_logger("archon.test").info("book_stored", title="DDIA", chunks=612)` → stderr has exactly one line, containing `book_stored`, `title=DDIA`, `chunks=612` and `info`; stdout is `""`.
- `test_console_format_has_no_colors_when_stderr_is_not_a_terminal`: same event → `"\x1b[" not in err`.
- `test_json_format_renders_one_object_per_event`: two events → two objects; the first has `event == "book_stored"`, `level == "info"`, `logger == "archon.test"`, `title == "DDIA"`, and a `timestamp` that `datetime.fromisoformat` parses with `tzinfo` UTC.
- `test_json_format_keeps_non_ascii_fields_parseable`: `title='Kafka — "The Guide"'` → parsed `title` equals that string.
- `test_archon_debug_event_appears_only_at_debug_level`: at `"info"` a `debug` event gives no output; after `configure_logging("debug", "json")` it gives one object.
- `test_outside_library_info_is_hidden_and_warning_shown`: `configure_logging("debug", "json")`; `logging.getLogger("docling").info("chatty")` and `.warning("careful")` → exactly one object, `event == "careful"`, `logger == "docling"`, `level == "warning"`.
- `test_outside_library_warning_is_hidden_at_error_level`: `configure_logging("error", "json")`; a `docling` warning gives no output.
- `test_python_warning_comes_out_as_a_log_event`: `warnings.warn("old API", DeprecationWarning, stacklevel=1)` inside `warnings.catch_warnings()` with `simplefilter("always")` → one object, `logger == "py.warnings"`, `"old API" in event`.
- `test_library_with_its_own_handler_logs_once_in_the_shared_format`: before configuring, give `logging.getLogger("huggingface_hub")` a `StreamHandler(sys.stderr)` (propagate left True) and `logging.getLogger("transformers")` a handler with `propagate = False`; configure JSON; one warning on each → exactly two lines, both parse as JSON.
- `test_exception_in_json_format_is_a_structured_field`: inside `except ValueError`, `get_logger("archon.test").exception("crashed")` → one object, `event == "crashed"`, `level == "error"`, `exception` is a list whose first item has `exc_type == "ValueError"`.
- `test_exception_in_console_format_shows_a_traceback`: same in console format → `"ValueError" in err` and `"Traceback" in err`.
- `test_configuring_twice_leaves_one_handler`: call `configure_logging` twice → `len(logging.getLogger().handlers) == 1`, and one event prints once.

Teardown lives in `tests/conftest.py`: an autouse fixture that, after each test, runs `structlog.reset_defaults()`, clears the root logger's handlers and sets its level back to `WARNING`, sets the `archon` logger's level to `NOTSET`, and calls `logging.captureWarnings(False)`.

- [ ] **Step 4: Run them to verify they fail**

Run: `uv run pytest tests/test_logs.py tests/test_settings.py -q --no-cov`
Expected: FAIL — `ModuleNotFoundError: No module named 'archon.logs'`, and the settings tests fail on the missing fields.

- [ ] **Step 5: Add `LogLevel`, `LogFormat` and the two fields to `Settings`**, after `SearchMode` and near `search_mode` respectively, with a one-line comment each.

- [ ] **Step 6: Implement `src/archon/logs.py`**

`configure_logging(level, log_format)`, in this order, each step a named private helper:
1. Timestamper and renderer per format. Console: `TimeStamper(fmt="%H:%M:%S", utc=False)`, `ConsoleRenderer(colors=sys.stderr.isatty(), exception_formatter=RichTracebackFormatter(show_locals=False))`. JSON: `TimeStamper(fmt="iso", utc=True)`, then `dict_tracebacks`, then `JSONRenderer(ensure_ascii=False)`.
2. Shared processors `[add_log_level, add_logger_name, timestamper]` for both `structlog.configure(processors=[*shared, ProcessorFormatter.wrap_for_formatter], logger_factory=stdlib.LoggerFactory(), wrapper_class=stdlib.BoundLogger, cache_logger_on_first_use=False)` and the formatter's `foreign_pre_chain`. Caching stays off: module-level loggers must follow a later `configure_logging` or `capture_logs` (tests rely on it; the cost is negligible).
3. One `logging.StreamHandler(sys.stderr)` with `ProcessorFormatter(foreign_pre_chain=shared, processors=[ProcessorFormatter.remove_processors_meta, *renderer_chain])`; it replaces every root handler (`root.handlers = [handler]`).
4. Levels: the `archon` logger gets the setting; the root gets `max(logging.WARNING, setting)`. Convert with `logging.getLevelNamesMapping()[level.upper()]`.
5. For each name in `OUTSIDE_LOGGERS_WITH_OWN_HANDLERS = ("transformers", "huggingface_hub")` (comment: these attach a stderr handler at import, and transformers stops propagation): clear its handlers and set `propagate = True`.
6. `logging.captureWarnings(True)`.

- [ ] **Step 7: Run the tests to verify they pass**

Run: `uv run pytest tests/test_logs.py tests/test_settings.py -q --no-cov`
Expected: PASS.

- [ ] **Step 8: Contracts, docs and `.env.example`**

- `pyproject.toml` layers contract: `layers = ["(api) | (ui) | (evaluation) | (ingest)", "(answering) | (tracing)", "(library)", "(logs)", "(settings)"]`, and its `name` and the comment above it say `library, logs, settings`.
- New contract after the qdrant one: `name = "Only logs imports structlog"`, `type = "protected"`, `protected_modules = ["structlog"]`, `allowed_importers = ["archon.logs"]` (import-linter cannot protect `rich`, which nothing imports directly).
- `.env.example`, after `ARCHON_API_URL`:
  ```
  # Log detail for Archon's own events: debug, info, warning or error
  ARCHON_LOG_LEVEL=info
  # Log format on standard error: console (colored lines) or json (one object per line)
  ARCHON_LOG_FORMAT=console
  ```
- `CONTEXT.md` quality table: add **Log event** exactly as the spec's "Vocabulary" section gives it.
- `CLAUDE.md` dependency rule: `entry points (…) → answering | tracing → library → logs → settings`.
- Parent design `2026-12-11-archon-rag-design.md`: stack table row `| Logging | **structlog**, Rich tracebacks; console or JSON lines on standard error |`; layer table gets a row `| 4. Logs | logs.py | settings |` with Settings renumbered 5; wrapper table row `| structlog, rich | logs.py |`.

- [ ] **Step 9: Review, gate, commit**

Run the `clean-code-reviewer` on `src/`, fix what holds up, then:
```bash
git add pyproject.toml uv.lock src/archon/logs.py src/archon/settings.py tests/ .env.example CONTEXT.md CLAUDE.md docs/
make check
git commit -m "feat: structlog logging module and log settings"
```
Expected: `make check` passes with every contract KEPT.

---

### Task 2: Ingestion logs its own events

**Files:**
- Modify: `src/archon/library/ingestion.py`
- Modify: `src/archon/ingest.py` (drop `_write_progress` and the last argument of `ingest_library`)
- Modify: `docs/superpowers/specs/2026-12-12-archon-ingestion-design.md` (progress lines are now log events; point to the logging spec)
- Test: `tests/library/test_ingestion.py`, `tests/test_ingest.py` (stub signature only)

**Interfaces:**
- Consumes: `get_logger` from Task 1.
- Produces: `ingest_library(books, store, embedder, chunk_book) -> IngestionReport` — the `report_progress` parameter is removed.

- [ ] **Step 1: Rewrite the test fixture and write the failing event tests**

`Run` drops `progress` and gains `events: list[dict]`; `Run.ingest` calls `ingest_library` inside `with structlog.testing.capture_logs() as events:` and stores `events`. A helper `event_names(run) -> list[str]` returns `[event["event"] for event in run.events]`, and `event_named(run, name) -> dict` returns the only event with that name.

- `test_run_logs_its_start_and_finish`: two new books → first event is `ingestion_started` with `books_found == 2`; last is `ingestion_finished` with `library_book_count == 2`, `not_added_count == 0`, and a float `seconds >= 0`.
- `test_removals_happen_before_any_book_is_read` (replaces the progress-based one): names start `["ingestion_started", "book_removing", "book_removed", ...]` with `title == "Old"`, before any `book_reading`.
- `test_unchanged_book_logs_skipped`: `event_named(run, "book_skipped")["title"] == "DDIA"`, and no `book_reading`.
- `test_new_book_logs_reading_embedding_and_stored` (replaces `test_progress_names_each_step`): names after `ingestion_started` are `["book_reading", "book_embedding", "book_stored", "ingestion_finished"]`; `book_embedding` has `chunks == 2`; `book_stored` has `outcome == "added"`, `chunks == 2`, float `seconds`, `log_level == "info"`.
- `test_changed_book_logs_outcome_replaced`: `book_stored["outcome"] == "replaced"`.
- `test_not_added_book_logs_not_added_as_a_warning`: an unreadable changed book → `book_not_added` with `log_level == "warning"`, its `reason`, `previous_version_kept is True`; `ingestion_finished["not_added_count"] == 1`.

- [ ] **Step 2: Run them to verify they fail**

Run: `uv run pytest tests/library/test_ingestion.py -q --no-cov`
Expected: FAIL — `TypeError` on the missing `report_progress` argument, or missing events.

- [ ] **Step 3: Implement in `library/ingestion.py`**

`_log = get_logger(__name__)` after the imports. Remove `report_progress` from `ingest_library` and `_IngestionRun`. `ingest_library` logs `ingestion_started` first and `ingestion_finished` last, timing the whole run; each `_report_progress(...)` becomes its event from the spec's table; `_ingest` takes the book's start time before `book_reading` and passes it on, so `book_stored`'s `seconds` covers read to stored; the two rejection branches log `book_not_added` (one helper, called from `_not_added_book`'s callers, so both branches share it). `outcome` is `"replaced"` or `"added"` from the same `_was_stored_before` check that picks the list.

- [ ] **Step 4: Update `ingest.py`'s call and the test stub**

Drop `_write_progress` and its argument. In `tests/test_ingest.py`, `stub_ingest_library` drops `report_progress` and its `report_progress("Reading DDIA…")` line; `test_main_prints_progress_and_report` asserts the report only (Task 3 adds the logging assertions).

- [ ] **Step 5: Run the tests to verify they pass**

Run: `uv run pytest tests/library/test_ingestion.py tests/test_ingest.py -q --no-cov`
Expected: PASS.

- [ ] **Step 6: Ingestion spec**

In "Goals", replace the `report_progress` sentence with: `ingestion.py` logs its progress as log events (see the logging spec). Extend the "Per-book or total timings in the report" non-goal with: timings appear in the log events instead.

- [ ] **Step 7: Review, gate, commit**

Review `src/`, fix, then `git add` the files above, `make check`, and
`git commit -m "feat(library): ingestion logs its progress as timed events"`.

---

### Task 3: The ingest command configures logging

**Files:**
- Modify: `src/archon/ingest.py`
- Modify: `README.md` (ingestion section)
- Test: `tests/test_ingest.py`

**Interfaces:**
- Consumes: `configure_logging`, `get_logger` (Task 1); `Settings.log_level`, `Settings.log_format`; `ingest_library` without a callback (Task 2).
- Produces: `main()`; `_ingest_and_report(settings: Settings) -> int`.

- [ ] **Step 1: Write the failing tests**

- `test_main_logs_to_stderr_and_prints_only_the_report_to_stdout`: the stub `ingest_library` logs one event through `get_logger("archon.library.ingestion").info("book_reading", title="DDIA")`; after `main()`, stdout starts with `"Ingestion report — "` and contains no `book_reading`; stderr contains `models_loaded` and `book_reading`.
- `test_main_logs_json_when_the_format_setting_says_so`: `ARCHON_LOG_FORMAT=json` → every non-empty stderr line parses as JSON, and one has `event == "models_loaded"` with `device == "cpu"` and a float `seconds`.
- `test_main_logs_crashed_and_exits_1_on_an_unexpected_error`: `ARCHON_LOG_FORMAT=json`, the stub raises `RuntimeError("boom")` → exit status 1; the last stderr line parses as JSON with `event == "crashed"`, `level == "error"`, and an `exception` list.
- Change `assert_one_line_startup_error` and the Ctrl+C test to check the **last** stderr line: it starts with `"archon-ingest: "`, and `"Traceback" not in err`. The Ctrl+C test asserts the last line equals today's message.

- [ ] **Step 2: Run them to verify they fail**

Run: `uv run pytest tests/test_ingest.py -q --no-cov`
Expected: FAIL — no `models_loaded`, and the crash escapes as `RuntimeError`.

- [ ] **Step 3: Implement in `ingest.py`**

`main()`: `_accept_no_arguments()`; `settings = get_settings()`; `configure_logging(settings.log_level, settings.log_format)`; then `try: exit_status = _ingest_and_report(settings)`, `except KeyboardInterrupt:` as today, `except Exception:` → `_log.exception("crashed")` and `sys.exit(RUN_NOT_FINISHED)`; then `sys.exit(exit_status)`. A comment on the broad `except` says why: it is the command's last line of defence, so every crash is logged in the stream's format. `_ingest_and_report(settings)` builds the embedder, then the chunker, logs `models_loaded` (`device`, `seconds`), then checks the store.

- [ ] **Step 4: Run the tests to verify they pass**

Run: `uv run pytest tests/test_ingest.py -q --no-cov`
Expected: PASS.

- [ ] **Step 5: Run the real command once**

Run: `uv run archon-ingest --help` → exit 0, usage only. Then, with Qdrant up and `ARCHON_COLLECTION_NAME=logging_check` and `ARCHON_BOOKS_DIR` pointing at a folder holding one small generated PDF, `uv run archon-ingest 2> scratch/ingest.log` (the scratchpad) and `ARCHON_LOG_FORMAT=json` the same way. Expected: the report alone on the terminal; the log file shows the events, colorless; the JSON run's file is one object per line. Delete the `logging_check` collection afterwards.

- [ ] **Step 6: README**

In "Ingesting the books": the run logs each step on standard error (console format; `ARCHON_LOG_FORMAT=json` for JSON lines, `ARCHON_LOG_LEVEL` for detail) and prints the report on standard output, so `make ingest 2> ingest.log` keeps a record. Replace "Each step prints a progress line" accordingly.

- [ ] **Step 7: Review, gate, commit**

Review `src/`, fix, then `git add src/archon/ingest.py tests/test_ingest.py README.md`, `make check`, and
`git commit -m "feat: archon-ingest logs through structlog, with crashes as events"`.

---

### Task 4: Log events across the library and the reranker

Added at the owner's request after the plan was written. Spec: "Events across the library and the reranker".

**Files:**
- Modify: `src/archon/library/books.py`, `book_structure.py`, `chunking.py`, `embedder.py`, `store.py`, `src/archon/answering/reranker.py`
- Test: the matching files under `tests/library/` and `tests/answering/`

**Interfaces:**
- Consumes: `get_logger` (Task 1); `Stopwatch` from `archon/logs.py` (added with Tasks 2–3): `stopwatch = Stopwatch()` before the step, `seconds=stopwatch.elapsed_seconds()` (one decimal) in its event. No module imports `time` for an event's timing.

- [ ] **Step 1: Write one failing test per event**, each wrapping the call in `structlog.testing.capture_logs()` and asserting the event's name, `log_level` and every field in the spec's table (fields with `seconds` asserted as a float ≥ 0). Tests that need real models or Qdrant go into the existing integration-marked tests; the rest use the existing fakes and generated PDFs.
- [ ] **Step 2: Run them to verify they fail**
Run: `uv run pytest tests/library tests/answering -q --no-cov`
Expected: FAIL on the missing events.
- [ ] **Step 3: Add the events**, one `_log = get_logger(__name__)` per module.
- [ ] **Step 4: Run the tests to verify they pass** (same command, then `uv run pytest -m qdrant -q --no-cov` with Qdrant up).
Expected: PASS.
- [ ] **Step 5: Review, gate, commit**
`git commit -m "feat(library): log events for scanning, parsing, embedding, storing and reranking"`.
