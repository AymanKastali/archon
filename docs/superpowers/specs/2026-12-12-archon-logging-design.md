# Archon logging — design

Parent design: `docs/superpowers/specs/2026-12-11-archon-rag-design.md`
("Code architecture"; "Stack"). Narrows the ingestion design
(`docs/superpowers/specs/2026-12-12-archon-ingestion-design.md`), whose
progress lines become log events. Vocabulary: `CONTEXT.md`. This document
records where it departs from both.

## Intent

The owner asked for structured, well-formatted logs, using structlog with
Rich. Today the only narration is the ingestion command's plain progress
lines ("Reading DDIA…"), and the outside libraries (Docling, Qdrant's
client, httpx, transformers) each print warnings in their own style.

After this change, everything Archon says while it works is a **log event**:
a short event name plus named fields (`book_stored title=DDIA chunks=612
seconds=41.2`). In the terminal it reads as colored, aligned lines; with one
setting it becomes JSON lines that a file or a log tool can query. Outside
libraries' warnings come out in the same format, and a crash shows a Rich
traceback.

Done means: `make ingest` narrates the run in structlog's console format on
standard error, the report still prints on standard output exactly as today,
and `ARCHON_LOG_FORMAT=json make ingest 2> ingest.jsonl` produces one JSON
object per line.

## Goals

- One module, `src/archon/logs.py`, is the only place that imports structlog
  (and, through it, Rich). It offers two functions:
  - `configure_logging(level: LogLevel, log_format: LogFormat) -> None` —
    called once by each entry point, right after it reads its settings.
  - `get_logger(name: str)` — what every other module uses, called with
    `__name__`.
- Two settings, in `Settings` and in `.env.example`:
  - `ARCHON_LOG_LEVEL`: `debug` | `info` | `warning` | `error`; default
    `info`. The type `LogLevel` is a `Literal` in `settings.py`, like
    `SearchMode`.
  - `ARCHON_LOG_FORMAT`: `console` | `json`; default `console`. Type
    `LogFormat`, same place.
- Logs go to standard error. Standard output stays for a command's own
  output (the ingestion report), so `archon-ingest > report.txt` captures
  only the report.
- Outside libraries' log records, and Python warnings (`warnings.warn`),
  are rendered by the same formatter, so the stream has one format.
- An unexpected exception in an entry point, once logging is configured, is
  logged as one `crashed` event at `error` level with its traceback, then the
  process exits with status 1, as it does today. The entry point's `main()`
  catches it in a `try` (no `sys.excepthook`: no global state to undo).
  Ctrl+C keeps its own one-line handling.
- Settings that fail validation (a bad `.env` value, a bad
  `ARCHON_LOG_LEVEL`) fail before logging exists, so they behave as today: a
  plain Python traceback naming the setting, status 1. structlog is never
  used before `configure_logging`, so nothing reaches standard output by
  accident.
- The ingestion's progress lines become log events (below), and its run
  carries per-book timings in those events.

## Non-goals

- Log files, rotation, or shipping logs anywhere. Standard error is the only
  destination; the owner redirects it (`2> ingest.log`) when a record is
  wanted.
- Logging inside the answering pipeline, the API or the UI. Those modules do
  not exist yet; when they are built they use `get_logger` and their own
  specs name their events. Request IDs and per-request context come then.
- Replacing Langfuse. A **trace** follows one question through the pipeline;
  a log event narrates what a command did. They stay separate.
- Changing the ingestion report, its wording, or the command's exit statuses.
- Silencing progress bars that libraries draw directly on the terminal
  (Docling's and Hugging Face's tqdm bars). They are not log records.

## What the output looks like

Console format, one line per event, colored when standard error is a
terminal and plain when it is not (piped or redirected):

```text
14:03:09 [info     ] models_loaded        device=cuda seconds=19.6
14:03:09 [info     ] ingestion_started    books_found=7
14:03:09 [info     ] book_skipped         title='Release It!'
14:03:10 [info     ] book_reading         title=DDIA
14:03:52 [info     ] book_embedding       chunks=612 title=DDIA
14:04:33 [info     ] book_stored          chunks=612 outcome=added seconds=83.1 title=DDIA
14:04:33 [warning  ] book_not_added       reason='Scanned Notes.pdf: no text found; …' title='Scanned Notes'
14:09:41 [info     ] ingestion_finished   library_book_count=6 not_added_count=1 seconds=392.4
```

The layout belongs to structlog's `ConsoleRenderer`; the builder keeps its
defaults except where this document says otherwise. The time is local and
shows hours, minutes and seconds only.

JSON format, one object per line, with at least `timestamp` (ISO 8601,
UTC), `level`, `logger` (the module name, e.g. `archon.library.ingestion`),
`event`, and the event's own fields. An exception becomes a structured
`exception` field (structlog's dict tracebacks), never a multi-line string.

## Levels

- Archon's own loggers (names under `archon`) follow `ARCHON_LOG_LEVEL`.
- Outside libraries show `warning` and above, or `error` and above when
  `ARCHON_LOG_LEVEL` is `error`: their floor is the stricter of `warning` and
  the setting. Docling and transformers are noisy at `info`; the owner's
  `debug` is for Archon's own events. Libraries that attach their own
  handlers (transformers, huggingface_hub) are routed into the shared
  formatter, so none prints in its own style.
- Python warnings arrive through the `py.warnings` logger, so they count as
  an outside library.

## Tracebacks

- Console format: Rich tracebacks, through structlog's
  `RichTracebackFormatter`, with **local variables off** (`show_locals=False`):
  Docling and model objects make locals pages long, and a local can hold book
  text.
- JSON format: structlog's dict tracebacks, no Rich.
- Rich becomes a direct dependency of Archon (today it arrives only through
  `fastapi[standard]`), because `logs.py` relies on it.

## Ingestion events

`library/ingestion.py` logs these itself, through `get_logger(__name__)`.
The `report_progress` callback parameter of `ingest_library` and
`ingest.py`'s `_write_progress` are removed: the log stream replaces them.

| Event | Level | Fields | When |
|---|---|---|---|
| `ingestion_started` | info | `books_found` | before the first removal or book |
| `book_removing` | info | `title` | a stored book whose file is gone, before its chunks are deleted |
| `book_removed` | info | `title` | after its chunks are deleted |
| `book_skipped` | info | `title` | fingerprint unchanged |
| `book_reading` | info | `title` | before Docling reads it (the step that takes minutes) |
| `book_embedding` | info | `title`, `chunks` | before embedding |
| `book_stored` | info | `title`, `chunks`, `outcome` (`added` or `replaced`), `seconds` | after its chunks are stored |
| `book_not_added` | warning | `title`, `reason`, `previous_version_kept` | when a book is rejected |
| `ingestion_finished` | info | `library_book_count`, `not_added_count`, `seconds` | after the last book |

`ingest.py` logs `models_loaded` (`device`, `seconds`) once the embedder and
the chunker are built, since that step takes about 20 seconds with no other
sign of life. To time that step alone, the chunker is built right after the
embedder, before the store is checked; the models still load before the
Qdrant check. The folder is not a field of `ingestion_started`: the run is
never given it, and the report's heading names it.

`seconds` is wall-clock time, rounded to one decimal, measured with
`time.perf_counter` by a `Stopwatch` from `logs.py`, so no other module picks a
clock. On `book_stored` it runs from `book_reading` to the
end of storing, so it is the book's whole cost.

## Events across the library and the reranker

Added at the owner's request once the logger existed: every part that does
slow or one-off work logs it. These are `debug` events, except creating
the collection, which changes the store and happens once, so it is `info`.
With the default level only the ingestion events above show; `debug` shows
where the time goes inside a book.

| Module | Event | Level | Fields |
|---|---|---|---|
| `library/books.py` | `books_folder_scanned` | debug | `books_dir`, `books_found`, `seconds` (includes fingerprinting) |
| `library/book_structure.py` | `book_structure_read` | debug | `file`, `pages`, `bookmarks`, `has_printed_page_numbers` |
| `library/chunking.py` | `book_converted` | debug | `file`, `seconds` (Docling's conversion alone) |
| `library/chunking.py` | `book_chunked` | debug | `file`, `chunks` |
| `library/embedder.py` | `embedding_model_loaded` | debug | `model`, `device`, `dimension`, `seconds` |
| `library/embedder.py` | `chunks_embedded` | debug | `chunks`, `seconds` |
| `library/store.py` | `collection_created` | info | `collection`, `embedding_model`, `dimension` |
| `library/store.py` | `book_chunks_stored` | debug | `title`, `chunks` |
| `library/store.py` | `book_chunks_deleted` | debug | `title` |
| `library/store.py` | `library_searched` | debug | `mode` (`hybrid` or `dense`), `candidates`, `seconds` |
| `answering/reranker.py` | `reranker_model_loaded` | debug | `model`, `device`, `seconds` |
| `answering/reranker.py` | `candidates_reranked` | debug | `candidates`, `kept`, `seconds` |

`file` is the PDF's file name, as in the unreadable-book messages; these
modules see a path, not a title. A question's text is never logged: the
events carry counts and times only.

## What stays as it is

The ingestion command's own messages keep their fixed wording and stay
outside the log stream, because the owner acts on them and the tests pin
them:

- the report, on standard output;
- the one-line `archon-ingest: …` messages on standard error for a startup
  error, an unknown argument and Ctrl+C;
- `--help`.

Arguments are read before logging is configured, so `--help` and an unknown
argument behave exactly as today.

## Code architecture

- `logs.py` is a new top-level module in its own layer, between `library`
  and `settings`: library, answering, tracing and the entry points may import
  it; it may import only `settings` (for `LogLevel` and `LogFormat`).
  The layers contract in `pyproject.toml` becomes
  `entry points → answering | tracing → library → logs → settings`.
- A protected contract: only `archon.logs` imports `structlog`. Rich is used
  only through structlog's traceback formatter, and import-linter cannot
  protect a module that nothing imports.
- `logs.py` takes its level and format as arguments; it never calls
  `get_settings()`.
- `configure_logging` may be called more than once in one process (tests
  do); each call replaces the previous configuration instead of adding a
  second handler.
- The parent design's stack table gains a "Logging: structlog (Rich
  tracebacks)" row, its layer table and wrapper table gain `logs.py`, and
  `CLAUDE.md`'s dependency line gains the new layer.

## Vocabulary

`CONTEXT.md` gains, in the quality side table:

| Term | Meaning | Avoid |
|---|---|---|
| **Log event** | One thing a command reports while it works: an event name plus named fields, written to standard error. | log message, print |

and **Trace** keeps "log" in its Avoid column.

## Testing

- `logs.py`, with real structlog (no mocks), writing to a captured standard
  error:
  - console format renders an event and its fields on one line;
  - JSON format renders one parseable object per event, with `timestamp`,
    `level`, `logger` and `event`;
  - an Archon `debug` event appears only at level `debug`;
  - an outside library's `info` record is hidden and its `warning` shown,
    in the same format as Archon's events;
  - a `warnings.warn` call comes out as a log event;
  - an exception in JSON format becomes a structured `exception` field;
  - calling `configure_logging` twice leaves one handler.
- Ingestion tests assert on events with `structlog.testing.capture_logs`
  instead of the progress callback: one test per row of the events table,
  including `outcome` and the `seconds` field being present.
- `ingest.py` tests: logs go to standard error and the report alone to
  standard output. The tests for startup errors, Ctrl+C and `--help` keep
  their assertions on the command's own line, but look for it as the last
  line of standard error, since log events (`models_loaded`) may come
  before it.
- `tests/conftest.py` resets structlog's and the root logger's configuration
  around every test, like it resets `get_settings()`.

## Decisions made without the owner

The owner asked for this spec without further questions, so these are my
calls; each is cheap to change:

- **Standard error only, no log file.** A redirect gives a file.
- **Outside libraries at `warning` and up**, regardless of the level setting.
- **Startup errors, Ctrl+C and the report stay plain text**, outside the log
  stream.
- **Rich tracebacks without local variables.**
- **Event names are snake_case identifiers**, not sentences, so JSON is easy
  to filter (`jq 'select(.event == "book_not_added")'`).
- **The progress callback is removed** rather than kept beside the logger:
  two channels for the same narration would duplicate it.
- **An unexpected exception is logged as `crashed`**, so a crash looks like
  the rest of the stream (Rich traceback in the console, structured in JSON).
- **Invalid settings keep today's plain traceback**, since logging cannot be
  configured without them.
- **`ARCHON_LOG_LEVEL=error` also hides outside libraries' warnings.**
