# Archon settings — design (plan Task 1)

Parent design: `docs/superpowers/specs/2026-12-11-archon-rag-design.md`.
Plan task: `docs/superpowers/plans/2026-12-11-archon-rag.md`, "Task 1: Settings
and test scaffolding". The parent design and the plan still apply in full.
This document narrows them for the first module that gets built.

## Intent

Every tunable value in Archon lives in one place: model names, service URLs,
retrieval sizes and the switches the evaluation flips for ablations. One
`Settings` class reads them from the environment and `.env`. Because every
other layer may import it, its job is narrow: hold validated values and do
nothing else.

Done means:

- an entry point can call `get_settings()` and get a complete, validated,
  immutable object;
- a newcomer can copy `.env.example` to `.env` and see every key with its
  default and purpose;
- tests never pick up the developer's own `.env` or shell variables.

## Goals

- One `Settings` class (pydantic-settings) in `src/archon/settings.py`, plus
  `get_settings()`.
- The 20 fields and defaults in the plan's Task 1 table, unchanged (repeated
  below with their reasons).
- `.env.example` lists every key. A test fails when a field and the file
  disagree.
- Bad values fail at startup with pydantic's message, which names the field.
  They do not fail halfway through an ingestion or an answer.
- Test isolation that every later task inherits.

## Non-goals

- No per-layer settings classes and no nested settings groups. Twenty flat
  fields are still readable, and one class keeps the "one place" rule.
- No reading from secret managers, CLI flags or YAML.
- No check that services such as Qdrant or Ollama can be reached. That belongs
  to the entry points and `/health` (Task 14).
- No hot reload. Settings are read once per process.

## Anti-goals (a failure even if it works)

- A wrapper or a lower layer calls `get_settings()` or takes `Settings` as a
  parameter. Wrappers take plain values (parent design, "How code is
  written").
- The Langfuse secret key shows up in a log, a trace, a `repr` or an error
  message.
- A test passes or fails depending on the developer's `.env`.
- `settings.py` imports anything from Archon. It is layer 4 and imports nothing
  above it.

## Fields

The prefix is `ARCHON_`. Only the Langfuse fields keep the variable names
Langfuse itself documents, without the prefix.

| Field | Env | Default | Why it exists / who reads it |
|---|---|---|---|
| `books_dir: Path` | `ARCHON_BOOKS_DIR` | `data/books` | Where `archon-ingest` finds PDFs (git-ignored) |
| `qdrant_url: str` | `ARCHON_QDRANT_URL` | `http://localhost:6333` | Library store |
| `collection_name: str` | `ARCHON_COLLECTION_NAME` | `library` | Library store, so tests and eval can use a separate collection |
| `ollama_base_url: str` | `ARCHON_OLLAMA_BASE_URL` | `http://localhost:11434` | Chat model and judge |
| `chat_model: str` | `ARCHON_CHAT_MODEL` | `qwen3.5:9b` | Chat model |
| `context_window_tokens: PositiveInt` | `ARCHON_CONTEXT_WINDOW_TOKENS` | `16384` | Ollama's default 4096 truncates six 800-token sources plus a long answer |
| `embedding_model: str` | `ARCHON_EMBEDDING_MODEL` | `BAAI/bge-m3` | Embedder; also the tokenizer chunking measures with |
| `reranker_model: str` | `ARCHON_RERANKER_MODEL` | `BAAI/bge-reranker-v2-m3` | Reranker |
| `model_device: str` | `ARCHON_MODEL_DEVICE` | `cpu` | Embedder and reranker device; CPU because Qwen fills the 8 GB GPU |
| `chunk_max_tokens: PositiveInt` | `ARCHON_CHUNK_MAX_TOKENS` | `800` | Chunking (top of the 400–800 range) |
| `candidate_count: PositiveInt` | `ARCHON_CANDIDATE_COUNT` | `20` | Candidates retrieved before reranking (was 50; lowered by the reranker task, which measured 1–2 s per candidate on CPU) |
| `source_count: PositiveInt` | `ARCHON_SOURCE_COUNT` | `6` | Sources kept after reranking and shown to the model |
| `history_turns: NonNegativeInt` | `ARCHON_HISTORY_TURNS` | `4` | Chat turns used to condense a follow-up; `0` turns condensing off |
| `search_mode: SearchMode` | `ARCHON_SEARCH_MODE` | `"hybrid"` | Ablation switch; `type SearchMode = Literal["hybrid", "dense"]` |
| `rerank_enabled: bool` | `ARCHON_RERANK_ENABLED` | `True` | Ablation switch |
| `judge_model: str` | `ARCHON_JUDGE_MODEL` | `qwen3.5:9b` | Evaluation judge |
| `api_url: str` | `ARCHON_API_URL` | `http://localhost:8000` | Where the UI reaches the API |
| `langfuse_public_key: str \| None` | `LANGFUSE_PUBLIC_KEY` | `None` | Tracing; tracing is off when either key is missing |
| `langfuse_secret_key: SecretStr \| None` | `LANGFUSE_SECRET_KEY` | `None` | Tracing; never printed |
| `langfuse_base_url: str` | `LANGFUSE_BASE_URL` | `http://localhost:3000` | Tracing |

The integer types (`PositiveInt`, `NonNegativeInt`) are my call: they are the
plan's `int` with a lower bound. URLs stay `str`. The libraries that use them
take strings, and pydantic's URL types would append a trailing slash.

## Behaviour

- **Sources, in priority order:** environment variables, then `.env` in the
  working directory, then the defaults. Keys in `.env` that match no field are
  ignored (`extra="ignore"`), so `.env` can also hold variables for Docker
  Compose.
- **Prefix and aliases:** `env_prefix="ARCHON_"`. The Langfuse fields use
  `validation_alias`, which pydantic-settings matches without the prefix. Set
  `validate_by_name=True` so tests and the evaluation can build `Settings` by
  field name for those fields as well.
- **Immutable:** `frozen=True`. `get_settings()` returns one shared instance,
  so no caller may change it. The evaluation builds variants with
  `model_copy(update=...)`, which still works on a frozen model.
- **Cross-field rule:** `source_count <= candidate_count`. The reranker can't
  keep more sources than were retrieved. A model validator raises with a
  message that names both fields and their values.
- **`get_settings()`:** decorated with `functools.cache`, no arguments,
  returns `Settings()`. Only entry points call it; the import contracts make
  sure of that as those modules arrive.
- **Secret handling:** the secret key is a `SecretStr`, so `repr`, `str` and
  `model_dump()` show `**********`. Only `tracing.py` (Task 13) calls
  `get_secret_value()`.
- **Relative paths:** `books_dir` is resolved against the working directory.
  The commands are run from the repository root. Containers (Task 19) set
  `ARCHON_BOOKS_DIR` explicitly.

## `.env.example`

- One block per field, in the order of the table above. Each block is a
  comment line saying what the key is for, then `KEY=default`.
- Optional keys with no default are written as `KEY=` (empty). This keeps
  detect-secrets quiet and shows the key exists.
- The file starts with: "Copy to `.env` and change what you need. Environment
  variables override `.env`."

## Test scaffolding (`tests/conftest.py`)

There is one autouse fixture, `isolated_settings_environment`. It:

- deletes every `ARCHON_*` and `LANGFUSE_*` variable through `monkeypatch`;
- clears the `get_settings()` cache before and after each test.

Tests build `Settings(_env_file=None, ...)` so the real `.env` is never read.
Later tasks add their fakes and PDF builders to this file.

## Tests (`tests/test_settings.py`)

Each test is listed with what it checks.

| Test | Checks |
|---|---|
| `test_defaults_match_spec` | Every default in the Fields table (parametrized over the table) |
| `test_environment_overrides_defaults` | `ARCHON_SEARCH_MODE=dense` and `ARCHON_RERANK_ENABLED=false` are read |
| `test_langfuse_keys_are_read_without_prefix` | `LANGFUSE_PUBLIC_KEY` / `LANGFUSE_SECRET_KEY` fill the fields |
| `test_secret_key_is_hidden_when_printed` | The secret value never appears in `repr(settings)` or `str(settings)` |
| `test_unknown_search_mode_is_rejected` | `ARCHON_SEARCH_MODE=sparse` raises `ValidationError` naming `search_mode` |
| `test_counts_must_be_positive` | `candidate_count=0` raises `ValidationError` |
| `test_source_count_cannot_exceed_candidate_count` | `source_count=60, candidate_count=50` raises, and the message names both fields |
| `test_settings_are_immutable` | Assigning to a field raises |
| `test_variant_copy_changes_only_the_update` | `model_copy(update={"search_mode": "dense"})` changes that field and leaves the rest equal |
| `test_get_settings_returns_one_shared_instance` | Two calls return the same object |
| `test_env_example_documents_every_field` | The keys in `.env.example` equal the env names of all fields (alias or `ARCHON_` + name) |

The `.env.example` test finds the file through `Path(__file__)`, not the
working directory, so it passes from any directory.

## Changes outside `settings.py`

- **`CLAUDE.md`, Testing section:** add that integration tests run with
  `make test-all` (or `uv run pytest -m integration --no-cov`) and are skipped
  when their service is down.
- **No `pyproject.toml` change is needed for the layers.** `(settings)`
  already sits in the bottom layer of the contract.

## Departures from the plan's Task 1 (my calls; the owner may override)

1. **Step 1 is already done.** The setup, spec and plan are committed on
   `main`. Task 1 only creates the `feat/archon-rag` branch from `main`.
2. **`-m "not integration"` stays in the Makefile, not in pytest `addopts`.**
   With it in `addopts`, `make test-all` (`uv run pytest`) would skip the
   integration tests too, and only an explicit `-m integration` would get them
   back. `make test` already passes the flag, and the pre-push hook runs
   `make test`.
3. **Console scripts arrive with their `main()`.** `archon-ingest` is added in
   Task 8, `archon-draft-golden-set` in Task 17 and `archon-eval` in Task 18.
   An entry point that names a missing module installs a command that crashes.
   This is the same reasoning as adding each import contract with its module.
4. **fpdf2 is added by the first task whose tests build a PDF** (Task 2 or 4),
   not here. Task 1 doesn't use it.
5. **Stricter than the plan:** bounded integer types, `frozen=True`, the
   `source_count <= candidate_count` check, `validate_by_name`, and the extra
   tests above. The plan's three tests are kept, renamed or widened.

If the owner accepts 2–4, the plan's Task 1 Step 2 and the Task 8, 17 and 18
file lists get one line each in the same change.

## Gate

Task 1 is done when all of these pass on `feat/archon-rag`:

- `make check`;
- `uv run lint-imports`, with the one existing contract still passing;
- coverage of at least 80%. `settings.py` is fully covered by the tests above.
