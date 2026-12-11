# Archon Settings Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build `archon.settings` (one validated, immutable `Settings` plus `get_settings()`), `.env.example`, and the test isolation every later task inherits.

**Architecture:** `settings.py` is layer 4. It imports nothing from Archon, and every layer may import it. Only entry points call `get_settings()`; everything else receives plain values. Tests never read the real `.env` or the developer's shell variables.

**Tech Stack:** Python 3.14, pydantic-settings 2.16, pydantic, pytest.

**Spec:** `docs/superpowers/specs/2026-12-11-archon-settings-design.md`. It narrows the parent design `docs/superpowers/specs/2026-12-11-archon-rag-design.md` and the parent plan's Task 1 in `docs/superpowers/plans/2026-12-11-archon-rag.md`. Read the settings spec and `CONTEXT.md` first.

## Global Constraints

- **Python 3.14 syntax:** `type SearchMode = Literal["hybrid", "dense"]` (PEP 695), no `from __future__ import annotations`.
- **Layer 4:** `settings.py` imports nothing from `archon`. The existing import-linter layers contract already places `(settings)`; do not edit it.
- **Env prefix:** `ARCHON_`. The Langfuse fields read `LANGFUSE_PUBLIC_KEY`, `LANGFUSE_SECRET_KEY` and `LANGFUSE_HOST`, without the prefix.
- **Model config:** `SettingsConfigDict(env_prefix="ARCHON_", env_file=".env", extra="ignore", frozen=True, validate_by_name=True)`.
- **Secrets:** `langfuse_secret_key` is a `SecretStr | None`, and nothing in `src/` calls `get_secret_value()` in this plan.
- **Test isolation:** tests construct `Settings(_env_file=None, ...)` and never read `.env`.
- **Clean code:** load the `clean-code` skill before writing `src/`. Names come from `CONTEXT.md`.
- **Dependencies:** none are added in this plan.
- **Gate after every task:** `uv run ruff check . && uv run ruff format --check . && uv run ty check src/ && uv run lint-imports && make test`.
- **Branch:** work on `feat/archon-rag`, created from `main`, never on `main`.

## Review Focus

1. **A developer's `.env` holds a bad value** (`ARCHON_SEARCH_MODE=sparse`), and the test suite still passes. Tests never read it (Task 1, `test_get_settings_returns_one_shared_instance` runs from `tmp_path`).
2. **Booleans from the environment** (`false`, `0`, `False`) all read as `False`, not as a non-empty string that counts as true (Task 1, `test_environment_overrides_defaults` parametrized).
3. **An empty `LANGFUSE_SECRET_KEY=`** copied verbatim from `.env.example` reads as "no key", so tracing stays off, rather than as an empty secret that turns tracing on (Task 1, `test_empty_langfuse_keys_mean_tracing_is_off`).
4. **The secret leaks through `model_dump()` or an error message.** A validation error on another field must not echo the secret (Task 1, `test_secret_key_is_hidden_when_printed`).
5. **`.env.example` drifts:** a field is added, renamed or aliased without updating the file (Task 2, `test_env_example_documents_every_field`).

---

## File Structure

```
src/archon/settings.py      SearchMode, Settings, get_settings()     (Task 1)
tests/conftest.py           isolated_settings_environment (autouse)  (Task 1)
tests/test_settings.py      Settings and get_settings() tests        (Task 1, Task 2 adds one)
.env.example                every key, its default, one-line purpose (Task 2)
CLAUDE.md                   Testing: how integration tests run       (Task 2)
docs/superpowers/plans/2026-12-11-archon-rag.md   sync with this plan (Task 2)
```

---

### Task 1: Settings module and test isolation

**Files:**
- Create: `src/archon/settings.py`, `tests/conftest.py`, `tests/test_settings.py`

**Interfaces:**
- Consumes: nothing.
- Produces (every later task relies on these names):
  - `type SearchMode = Literal["hybrid", "dense"]`
  - `class Settings(BaseSettings)` with the 20 fields below
  - `get_settings() -> Settings`, wrapped in `@functools.cache` and taking no arguments
  - In `tests/conftest.py`: the autouse fixture `isolated_settings_environment`

| Field | Type | Env | Default |
|---|---|---|---|
| `books_dir` | `Path` | `ARCHON_BOOKS_DIR` | `Path("data/books")` |
| `qdrant_url` | `str` | `ARCHON_QDRANT_URL` | `"http://localhost:6333"` |
| `collection_name` | `str` | `ARCHON_COLLECTION_NAME` | `"library"` |
| `ollama_base_url` | `str` | `ARCHON_OLLAMA_BASE_URL` | `"http://localhost:11434"` |
| `chat_model` | `str` | `ARCHON_CHAT_MODEL` | `"qwen3.5:9b"` |
| `context_window_tokens` | `PositiveInt` | `ARCHON_CONTEXT_WINDOW_TOKENS` | `16384` |
| `embedding_model` | `str` | `ARCHON_EMBEDDING_MODEL` | `"BAAI/bge-m3"` |
| `reranker_model` | `str` | `ARCHON_RERANKER_MODEL` | `"BAAI/bge-reranker-v2-m3"` |
| `model_device` | `str` | `ARCHON_MODEL_DEVICE` | `"cpu"` |
| `chunk_max_tokens` | `PositiveInt` | `ARCHON_CHUNK_MAX_TOKENS` | `800` |
| `candidate_count` | `PositiveInt` | `ARCHON_CANDIDATE_COUNT` | `50` |
| `source_count` | `PositiveInt` | `ARCHON_SOURCE_COUNT` | `6` |
| `history_turns` | `NonNegativeInt` | `ARCHON_HISTORY_TURNS` | `4` |
| `search_mode` | `SearchMode` | `ARCHON_SEARCH_MODE` | `"hybrid"` |
| `rerank_enabled` | `bool` | `ARCHON_RERANK_ENABLED` | `True` |
| `judge_model` | `str` | `ARCHON_JUDGE_MODEL` | `"qwen3.5:9b"` |
| `api_url` | `str` | `ARCHON_API_URL` | `"http://localhost:8000"` |
| `langfuse_public_key` | `str \| None` | `LANGFUSE_PUBLIC_KEY` (`validation_alias`) | `None` |
| `langfuse_secret_key` | `SecretStr \| None` | `LANGFUSE_SECRET_KEY` (`validation_alias`) | `None` |
| `langfuse_host` | `str` | `LANGFUSE_HOST` (`validation_alias`) | `"http://localhost:3000"` |

- [ ] **Step 1: Create the branch**

```bash
git switch main && git pull --ff-only && git switch -c feat/archon-rag
```

- [ ] **Step 2: Write the isolation fixture** (`tests/conftest.py`)

`isolated_settings_environment` is autouse. Through `monkeypatch`, it deletes every environment variable that starts with `ARCHON_` or `LANGFUSE_`. It calls `get_settings.cache_clear()` before the test runs and again after it, in teardown.

- [ ] **Step 3: Write the failing tests** (`tests/test_settings.py`)

```python
DEFAULTS = [
    ("books_dir", Path("data/books")),
    ("qdrant_url", "http://localhost:6333"),
    ("collection_name", "library"),
    ("ollama_base_url", "http://localhost:11434"),
    ("chat_model", "qwen3.5:9b"),
    ("context_window_tokens", 16384),
    ("embedding_model", "BAAI/bge-m3"),
    ("reranker_model", "BAAI/bge-reranker-v2-m3"),
    ("model_device", "cpu"),
    ("chunk_max_tokens", 800),
    ("candidate_count", 50),
    ("source_count", 6),
    ("history_turns", 4),
    ("search_mode", "hybrid"),
    ("rerank_enabled", True),
    ("judge_model", "qwen3.5:9b"),
    ("api_url", "http://localhost:8000"),
    ("langfuse_public_key", None),
    ("langfuse_secret_key", None),
    ("langfuse_host", "http://localhost:3000"),
]

@pytest.mark.parametrize(("field", "expected"), DEFAULTS)
def test_defaults_match_spec(field, expected):
    assert getattr(Settings(_env_file=None), field) == expected

def test_every_field_has_a_default_under_test():
    assert {field for field, _ in DEFAULTS} == set(Settings.model_fields)

@pytest.mark.parametrize("false_text", ["false", "False", "0"])
def test_environment_overrides_defaults(monkeypatch, false_text):
    monkeypatch.setenv("ARCHON_SEARCH_MODE", "dense")
    monkeypatch.setenv("ARCHON_RERANK_ENABLED", false_text)
    monkeypatch.setenv("ARCHON_CANDIDATE_COUNT", "30")
    settings = Settings(_env_file=None)
    assert settings.search_mode == "dense"
    assert settings.rerank_enabled is False
    assert settings.candidate_count == 30

def test_langfuse_keys_are_read_without_prefix(monkeypatch):
    monkeypatch.setenv("LANGFUSE_PUBLIC_KEY", "pk-test")
    monkeypatch.setenv("LANGFUSE_SECRET_KEY", "sk-test")
    settings = Settings(_env_file=None)
    assert settings.langfuse_public_key == "pk-test"
    assert settings.langfuse_secret_key.get_secret_value() == "sk-test"

def test_empty_langfuse_keys_mean_tracing_is_off(monkeypatch):
    monkeypatch.setenv("LANGFUSE_PUBLIC_KEY", "")
    monkeypatch.setenv("LANGFUSE_SECRET_KEY", "")
    settings = Settings(_env_file=None)
    assert settings.langfuse_public_key is None
    assert settings.langfuse_secret_key is None

def test_secret_key_is_hidden_when_printed(monkeypatch):
    monkeypatch.setenv("LANGFUSE_SECRET_KEY", "sk-very-secret")
    settings = Settings(_env_file=None)
    for text in (repr(settings), str(settings), str(settings.model_dump())):
        assert "sk-very-secret" not in text
    monkeypatch.setenv("ARCHON_SEARCH_MODE", "sparse")
    with pytest.raises(ValidationError) as error:
        Settings(_env_file=None)
    assert "sk-very-secret" not in str(error.value)

def test_unknown_search_mode_is_rejected(monkeypatch):
    monkeypatch.setenv("ARCHON_SEARCH_MODE", "sparse")
    with pytest.raises(ValidationError, match="search_mode"):
        Settings(_env_file=None)

@pytest.mark.parametrize("field", ["candidate_count", "source_count", "chunk_max_tokens", "context_window_tokens"])
def test_counts_must_be_positive(field):
    with pytest.raises(ValidationError, match=field):
        Settings(_env_file=None, **{field: 0})

def test_history_turns_may_be_zero():
    assert Settings(_env_file=None, history_turns=0).history_turns == 0

def test_source_count_cannot_exceed_candidate_count():
    with pytest.raises(ValidationError) as error:
        Settings(_env_file=None, candidate_count=50, source_count=60)
    assert "source_count" in str(error.value)
    assert "candidate_count" in str(error.value)

def test_settings_are_immutable():
    settings = Settings(_env_file=None)
    with pytest.raises(ValidationError):
        settings.search_mode = "dense"

def test_variant_copy_changes_only_the_update():
    settings = Settings(_env_file=None)
    variant = settings.model_copy(update={"search_mode": "dense"})
    assert variant.search_mode == "dense"
    assert variant.model_dump(exclude={"search_mode"}) == settings.model_dump(exclude={"search_mode"})

def test_get_settings_returns_one_shared_instance(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)  # no .env here: the developer's file is never read
    assert get_settings() is get_settings()
```

- [ ] **Step 4: Run** `uv run pytest tests/test_settings.py -v --no-cov`. Expected: it FAILS with `ModuleNotFoundError: No module named 'archon.settings'`.

- [ ] **Step 5: Implement `src/archon/settings.py`**

Load the `clean-code` skill first. The settings spec fixes these points; the implementer writes the rest:

- The fields come from the table above, and the config comes from Global Constraints.
- The Langfuse fields use `Field(default=..., validation_alias="LANGFUSE_...")`.
- An empty string for either Langfuse key becomes `None`. Do this with one `field_validator(..., mode="before")` covering both fields.
- `source_count <= candidate_count` is checked by one `model_validator(mode="after")`. It raises `ValueError` with the text `f"source_count ({self.source_count}) cannot exceed candidate_count ({self.candidate_count})"`.
- `get_settings()` returns `Settings()`.
- Comments only where a reason isn't obvious. For example, why `context_window_tokens` exists: Ollama's default context of 4096 tokens truncates the sources.

- [ ] **Step 6: Run** `uv run pytest tests/test_settings.py -v --no-cov`. Expected: all tests PASS.

- [ ] **Step 7: Run the gate** (Global Constraints). Expected: all green, coverage at least 80%, and `settings.py` at 100%.

- [ ] **Step 8: Commit**

```bash
git add src/archon/settings.py tests/conftest.py tests/test_settings.py
git commit -m "feat: settings"
```

---

### Task 2: `.env.example`, testing notes and plan sync

**Files:**
- Create: `.env.example`
- Modify: `tests/test_settings.py`, `CLAUDE.md` (Testing section), `docs/superpowers/plans/2026-12-11-archon-rag.md`

**Interfaces:**
- Consumes: `Settings.model_fields` (Task 1).
- Produces: `.env.example`, which the parent plan's Task 19 README quick start copies with `cp .env.example .env`.

- [ ] **Step 1: Write the failing test** (append it to `tests/test_settings.py`)

```python
ENV_EXAMPLE = Path(__file__).parent.parent / ".env.example"

def test_env_example_documents_every_field():
    lines = ENV_EXAMPLE.read_text().splitlines()
    keys = [line.split("=", 1)[0] for line in lines if "=" in line and not line.startswith("#")]
    expected = [field.validation_alias or f"ARCHON_{name.upper()}"
                for name, field in Settings.model_fields.items()]
    assert keys == expected  # same keys, same order as the fields
```

- [ ] **Step 2: Run** `uv run pytest tests/test_settings.py::test_env_example_documents_every_field -v --no-cov`. Expected: it FAILS with `FileNotFoundError`.

- [ ] **Step 3: Write `.env.example`**

The file starts with this header: `# Copy to .env and change what you need. Environment variables override .env.` Then it has one block per field, in field order. Each block is a `#` comment saying what the key is for, followed by `KEY=default`. The Langfuse keys are written as `LANGFUSE_PUBLIC_KEY=` and `LANGFUSE_SECRET_KEY=`, and their comment says tracing stays off until both are set. The booleans are written as `true`.

- [ ] **Step 4: Run** the test from Step 2. Expected: it PASSES. Then run `uv run prek run detect-secrets --all-files`. Expected: it passes with no new findings.

- [ ] **Step 5: Update `CLAUDE.md`, Testing section**

Add one line: integration tests run with `make test-all` (or `uv run pytest -m integration --no-cov`) and are skipped when their service is down.

- [ ] **Step 6: Sync the parent plan** (`docs/superpowers/plans/2026-12-11-archon-rag.md`)

Make these changes. They are the settings spec's "Departures" 1–4.

- **Task 1:** replace its body with one line: "Done by `docs/superpowers/plans/2026-12-11-archon-settings.md`." Keep the fields table as is, because later tasks link to it.
- **Task 2, Files:** add "`uv add --group test fpdf2` (first use: `make_pdf`)."
- **Task 8, Files:** add "`pyproject.toml`: `[project.scripts] archon-ingest = "archon.ingest:main"`."
- **Task 17, Files:** add "`pyproject.toml`: `archon-draft-golden-set = "archon.evaluation.draft:main"`."
- **Task 18, Files:** add "`pyproject.toml`: `archon-eval = "archon.evaluation.run:main"`."
- **Wherever the plan says to add `-m "not integration"` to pytest `addopts`:** delete that part. The Makefile's `test` target already passes the flag.

- [ ] **Step 7: Run the gate.** Expected: all green.

- [ ] **Step 8: Commit**

```bash
git add .env.example tests/test_settings.py CLAUDE.md docs/superpowers/plans/2026-12-11-archon-rag.md docs/superpowers/specs/2026-12-11-archon-settings-design.md docs/superpowers/plans/2026-12-11-archon-settings.md
git commit -m "feat: document every setting in .env.example"
```
