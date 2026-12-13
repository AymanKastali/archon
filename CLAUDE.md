# Archon

Local RAG assistant answering backend-engineering questions from the owner's
reference books, with citations. Portfolio project: the code is read by
reviewers, so each pipeline stage stays a small, named, readable unit.

- **Design (source of truth for scope and stack):** `docs/superpowers/specs/2026-12-11-archon-rag-design.md`.
  Read it before planning or adding a feature; a change of stack or scope
  updates that doc in the same change.
- **Vocabulary:** `CONTEXT.md`. Name modules, classes, functions, tests and
  prompt wording with its terms.

## Commands

Run everything through `make` (wrapping uv; `make help` lists targets).

- `make install` — sync all dependency groups and install the git hooks (prek)
- `make check` — the full gate, identical to CI: every hook in
  `.pre-commit-config.yaml` (the single source of truth for checks) on all
  files. Commit stage: format, ruff, ty, bandit, import-linter, lock, secrets,
  workflow lint. Push
  stage: unit tests with coverage (fails under 80%) and the dependency audit
  (locally only when `uv.lock` or `pyproject.toml` changed; CI always runs it).
  Add a new check as a hook there, never as a separate CI step.
- `make format` — format and auto-fix
- Add dependencies with `uv add <pkg>` (or `--group <name>`), so `uv.lock`
  stays authoritative.

## Workflow

- **One spec and plan per group of parent-plan tasks**, not one per task. The
  remaining groups: 15 (UI, saved chats), 16–18
  (evaluation), 19 (containers, README).
- **One PR per group, one commit per PR where practical**, with one
  clean-code review of the whole change before that commit.
- **The owner reviews every PR before it merges.** Open the PR, wait for CI,
  then hand it over and stop; never merge or enable auto-merge yourself. Once
  the owner has merged it, switch to `main`, pull and delete the branch
  locally and on the remote.

## Rules that are easy to get wrong

- **References come from chunk locations, never from model output.** The model
  emits `[n]` citations only; the app maps them to sources and drops any `n`
  it did not provide.
- **General knowledge is always labeled** as the general-knowledge section and
  carries no citations.
- **Books are copyrighted:** PDFs live in `data/books/` (git-ignored). Tests use
  tiny generated fixtures, never real book text.
- **8 GB VRAM:** Qwen3.5-9B fills the GPU. Embedder and reranker default to CPU
  through settings; never hard-code a device.
- **Qwen3.5 thinking mode stays off** (`reasoning=False` on the chat model);
  `/no_think` prompt tags no longer work on Qwen3.5.
- **Provider-neutral LLM access:** go through LangChain chat-model interfaces so
  Ollama can be swapped for vLLM or a cloud API by configuration.
- **Settings** come from one pydantic-settings class reading `.env`;
  `.env.example` documents every key.
- **Dependencies point down:** `entrypoints/` (`api`, `ui`, `ingest`, and
  `evaluation` to come; never importing each other) → `chats` → `answering` |
  `tracing` → `library` → `logs` → `settings`, enforced by import-linter
  (`[tool.importlinter]` in `pyproject.toml`). A new top-level module gets a
  layer there, a new entry point goes in `entrypoints/`; fix a broken contract
  by moving code, not by loosening it. The spec's "Code architecture" holds the rest: each outside
  library only in its wrapper, only entry points call `get_settings()`,
  `build_answering_services()` builds the answering parts.
- **Every outside service sits behind a `Protocol`** (library store, embedder,
  reranker, chat store): callers name the interface, the implementation lives in
  a module named after its technology (`qdrant_store.py`) next to its interface,
  and is built only by a package's `services.py` (`library/`, `answering/`) or,
  for the chat store, the API. A new service gets an interface the same way; a
  store's interface gets a contract test suite every implementation runs. The chat model's interface is LangChain's `BaseChatModel`.
- **Python 3.14 only.** Use modern syntax (PEP 695 generics, `type` aliases,
  PEP 649 deferred annotations — no `from __future__ import annotations`).

## Testing

Test-first. Unit tests mock the edges (Qdrant, Ollama, models); tests that need
running services are marked `integration` and skipped when the service is down.
`make test` skips them; run them with `make test-all` (or
`uv run pytest -m integration --no-cov`). Tests that need only Qdrant are also
marked `qdrant`: `make test-qdrant` runs them before each push and in CI. CI
starts a Qdrant service, so there they fail instead of skipping. Tests never read `.env`: build
`Settings(_env_file=None, ...)`; `tests/conftest.py` runs every test in a
temporary directory and clears `ARCHON_*` and `LANGFUSE_*` variables and the
`get_settings()` cache around it.
