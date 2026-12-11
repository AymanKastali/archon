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
- `make check` — the full gate: format check, ruff, ty, unit tests with
  coverage (fails under 80%); CI runs the same hooks and tests
- `make format` — format and auto-fix; `make pre-commit` — every hook, all files
- Add dependencies with `uv add <pkg>` (or `--group <name>`), so `uv.lock`
  stays authoritative.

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
- **Python 3.14 only.** Use modern syntax (PEP 695 generics, `type` aliases,
  PEP 649 deferred annotations — no `from __future__ import annotations`).

## Testing

Test-first. Unit tests mock the edges (Qdrant, Ollama, models); tests that need
running services are marked `integration` and skipped when the service is down.
