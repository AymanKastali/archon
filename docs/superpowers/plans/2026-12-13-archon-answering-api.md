# Answering graph, tracing and API Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Connect the answering parts into a streamed LangGraph pipeline, trace it with Langfuse,
and serve it over FastAPI with Server-Sent Events.

**Architecture:** `answering/graph.py` runs condense → retrieve → rerank → generate → assemble.
Nodes write stage and token events through LangGraph's stream writer, and `stream_answer` turns
the run into `AnswerEvent`s, ending in one `final` or `error`. `tracing.py` returns Langfuse
callbacks, and `api.py` streams the events as SSE.

**Tech Stack:** LangGraph 1.3, langchain-core 1.9, Langfuse 5.3, FastAPI 0.167 (`fastapi.sse`),
Python 3.14.

**Spec:** `docs/superpowers/specs/2026-12-13-archon-answering-api-design.md` (parent plan Tasks 12–14).

## Global Constraints

- Each outside library lives only in its wrapper module: `langgraph` → `answering.graph`,
  `langfuse` → `tracing`, `fastapi` → `api`, `ollama`/`langchain_ollama` →
  `answering.chat_model`. Add protected import contracts for the first three.
- Only entry points (`api`) call `get_settings()`.
- Unit tests never contact Qdrant, Ollama or Langfuse, and never load models.
- The error sentences are exactly as the spec's table gives them.
- One clean-code review of the whole change before the single commit. One PR with auto-merge.

## Review Focus

1. Condense returns an empty string → the question is used (`test_empty_condense_reply_falls_back_to_question`).
2. Ollama fails at generate after condense succeeded → one error event (`test_ollama_down_yields_error_event` fails in generate).
3. Empty library / unmatched books → `final` with coverage *not covered* (`test_empty_library_yields_not_covered_answer`).
4. A client disconnects mid-stream → no error log. `stream_answer` re-raises `asyncio.CancelledError` / `GeneratorExit` and never turns them into an `ErrorEvent`; the generic handler catches `Exception` only.
5. Reranking does not block the loop → nodes call sync parts through `asyncio.to_thread`. This is checked by reading the code; there is no timing test.

---

### Task 1: Events, services, Ollama failure messages, graph

**Files:**
- Create: `src/archon/answering/events.py`, `src/archon/answering/services.py`,
  `src/archon/answering/graph.py`, `tests/answering/test_services.py`, `tests/answering/test_graph.py`
- Modify: `src/archon/answering/chat_model.py`, `tests/answering/test_chat_model.py`,
  `pyproject.toml` (contract "Only graph imports langgraph")

**Interfaces:**
- Produces:
  - `StageEvent(stage: Stage)`, `TokenEvent(text: str)`, `FinalEvent(answer: Answer)` and
    `ErrorEvent(message: str)`. Each is frozen and has `kind: Literal[...]` defaulting to
    `"stage"`, `"token"`, `"final"` or `"error"`.
  - `type AnswerEvent = Annotated[StageEvent | TokenEvent | FinalEvent | ErrorEvent, Field(discriminator="kind")]`.
  - `AnsweringServices`, `build_answering_services(settings) -> AnsweringServices`.
  - `chat_model_failure_message(error: Exception, model_name: str, base_url: str) -> str | None`.
  - `build_answering_graph(services) -> CompiledStateGraph`.
  - `stream_answer(graph, question, history, books, callbacks=()) -> AsyncIterator[AnswerEvent]`.
    The graph carries its services, so `stream_answer` reads the settings from them for the error
    sentences. The builder decides how (for example, a closure or `graph.services`). Recorded as a
    ruling.

- [ ] **Step 1: Write the failing tests.** Fakes:
  - `GenericFakeChatModel(messages=iter([...]))`, whose streamed chunks are split on spaces;
  - `FakeEmbedder` and `FakeReranker` from conftest;
  - a `FakeStore` with a recorded `search(...)` that returns fixed candidates or raises;
  - a chat model whose `ainvoke`/`astream` raises.

  Tests in `test_graph.py`:
  - `test_events_arrive_in_stage_order`: the kinds are
    `stage(searching), stage(reranking), stage(writing), token…, final`.
  - `test_follow_up_is_condensed_first`: the first event is `stage(condensing)`, and the store
    receives the condensed text.
  - `test_tokens_concatenate_to_final_text`
  - `test_rerank_disabled_keeps_fusion_order`
  - `test_rerank_disabled_skips_reranking_stage`
  - `test_history_turns_zero_skips_condensing`
  - `test_only_last_history_turns_reach_condense`: `history_turns=2`, 4 turns; only the last 2
    reach the condense message.
  - `test_empty_condense_reply_falls_back_to_question`
  - `test_empty_library_yields_not_covered_answer`
  - `test_book_filter_reaches_store`
  - `test_library_unreachable_yields_error_event`: the message equals
    `"The library is not reachable at http://localhost:6333; start Qdrant with: docker compose up -d qdrant"`.
  - `test_ollama_down_yields_error_event`: the model raises `ConnectionError` during
    generation; the last event is
    `ErrorEvent("Ollama is not reachable at http://localhost:11434; start it with: ollama serve")`.
  - `test_model_not_pulled_yields_error_event`: `ollama.ResponseError("model not found", 404)`.
  - `test_unexpected_failure_yields_generic_error_event`: `RuntimeError` gives
    `"The answer failed: RuntimeError. The API log has the details."`.

  Test in `test_services.py`:
  - `test_build_answering_services_passes_settings_to_each_part`: monkeypatch
    `TextEmbedder`, `LibraryStore.connect`, `Reranker` and `build_chat_model` in `services` to
    record their arguments.

  Test in `test_chat_model.py`:
  - `test_failure_message_ignores_other_errors`: `ValueError` gives `None`, and `ResponseError`
    with status 500 gives `None`.
- [ ] **Step 2: Run** `uv run pytest tests/answering -m "not integration" --no-cov -q`.
  Expected: the tests fail with ImportError.
- [ ] **Step 3: Implement.**
  - Nodes call `embed_question`, `search` and `rerank` via `asyncio.to_thread`.
  - `generate` uses `get_stream_writer()`.
  - `stream_answer` uses `astream(stream_mode=["custom", "values"], config={"callbacks": [...], "run_name": "answer"})`.
  - Failures are caught as `Exception`, logged with `_log.exception` for the generic case only,
    and yield one `ErrorEvent`.
- [ ] **Step 4: Run** the same command. Expected: all pass. Then run `uv run lint-imports`.
  Expected: every contract is kept.

### Task 2: Tracing and the Langfuse stack

**Files:**
- Create: `src/archon/tracing.py`, `tests/test_tracing.py`
- Modify: `docker-compose.yml`, `.env.example`, `tests/test_settings.py`, `pyproject.toml`
  (contract "Only tracing imports langfuse")

**Interfaces:** Produces `tracing_callbacks(public_key: str | None, secret_key: SecretStr | None,
base_url: str) -> list[BaseCallbackHandler]`.

- [ ] **Step 1: Write the failing tests.**
  - `test_no_keys_means_no_callbacks`: either key `None` gives `[]` and no client is built.
  - `test_keys_produce_langfuse_handler`: `Langfuse` is monkeypatched to record its kwargs, which
    must be `public_key`, `secret_key` (the plain value) and `base_url`. The list holds one
    `CallbackHandler`.
  - `test_langfuse_client_built_once`: two calls with the same keys build one client.
  - `test_env_example_documents_every_field`: change it to compare only the lines above
    `# compose`. Every key below that line starts with `LANGFUSE_INIT_` or is a known compose
    secret.
- [ ] **Step 2: Run** `uv run pytest tests/test_tracing.py tests/test_settings.py --no-cov -q`.
  Expected: FAIL.
- [ ] **Step 3: Implement** `tracing.py`. Add the Langfuse v3 services from the official compose
  file to `docker-compose.yml`:
  - pinned major tags;
  - ports on `127.0.0.1`;
  - secrets read as `${VAR:-official default}`;
  - `LANGFUSE_INIT_*` from `.env`.

  Then add the `# compose` block to `.env.example`.
- [ ] **Step 4: Run** the tests again and `docker compose config -q`. Expected: the tests pass
  and the compose file is valid.

### Task 3: FastAPI service

**Files:**
- Create: `src/archon/api.py`, `tests/test_api.py`
- Modify: `Makefile` (`api` target), `pyproject.toml` (contract "Only api imports fastapi")

**Interfaces:** Produces `create_app(services: AnsweringServices | None = None) -> FastAPI`,
module-level `app`, and `AskRequest`.

- [ ] **Step 1: Write the failing tests** with `TestClient(create_app(fake_services))` (as a
  context manager, so the lifespan runs):
  - `test_ask_streams_stage_token_final_events`
  - `test_events_carry_their_kind_as_sse_event_name`: each `event:` line matches the `kind` in
    its `data`.
  - `test_ask_rejects_empty_question` (422)
  - `test_books_lists_indexed_titles` (sorted)
  - `test_books_answers_503_when_library_unreachable`
  - `test_health_needs_no_services`: `create_app()` with no services, without entering the
    lifespan, so `/health` returns 200.
  - `test_ollama_down_yields_error_event`: the final SSE event is `error`.
- [ ] **Step 2: Run** `uv run pytest tests/test_api.py --no-cov -q`. Expected: FAIL.
- [ ] **Step 3: Implement** `api.py` and `make api`.
- [ ] **Step 4: Run** the tests, then `make check`. Expected: all hooks pass.

### Finish

- [ ] Run the clean-code-reviewer on the whole uncommitted change, and fix what it finds.
- [ ] Manual check, if Ollama and the library are up: `make api`, then
  `curl -N -X POST localhost:8000/ask -H 'content-type: application/json' -d '{"question":"What is replication?"}'`.
- [ ] Commit `feat: answering graph, Langfuse tracing and FastAPI /ask with SSE`, push, open the
  PR, and run `gh pr merge --auto --merge --delete-branch`.
