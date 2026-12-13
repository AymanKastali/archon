# Archon answering graph, tracing and API — design (plan Tasks 12–14)

Parent design: `docs/superpowers/specs/2026-12-11-archon-rag-design.md`
("Answering a question", "Streaming and coverage", "Observability", "Code
architecture"). Plan tasks: `docs/superpowers/plans/2026-12-11-archon-rag.md`,
Tasks 12, 13 and 14. Parts this builds on: answer model and assembly
(`2026-12-13-archon-answer-design.md`), prompts and chat model
(`2026-12-13-archon-prompts-design.md`). Vocabulary: `CONTEXT.md`.

The parent design and plan still apply; this document narrows them and records
where it departs from them. The parent design already made the owner's
decisions (SSE on `/ask`, self-hosted Langfuse, one trace per question, readable
error events). Every other decision below is *my call*.

## Intent

Tasks 1–11 built every part of answering a question, but nothing connects
them. This group connects them, makes each answer visible as a trace, and
puts it behind HTTP:

- **Graph (Task 12):** a LangGraph pipeline that turns a question, its chat
  history and an optional book selection into a stream of events: stage
  progress, answer tokens as the model writes them, then the assembled
  `Answer`.
- **Tracing (Task 13):** when Langfuse keys are set, each question becomes
  one trace with a span per step.
- **API (Task 14):** FastAPI serves that stream as Server-Sent Events, so the
  Streamlit UI (Task 15) and the evaluation (Tasks 16–18) have one way in.

Done means: with Qdrant, Ollama and the library running, `make api` starts
the service. `curl -N -X POST localhost:8000/ask -d '{"question": "..."}'`
then prints `stage` events, then `token` events, then one `final` event with
references and coverage. With the Langfuse keys set, one trace appears with
spans for condense, retrieve, rerank and generate.

## Goals

- `answering/events.py`: the stream's event models.
- `answering/services.py`: the one place that builds the answering parts
  from `Settings`.
- `answering/graph.py`: the graph and `stream_answer`, the single function
  every caller (API, evaluation) uses to answer a question.
- `tracing.py`: Langfuse callbacks, or none when the keys are unset.
- `api.py`: `POST /ask`, `GET /books`, `GET /health`.
- `docker-compose.yml`: the Langfuse stack next to Qdrant.
- Import contracts: only `graph` imports `langgraph`, only `tracing` imports
  `langfuse`, only `api` imports `fastapi`.

## Non-goals

- **The chat UI** (Task 15), **evaluation** (Tasks 16–18), **containers for
  Archon's own services** (Task 19). Here the API runs on the host.
- **Several questions at once.** The app has one user. Two simultaneous
  questions both run, and they share the GPU and take longer.
- **Authentication, rate limits, CORS.** The API binds to localhost.
- **Persisting conversations.** The client sends the history with each
  question.
- **Retrying failed calls.** A failure ends the stream with one `error`
  event; the owner asks again.
- **Resuming a stream after a dropped connection** (no SSE `id` / `retry`).

## Interface

### `answering/events.py`

As the parent plan says: `type Stage = Literal["condensing", "searching",
"reranking", "writing"]`, frozen Pydantic models `StageEvent(stage)`,
`TokenEvent(text)`, `FinalEvent(answer: Answer)`, `ErrorEvent(message: str)`,
and `type AnswerEvent = StageEvent | TokenEvent | FinalEvent | ErrorEvent`.

*My call:* each event model also has a `kind: Literal["stage", "token",
"final", "error"]` field with a fixed default. The API uses it as the SSE
`event` name, and a client (the UI, the evaluation) parses `data` back into
the right model with one discriminated union. Without it the client would
have to guess the type from the fields.

### `answering/services.py`

As the parent plan says: the frozen dataclass `AnsweringServices(store,
embedder, reranker, chat_model, settings)`, and `build_answering_services(settings)
-> AnsweringServices`, which builds each part with the arguments listed in
Task 12. Building it loads both models (this takes seconds); it contacts
neither Qdrant nor Ollama.

### `answering/graph.py`

- `class AnsweringState(TypedDict)`: `question`, `history`, `books`,
  `standalone_question`, `candidates`, `sources`, `answer_text`, `answer`.
- `build_answering_graph(services: AnsweringServices) -> AnsweringGraph`:
  `condense → retrieve → rerank → generate → assemble`, a straight line. The
  parent plan returned the bare `CompiledStateGraph`. *My call:* a frozen
  `AnsweringGraph(compiled, settings)` wraps it, because the failure messages
  name settings (Ollama's URL, the model), and it keeps LangGraph's types out
  of the API.
- `async def stream_answer(graph, asked_question: AskedQuestion, callbacks:
  Sequence[BaseCallbackHandler] = ()) -> AsyncIterator[AnswerEvent]`.
  `AskedQuestion(question: str (min_length=1), history: list[ChatTurn] = [],
  books: list[str] | None = None)` lives in `answering/answer.py` and is also
  the `/ask` body, so the question's three parts travel together.

**Nodes** (each writes its `StageEvent` first, except assemble):

| Node | Stage | Does |
|---|---|---|
| `condense` | `condensing` | No history, or `history_turns == 0`: the standalone question is the question, and the node writes no stage event. Otherwise it sends the last `history_turns` turns through `condense_messages` with one `ainvoke` and strips the reply. An empty reply falls back to the question. |
| `retrieve` | `searching` | `embedder.embed_question(standalone)`, then `store.search(standalone, vector, candidate_count, search_mode, books)`. |
| `rerank` | `reranking` | With `rerank_enabled`, `reranker.rerank(standalone, candidates, keep=source_count)`. Otherwise it takes the first `source_count` candidates and writes no stage event, because nothing is reranked. It numbers the sources from 1 in rank order. |
| `generate` | `writing` | `chat_model.astream(answer_messages(standalone, sources))`. Each non-empty chunk becomes a `TokenEvent` through LangGraph's stream writer, and `answer_text` is their concatenation. |
| `assemble` | — | `assemble_answer(answer_text, sources)`. |

Notes:
- The parent plan wrote every stage event unconditionally. Skipping
  `reranking` when reranking is off is *my call*: a progress line for a step
  that does not run would mislead.
- `history_turns` counts turns (`ChatTurn`s), not exchanges. That matches its
  `.env.example` description.
- The answer prompt gets the standalone question, not the raw follow-up, so
  the model sees a question that makes sense on its own.

**Blocking work runs off the event loop** (*my call*, not in the parent
plan). Embedding, searching and reranking are synchronous; reranking 20
candidates on CPU takes 20–40 s. Each node runs them through
`asyncio.to_thread`, so while one question is answered the API still serves
`/health` and streams tokens to the client without stalls.

**`stream_answer`** runs `graph.astream(..., stream_mode=["custom", "values"],
config={"callbacks": list(callbacks), "run_name": "answer"})`. It yields each
custom event as it arrives, then a `FinalEvent` built from the last state's
`answer`. The run name gives the trace a readable title.

**Failures become one `ErrorEvent`, raised nowhere** (*my call*; the parent
plan put this mapping in the API). `stream_answer` catches the failure and
yields one `ErrorEvent`, and the stream ends there. Every caller then gets the
same sentences: the API passes the event on, and the evaluation records the
question as failed. The sentences:

| Failure | Message |
|---|---|
| `LibraryUnreachableError` (Qdrant down) | `The library is not reachable at {qdrant_url}; start Qdrant with: docker compose up -d qdrant`, worded by the store; the graph and `/books` pass it on as it is |
| Ollama not running (`ConnectionError` from the Ollama client) | `Ollama is not reachable at {ollama_base_url}; start it with: ollama serve` |
| Model not pulled (Ollama `ResponseError`, status 404) | `Model {chat_model} is not pulled; run: ollama pull {chat_model}` |
| Anything else | `The answer failed: {exception type name}. The API log has the details.` It also logs the traceback with `get_logger`. |

Recognising the two Ollama failures needs the `ollama` package's error type (now a direct dependency, imported only by `chat_model.py`).
So `chat_model.py`, the one module that knows Ollama, exposes
`chat_model_failure_message(error: Exception, model_name: str, base_url: str)
-> str | None`. The graph asks it, and gets `None` for any failure that is not
Ollama's. LangChain wraps neither error (checked against `langchain-ollama`
1.2 and `ollama`'s client: a refused connection raises the built-in
`ConnectionError`).

Tokens already streamed before a failure stay with the client. The `error`
event tells the client the answer is incomplete.

### Library store changes (from the builder check)

Before this group, only `ensure_collection` (ingestion) turned a down Qdrant
into `LibraryUnreachableError`, and a search before the first ingestion failed
with Qdrant's 404. Both now behave the way answering needs:
- `search` and `indexed_books` raise `LibraryUnreachableError` when Qdrant
  does not answer.
- Before the first ingestion (no collection), `search` finds nothing and
  `indexed_books` is empty. A question then ends in a *not covered* answer,
  not an error.

The answering path does not check that the collection was built with the
configured embedding model: ingestion already refuses a mismatched collection.

A client that disconnects mid-answer stops the Ollama stream. A rerank already
running in its thread finishes and its result is dropped; with one user, that
is enough.

### `tracing.py`

`tracing_callbacks(public_key: str | None, secret_key: SecretStr | None,
base_url: str) -> list[BaseCallbackHandler]`:

- If either key is `None`, it returns `[]` and builds no Langfuse client.
- Otherwise it builds `Langfuse(public_key=..., secret_key=...,
  base_url=...)` once per process (`functools.cache` keyed on the three
  values) and returns `[langfuse.langchain.CallbackHandler()]`.

The parameter is `base_url`, not the plan's `host`: Langfuse 5 deprecates
`host`. The setting follows: `langfuse_base_url`, read from
`LANGFUSE_BASE_URL` (Langfuse's own name for it).

LangGraph passes the callbacks to every node. Each node then becomes a span
under one trace named `answer`, and the chat-model calls inside condense and
generate carry token counts and latency.

Langfuse sends spans in the background. The API process lives long enough
for them to go out; a short script must call `get_client().flush()` before it
exits. The manual check below does that.

### `docker-compose.yml`

Langfuse's official `docker-compose.yml` now runs the v4 server, which
Langfuse SDK 5 expects; the parent plan's "v3" predates it. Add its
`langfuse-web`, `langfuse-worker`, `postgres`, `clickhouse`, `redis` and
`minio`. Leave out the optional AI gateway and every optional setting.
- Every published port is bound to `127.0.0.1`.
- Image tags are pinned the way Qdrant's is.
- The official file marks some secrets `# CHANGEME`. They come from `.env`
  with the official defaults as fallbacks, which is safe because nothing
  listens beyond localhost.
- On the first start Langfuse creates an `archon` organisation and project.
  The project's keys are `LANGFUSE_PUBLIC_KEY` and `LANGFUSE_SECRET_KEY`, the
  same pair Archon sends traces with, so the environment file holds one key
  pair. The login is `LANGFUSE_INIT_USER_EMAIL` and
  `LANGFUSE_INIT_USER_PASSWORD`.
- `.env.example` documents the compose-only keys under a `# compose` block.
  A test checks that the settings keys above that block match `Settings`, and
  that every key in it is used by `docker-compose.yml`.

### `api.py`

As the parent plan says: `create_app(services: AnsweringServices | None =
None) -> FastAPI` and a module-level `app = create_app()`.
- When `services` is `None`, the lifespan runs `configure_logging` and
  `build_answering_services(get_settings())`. Importing `api` loads nothing.
- The lifespan builds the graph and the tracing callbacks once and keeps
  them on `app.state`.

Routes:

- `POST /ask`, body `AskedQuestion` (see the graph above). It answers with
  FastAPI's built-in `fastapi.sse.EventSourceResponse` (no `sse-starlette`
  dependency). Each event is sent as `ServerSentEvent(event=event.kind,
  data=event)`.
- `GET /books` returns the sorted titles from `store.indexed_books()`. If
  Qdrant is down it answers 503 with the same "library is not reachable"
  sentence.
- `GET /health` returns `{"status": "ok"}`. It contacts nothing, so it
  answers even while Ollama or Qdrant is down.

`make api` runs `uv run uvicorn archon.api:app --host 127.0.0.1 --port 8000`
(*my call*). Task 19 wraps it in a container.

## Testing

Unit tests only mock the edges, as the project's testing rules say:
- `GenericFakeChatModel` from `langchain_core`
- a fake embedder, store and reranker
- the Langfuse client, monkeypatched
- `TestClient` with fake services

The tests are those named in the parent plan's Tasks 12–14, plus these:

- **Graph:**
  - `test_rerank_disabled_skips_reranking_stage`
  - `test_history_turns_zero_skips_condensing`
  - `test_only_last_history_turns_reach_condense`
  - `test_empty_condense_reply_falls_back_to_question`
  - `test_library_unreachable_yields_error_event`
  - `test_ollama_down_yields_error_event`
  - `test_model_not_pulled_yields_error_event`
  - `test_unexpected_failure_yields_generic_error_event`
- **Chat model:** `test_failure_message_ignores_other_errors`.
- **API:**
  - `test_events_carry_their_kind_as_sse_event_name`
  - `test_books_answers_503_when_library_unreachable`
  - `test_health_needs_no_services`
- **Tracing:** `test_langfuse_client_built_once`.

Manual check before the PR:
1. `docker compose up -d`.
2. `make api`.
3. Ask one question with `curl`.
4. Open `http://localhost:3000` and see one trace named `answer` with four
   node spans.

## Review Focus

The cases a person meets that are easy to get wrong:
1. A follow-up whose condense reply is empty, or is the model answering
   instead of rewriting.
2. Ollama going down between the condense call and the generate call.
3. An empty library, or a book selection that matches no indexed title: the
   stream must still end in a `final` answer that is *not covered*, never
   hang.
4. A client that disconnects mid-answer: the graph run is cancelled, and no
   error is logged as if the app had failed.
5. Reranking blocking the event loop: `/health` must answer while a question
   is being reranked.
