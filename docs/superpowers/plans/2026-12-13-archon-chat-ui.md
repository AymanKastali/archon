# Chat UI and Saved Chats Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** A Streamlit chat that streams answers from `/ask`, with chats saved by the API in SQLite and listed, renamed and deleted from the sidebar.

**Architecture:** A new `archon/chats/` package (models + a `sqlite3` wrapper) sits between the entry points and `answering/`. The API owns the `ChatStore`: it loads a chat's history for `/ask` and saves the exchange on `final`. `ui.py` talks to the API over HTTP only.

**Tech Stack:** Python 3.14, FastAPI (built-in SSE), stdlib `sqlite3`, Pydantic 2, Streamlit (`AppTest`), httpx, respx (tests).

**Spec:** `docs/superpowers/specs/2026-12-13-archon-chat-ui-design.md`

## Global Constraints

- Only `archon.chats.store` imports `sqlite3`; only `archon.api` imports FastAPI; the UI imports from `archon` only `settings`, `logs`, `chats.chat`, `answering.answer`, `answering.events`.
- An exchange is saved only on `final`, and only if `await request.is_disconnected()` is false.
- `shorten_to_title`: whitespace collapsed, at most 60 characters, cut at a word boundary + `…`.
- `NewChatTitle.title`: stripped, 1–120 characters.
- Setting `chat_database_path: Path = Path("data/archon.db")`, env `ARCHON_CHAT_DATABASE_PATH`.
- Times UTC ISO-8601; `PRAGMA user_version = 1`; `PRAGMA foreign_keys = ON` per connection.
- Untitled chats show "New chat". Stage copy: condensing "Rewriting the question", searching "Searching the books", reranking "Reranking", writing "Writing".
- API unreachable copy: "Can't reach the Archon API at {api_url}. Is it running?"
- Clean code (`clean-code` skill) for `src/`; one clean-code review of the whole change before the single commit; one PR; the owner merges.

## Change after review

At the owner's request the chat store became an interface: `ChatStore` (a `Protocol`) in `chats/store.py` with its errors, `SqliteChatStore` in `chats/sqlite_store.py`, store tests split into a contract suite run per implementation (`tests/chats/test_chat_store_contract.py`) and SQLite-only tests (`tests/chats/test_sqlite_chat_store.py`). Task 3 below describes the code before that split.

## Review Focus

1. A chat deleted between loading and saving: `/ask` still sends `final` and logs — test in Task 4.
2. A client gone before `final`: nothing saved — test in Task 4 (patch `Request.is_disconnected`).
3. An answer with only a general-knowledge part (empty book part): the split returns `book_part == ""` — test in Task 1.
4. The `/books` call failing in the UI: a warning, asking still works across every book — AppTest in Task 5.
5. A `?chat=` id that no longer exists: a notice and a new chat, no crash — AppTest in Task 5.

---

### Task 1: Answer parts

**Files:** Modify `src/archon/answering/answer.py`, `src/archon/answering/assembly.py`; Test `tests/answering/test_answer.py`.

**Interfaces:**
- Produces: `GENERAL_KNOWLEDGE_HEADING_LINE` in `answer.py` (moved from `assembly.py`); `Answer.book_part -> str` and `Answer.general_knowledge_part -> str | None` (plain `@property`, not computed fields, so they don't enter the JSON).

- [ ] Tests: `test_answer_without_general_knowledge_is_all_book_part` (`general_knowledge_part is None`, `book_part == text`); `test_answer_splits_at_general_knowledge_heading` (text `"Book [1].\n\n## <HEADING>\n\nGeneral."` → `"Book [1]."`, `"General."`); `test_answer_with_only_general_knowledge_has_empty_book_part`.
- [ ] Run → FAIL (no attribute). Implement: partition `text` at the heading line where it starts a line; strip both parts. Assembly imports the constant.
- [ ] Run `uv run pytest tests/answering -q` → PASS.

### Task 2: Chat models and setting

**Files:** Create `src/archon/chats/__init__.py`, `src/archon/chats/chat.py`, `tests/chats/test_chat.py`; Modify `src/archon/settings.py`, `.env.example`, `tests/test_settings.py` (defaults table).

**Interfaces:**
- Produces (all frozen): `Exchange(question: str, answer: Answer, asked_at: datetime)`; `ChatSummary(id: int, title: str | None, updated_at: datetime)`; `Chat(ChatSummary)` + `exchanges: tuple[Exchange, ...]` with `history() -> tuple[ChatTurn, ...]` (per exchange: user question, assistant `answer.text`); `ChatQuestion(chat_id: int, question: str = Field(min_length=1), books: tuple[str, ...] | None = None)`; `NewChatTitle(title: str)` (strip, 1–120); `shorten_to_title(question: str) -> str`; constant `TITLE_MAX_CHARACTERS = 60`.

- [ ] Tests: `test_short_question_is_its_own_title`; `test_long_question_is_cut_at_a_word_with_ellipsis` (result ≤ 60 chars, ends `…`, no partial word); `test_title_collapses_whitespace`; `test_rename_strips_and_rejects_blank`; `test_rename_rejects_over_120_characters`; `test_chat_history_alternates_question_and_answer`; settings default `("chat_database_path", Path("data/archon.db"))`.
- [ ] Run → FAIL. Implement; add `ARCHON_CHAT_DATABASE_PATH=data/archon.db` with a comment to `.env.example` (Edit tool). Add `(chats)` layer line in `pyproject.toml` between entry points and `(answering) | (tracing)`.
- [ ] Run `uv run pytest tests/chats tests/test_settings.py -q` → PASS.

### Task 3: Chat store

**Files:** Create `src/archon/chats/store.py`, `tests/chats/test_store.py`; Modify `pyproject.toml` (contracts).

**Interfaces:**
- Produces: `ChatNotFoundError(Exception)` (message names the id); `ChatStore(database_path: Path)` with `list_chats() -> list[ChatSummary]` (by `updated_at` desc, then id desc), `create_chat() -> ChatSummary`, `get_chat(chat_id: int) -> Chat`, `rename_chat(chat_id: int, title: str) -> ChatSummary`, `delete_chat(chat_id: int) -> None`, `save_exchange(chat_id: int, question: str, answer: Answer) -> None`. Database errors propagate as `sqlite3.Error`, re-raised as `ChatStoreError(Exception)` whose message names the file — so callers never import `sqlite3`.

- [ ] Tests (real file in `tmp_path`): `test_new_store_creates_folder_and_schema`; `test_created_chat_is_untitled_and_listed`; `test_chats_list_most_recently_updated_first`; `test_saved_exchanges_come_back_in_order` (an `Answer` with a reference round-trips equal); `test_first_exchange_titles_the_chat`; `test_renamed_chat_keeps_its_title_after_first_exchange`; `test_delete_removes_chat_and_exchanges`; `test_unknown_chat_raises_not_found` (parametrized over get/rename/delete/save); `test_reopened_store_keeps_chats`; `test_unreadable_database_raises_store_error` (path is a directory).
- [ ] Run → FAIL. Implement; connection per operation via a private context manager that commits and closes; `save_exchange` in one transaction (next position = `COALESCE(MAX(position), -1) + 1`). Add protected contract "Only the chat store imports sqlite3" (if import-linter rejects a stdlib module, record a comment like Rich's instead).
- [ ] Run `uv run pytest tests/chats -q` and `uv run lint-imports` → PASS.

### Task 4: API chat routes and `/ask`

**Files:** Modify `src/archon/api.py`, `tests/test_api.py`.

**Interfaces:**
- Consumes: Task 2 models, Task 3 store, `stream_answer(graph, AskedQuestion, callbacks)`.
- Produces: `create_app(services: AnsweringServices | None = None, chat_store: ChatStore | None = None)`; routes per spec table; 404 detail = the `ChatNotFoundError` message; 503 detail = the `ChatStoreError` message. Save-failure error event message = the `ChatStoreError` message.

- [ ] Tests (fixture `client` gains `ChatStore(tmp_path / "chats.db")`; existing `/ask` tests post a `chat_id` from `POST /chats`): `test_create_and_list_chats`; `test_get_chat_returns_saved_exchanges`; `test_rename_chat`; `test_rename_rejects_blank_title` (422); `test_delete_chat` (204, then 404); `test_unknown_chat_is_404` (get/patch/delete); `test_ask_unknown_chat_is_404_before_streaming`; `test_ask_saves_exchange_on_final` (chat has 1 exchange, title from question); `test_ask_saves_nothing_on_error` (Ollama down); `test_ask_sends_stored_history_to_graph` (record the chat model's messages: second ask includes first question and answer); `test_ask_saves_nothing_when_client_disconnected` (monkeypatch `Request.is_disconnected` → True); `test_chat_deleted_mid_answer_still_ends_with_final` (store fake whose `save_exchange` raises `ChatNotFoundError`).
- [ ] Run → FAIL. Implement: `_Answering` gains `chat_store`; `/ask` loads the chat up front (raises 404 before the generator), builds `AskedQuestion(question, chat.history(), books)`, holds back `FinalEvent` until saved via `asyncio.to_thread`.
- [ ] Run `uv run pytest tests/test_api.py -q` → PASS.

### Task 5: Streamlit chat

**Files:** Create/replace `src/archon/ui.py`, `tests/test_ui.py`; Modify `pyproject.toml` (forbidden contract from the parent plan + `archon.chats.store`; `respx` in the test group via `uv add --group test respx`).

**Interfaces:**
- Consumes: routes from Task 4; `Answer.book_part` / `general_knowledge_part`; `AnswerEvent`.
- Produces: `read_answer_events(lines: Iterable[str]) -> Iterator[AnswerEvent]`; the script (`main()` run at import under Streamlit).

- [ ] Tests: `test_read_answer_events_parses_all_event_types`; `test_read_answer_events_ignores_keepalive_comments`; AppTest with respx: `test_error_event_is_shown`; `test_final_answer_shows_references_and_coverage`; `test_saved_chat_from_url_is_rendered`; `test_unknown_chat_in_url_shows_notice`; `test_api_down_shows_readable_message`; `test_books_failure_still_lets_you_ask`.
- [ ] Run → FAIL. Implement per spec "UI". Escape `$` in rendered Markdown. Coverage badge colors: green / orange / red.
- [ ] Run `uv run pytest tests/test_ui.py -q` → PASS.

### Task 6: Docs, gate, review, commit

- [ ] `CONTEXT.md`: Chat, Exchange, Chat title rows. RAG design doc: chats in scope, stack table (SQLite), architecture layers and UI imports. `CLAUDE.md` dependency line gains `chats`. Parent plan File Structure gains `chats/`.
- [ ] `make check` → all hooks pass.
- [ ] Manual check per spec "Testing".
- [ ] clean-code-reviewer on the uncommitted change; fix; `make check`.
- [ ] One commit `feat: Streamlit chat with saved chats`, push, open PR, wait for CI, hand over (no merge).
