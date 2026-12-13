# Archon chat UI and saved chats — design

Covers parent-plan Task 15 (`docs/superpowers/plans/2026-12-11-archon-rag.md`),
grown in scope by the owner: chats are saved by the API and listed in the
sidebar, where the owner can reopen, rename and delete them.

## Why

The owner asks backend-engineering questions in the middle of real work, reads
a long answer, then opens the cited book page to check it. Two needs shape this
UI:

- **Where to look must be exact.** Every reference shows book › chapter ›
  section and the printed pages, always visible, never behind a click.
- **Nothing from outside the books may pass for book text.** The
  general-knowledge section is set apart on its own tinted background.

The owner follows up inside a conversation ("and how does that compare to the
outbox pattern?") and comes back to old chats days later. So chats outlive a
page reload and an app restart.

## Goals

- A Streamlit chat page that streams the answer as it is written, then shows
  the finished answer with its references and coverage.
- Saved chats: a sidebar list of past chats, a "New chat" button, rename and
  delete.
- Follow-up questions use the chat's earlier exchanges, loaded by the API.
- A readable error message for every failure the owner can hit: API down,
  Ollama down, Qdrant down, chat deleted.

## Non-goals

- Several users, logins, or sharing chats.
- Searching across chats, exporting chats, or editing a question already
  asked.
- Regenerating an answer, or a stop button during streaming.
- Opening the cited PDF page from the UI.
- Remembering the book selection per chat. The selection applies to the next
  question only.
- Schema migrations. The database starts at version 1 (see "Storage").

## Anti-goals

- **A chat holding half an answer.** An exchange is saved only when its answer
  is final. A failed, interrupted or cancelled answer leaves the chat as it
  was.
- **References or citations from model output.** The UI only renders the
  `Answer` the API assembled (existing rule).
- **The UI reaching past HTTP.** It never opens the database, never loads
  models, Qdrant or LangGraph (existing rule, enforced by import-linter).

## Vocabulary (add to `CONTEXT.md`)

| Term | Meaning | Avoid |
|---|---|---|
| **Chat** | A titled, saved conversation: the exchanges asked in it, in order. | conversation, thread, session |
| **Exchange** | One question asked in a chat together with its final answer; the unit a chat saves. | turn (a chat turn is one message), message, entry |
| **Chat title** | A chat's name in the sidebar: its first question, shortened, until the owner renames it. | name, label |

`ChatTurn` keeps its meaning: one message (`user` or `assistant`) of the
history handed to the answering graph. The API builds the history from a
chat's exchanges, two chat turns per exchange: the question, then the answer
text.

## How it fits the architecture

A new package `archon/chats/` between the entry points and `answering/`:

```
src/archon/chats/
  chat.py    Chat, ChatSummary, Exchange, ChatQuestion, NewChatTitle, shorten_to_title()
  store.py          ChatStore (the interface), ChatNotFoundError, ChatStoreError
  sqlite_store.py   SqliteChatStore, the SQLite implementation (the sqlite3 wrapper)
```

- `chat.py` holds Pydantic models only. It imports `Answer` from
  `answering/answer.py`.
- **The chat store is an interface** (owner's request, so another database can
  replace SQLite with a new implementation and no other change): `ChatStore`
  is a `typing.Protocol` in `store.py`, with the errors every implementation
  raises. `SqliteChatStore` in `sqlite_store.py` implements it and is the only
  module that imports `sqlite3`. The API types everything against `ChatStore`;
  `_chat_store_from_settings()` is the one place that picks the
  implementation. The store tests are a contract suite run against every
  implementation in a list, plus SQLite-only tests for its file.
- Layers inside `chats/`: `sqlite_store` → `store` → `chat`.
- Layers contract: add a `(chats)` line between the entry points and
  `(answering) | (tracing)`.
- Protected contract: "Only the chat store imports sqlite3", if import-linter
  can protect a standard-library module with `include_external_packages`.
  **Builder:** verify that it can. If it can't, record that in a comment beside
  the contracts, as is already done for Rich.
- UI forbidden contract: the plan's list, plus `archon.chats.store` and
  `archon.chats.sqlite_store`. The UI may
  import `archon.chats.chat`, `archon.answering.answer` and
  `archon.answering.events`.

### Data models (`chats/chat.py`)

All of them are frozen.

- `Exchange`: `question: str`, `answer: Answer`, `asked_at: datetime`.
- `ChatSummary`: `id: int`, `title: str | None`, `updated_at: datetime`.
  - `title` is `None` until the first exchange is saved; the UI then shows
    "New chat".
  - `updated_at` is when the chat was created, or when its last exchange was
    saved.
- `Chat`: the summary's fields plus `exchanges: tuple[Exchange, ...]`.
- `ChatQuestion`: the `/ask` body. It has `chat_id: int`,
  `question: str = Field(min_length=1)` and
  `books: tuple[str, ...] | None = None`, where `None` means every book.
- `NewChatTitle`: `title: str`. It is stripped, must be 1 to 120 characters, and
  a blank title is rejected.
- `shorten_to_title(question: str) -> str`:
  - collapses whitespace;
  - keeps at most 60 characters;
  - cuts at the last word boundary and appends `…` when it shortens.

### The asked question

`AskedQuestion` (question, history, books) stays what the answering graph
takes, and `stream_answer` does not change. The HTTP body becomes
`ChatQuestion`. The `/ask` route:

1. Loads the chat. If it doesn't exist, it returns **404 before any stream
   starts**.
2. Turns its exchanges into chat turns.
3. Builds the `AskedQuestion` and streams the events as today.

The graph already keeps only the last `history_turns` chat turns. The default
of 4 means the last two exchanges; that meaning is unchanged. `CONTEXT.md`'s
"Asked question" row still holds.

## API

`api.py` builds one `ChatStore` at startup from the settings, next to the
answering services. `create_app` takes an optional `ChatStore` for tests, the
same way it takes services.

| Route | Does | Returns |
|---|---|---|
| `GET /chats` | List chats, most recently updated first | `list[ChatSummary]` |
| `POST /chats` | Create an empty chat | `201`, `ChatSummary` |
| `GET /chats/{id}` | One chat with its exchanges in order | `Chat`, or 404 |
| `PATCH /chats/{id}` | Rename (`NewChatTitle` body) | `ChatSummary`, 404, or 422 |
| `DELETE /chats/{id}` | Delete the chat and its exchanges | `204`, or 404 |
| `POST /ask` | Body `ChatQuestion`; answer and save | SSE as today, or 404 before streaming |

How `/ask` saves:
- Only once the `final` event arrives does the route save the exchange (the
  question and the final `Answer`), and only then does it send the `final`
  event.
- Saving a chat's first exchange sets its title to
  `shorten_to_title(question)` when the title is still `None`. A renamed chat
  keeps its name.
- The chat's `updated_at` moves to the save time.
- If the chat was deleted while its answer was being written, the save raises
  `ChatNotFoundError`. The route logs it and still sends the `final` event, so
  the owner reads the answer, which simply isn't kept.
- A database failure during the save becomes the stream's `error` event, with
  a readable sentence naming the database file.
- A client that disconnects is noticed only when the server next writes, and
  condensing, search and reranking write little. So before saving, the route
  checks `request.is_disconnected()` and skips the save if the client is gone.
  This makes a reload mid-answer save nothing in practice, without a
  watchdog task. A disconnect in the instant between that check and the save
  can still keep the exchange (accepted for one user).

The store is synchronous: `sqlite3` is fast for one user. The `/ask` generator
calls it through `asyncio.to_thread`, and the plain chat routes are sync
`def`, which FastAPI runs in its thread pool.

## Storage (`chats/sqlite_store.py`)

- **SQLite** through the standard library's `sqlite3`, chosen with the owner.
  It's one user's data on one machine: no server, no new dependency, and one
  file to keep on a volume in Task 19.
- **New setting:** `chat_database_path: Path = Path("data/archon.db")`, read
  from `ARCHON_CHAT_DATABASE_PATH`. Document it in `.env.example`.
  `data/*` is already git-ignored.
- `SqliteChatStore(database_path: Path)`:
  - creates the parent folder and the schema on construction
    (`CREATE TABLE IF NOT EXISTS`);
  - sets `PRAGMA user_version = 1`;
  - opens a connection per operation, with `PRAGMA foreign_keys = ON`, so it's
    safe across FastAPI's threads.
- Schema:

  ```sql
  chats(id INTEGER PRIMARY KEY, title TEXT, created_at TEXT NOT NULL, updated_at TEXT NOT NULL)
  exchanges(chat_id INTEGER NOT NULL REFERENCES chats(id) ON DELETE CASCADE,
            position INTEGER NOT NULL, question TEXT NOT NULL,
            answer_json TEXT NOT NULL, asked_at TEXT NOT NULL,
            PRIMARY KEY (chat_id, position))
  ```

  - Times are UTC ISO-8601.
  - `answer_json` is `Answer.model_dump_json()`, read back with
    `Answer.model_validate_json`. The computed `label` in the JSON is ignored
    on read.
- Methods:
  - `list_chats() -> list[ChatSummary]`
  - `create_chat() -> ChatSummary`
  - `get_chat(chat_id) -> Chat`
  - `rename_chat(chat_id, title) -> ChatSummary`
  - `delete_chat(chat_id) -> None`
  - `save_exchange(chat_id, question, answer) -> None`: one transaction that
    appends at the next position, titles an untitled chat and updates
    `updated_at`.
  - Each method that names a chat raises `ChatNotFoundError` when it doesn't
    exist.
- **Known limit:** a stored answer is read back with today's `Answer` and
  `Location` models. A later breaking change to those models needs a
  migration, which is not built now.

## UI (`ui.py`)

The Streamlit script is the entry point. The logic that can be tested without
Streamlit sits in small functions in the same module. The UI talks to
`settings.api_url` with `httpx`.

**Sidebar, top to bottom:**
1. A **New chat** button.
2. A **Books** multiselect of `/books`, all selected by default. The filter is
   sent only when it is narrowed. If `/books` fails, show a short warning and
   ask across every book.
3. The **chat list** from `GET /chats`, most recent first; untitled chats show
   "New chat".
   - The open chat is marked.
   - Each row has a `⋯` popover with **Rename** (a text field and a Save
     button) and **Delete** (asks "Delete this chat?" with a confirm button).
   - Deleting the open chat returns to a new chat.

**Which chat is open:**
- It's kept in the URL as `?chat=<id>`, so a reload or a bookmark reopens the
  same chat.
- **New chat** clears it. No chat is created until the first question is
  sent: the UI then calls `POST /chats`, sets `?chat=`, and asks.
- An unknown or deleted id in the URL shows a short notice and a new chat.
  The same happens when `/ask` answers 404 because the chat was deleted in
  another tab: the notice says the question was not asked, and the owner
  asks it again in the new chat.

**The conversation:**
- Each saved exchange is rendered with `st.chat_message`: the question as the
  user, the answer as the assistant.
- An answer is rendered from its `Answer` like this:
  - the **book part** as Markdown;
  - the **general-knowledge part**, if any, under its heading in a tinted
    callout (builder's call: `st.info`, or a styled container that works in
    both light and dark themes), so it can't be read as book text;
  - **References**: one line each, `[n] label`, where the label already holds
    book › chapter › section and the printed pages;
  - a **coverage** badge: *covered* green, *partially covered* orange,
    *not covered* red.
- `Answer` gets the split itself as two properties in `answer.py`:
  `book_part` and `general_knowledge_part` (`str | None`). Today assembly
  writes the heading line as `## <GENERAL_KNOWLEDGE_HEADING>`. That line's
  constant (`GENERAL_KNOWLEDGE_HEADING_LINE`) moves from `assembly.py` to
  `answer.py`, so assembly and the split share it.

**While an answer streams:**
- An `st.status` shows the current stage: "Rewriting the question",
  "Searching the books", "Reranking", "Writing". Stage names are the UI's
  copy.
- A placeholder grows with the token text.
- On `final`, the streamed text is replaced by the rendered `Answer`, and the
  chat list's order and title refresh.
- On `error`, `st.error(message)` is shown. Nothing is saved, so after a
  reload the question isn't there; the owner asks again.
- If the API can't be reached, show "Can't reach the Archon API at {api_url}.
  Is it running?"

**Reading the stream:**
- `read_answer_events(lines: Iterable[str]) -> Iterator[AnswerEvent]`, as the
  parent plan specifies.
- It's a pure parser over `event:` and `data:` lines: it skips `:` keep-alive
  comments and validates each `data` with the `AnswerEvent` union.

## Testing

Test-first, as always.
- **The chat store:** real SQLite in the test's temporary directory:
  - create, list order, get with exchanges in order;
  - rename;
  - delete cascades to exchanges;
  - the first exchange titles the chat, and a renamed chat keeps its title;
  - `ChatNotFoundError` for each method;
  - an `Answer` round-trip through JSON;
  - reopening the same file keeps the chats.
- `shorten_to_title`: short question unchanged, long question cut at a word
  with `…`, whitespace collapsed.
- **API:** the existing fake services plus a `ChatStore` in the temporary
  directory:
  - every `/chats` route, including 404s and the 422 for a blank rename;
  - `/ask` saves the exchange on `final` and not on `error`;
  - `/ask` sends the stored history to the graph;
  - `/ask` returns 404 for an unknown chat;
  - `/ask` skips the save when the client has disconnected;
  - a chat deleted mid-answer still yields `final`.
- `Answer.book_part` / `general_knowledge_part`: with and without the
  general-knowledge section.
- **UI:**
  - the plan's `read_answer_events` tests;
  - `AppTest` with `httpx` mocked (`respx` in the test group if used): an
    error event is shown; a final answer shows references and coverage; a
    saved chat from `?chat=` is rendered; the API being down shows the
    readable message.
- **Manual check before the PR:**
  - run `uv run fastapi run src/archon/api.py` and
    `uv run streamlit run src/archon/ui.py`;
  - ask a real question, then a follow-up;
  - reload: the chat is there;
  - rename it and delete it;
  - stop Ollama and see the readable error.

## Docs to update in the same change

- `CONTEXT.md`: Chat, Exchange, Chat title.
- The RAG design doc: chats in the scope, the stack table and the code
  architecture; `chats/` in the layers; the UI's allowed imports.
- `.env.example`: `ARCHON_CHAT_DATABASE_PATH`.
- `CLAUDE.md`: the "Dependencies point down" line gains `chats`.

## Calls I made (owner, check these)

- Chat titles come from the first question, shortened to 60 characters. No
  model call is needed, and they can be renamed.
- The sidebar is ordered by last activity, not by creation.
- No chat is created until its first question is sent. An empty chat exists
  only when that first answer failed, and it shows as "New chat".
- The open chat lives in the URL, so a reload reopens it.
- `history_turns` still counts messages, so the default 4 means the last two
  exchanges.
- The book selection isn't saved with the chat.
- If you switch chats or reload while an answer is streaming, the answer is
  dropped: the API checks the connection before saving. In the rare case the
  reload lands in the instant before the save, the exchange is kept.
- A database failure on the plain `/chats` routes answers 503 with a readable
  detail, as `/books` does for Qdrant.
