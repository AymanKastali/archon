"""Where the API keeps chats: one SQLite file holding each chat and its exchanges. Only this
module imports sqlite3."""

import sqlite3
from contextlib import closing, contextmanager
from datetime import UTC, datetime
from typing import TYPE_CHECKING

from archon.answering.answer import Answer
from archon.chats.chat import Chat, ChatSummary, Exchange, shorten_to_title

if TYPE_CHECKING:
    from collections.abc import Generator
    from pathlib import Path

# Recorded in the file so a later schema change can recognize and migrate this one.
SCHEMA_VERSION = 1
SCHEMA = f"""
CREATE TABLE IF NOT EXISTS chats (
    id INTEGER PRIMARY KEY,
    title TEXT,
    created_at TEXT NOT NULL,  -- kept for the record; the sidebar orders by updated_at
    updated_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS exchanges (
    chat_id INTEGER NOT NULL REFERENCES chats (id) ON DELETE CASCADE,
    position INTEGER NOT NULL,
    question TEXT NOT NULL,
    answer_json TEXT NOT NULL,
    asked_at TEXT NOT NULL,
    PRIMARY KEY (chat_id, position)
);
PRAGMA user_version = {SCHEMA_VERSION};
"""


class ChatStoreError(Exception):
    """The chat database cannot be opened, read or written."""


class ChatNotFoundError(Exception):
    """No chat has the given id: it was never created, or it was deleted."""


class ChatStore:
    """The saved chats, in the SQLite file at `database_path`, which it creates when missing. A
    connection is opened per call, so one store serves every thread of the API."""

    def __init__(self, database_path: Path) -> None:
        self._database_path = database_path
        database_path.parent.mkdir(parents=True, exist_ok=True)
        with self._connection() as connection:
            connection.executescript(SCHEMA)

    def list_chats(self) -> list[ChatSummary]:
        """Every chat, the most recently updated first."""
        with self._connection() as connection:
            rows = connection.execute(
                "SELECT id, title, updated_at FROM chats ORDER BY updated_at DESC, id DESC"
            ).fetchall()
        return [ChatSummary.model_validate(dict(row)) for row in rows]

    def create_chat(self) -> ChatSummary:
        """A new chat without exchanges or title."""
        created_at = _now()
        with self._connection() as connection:
            cursor = connection.execute(
                "INSERT INTO chats (title, created_at, updated_at) VALUES (NULL, ?, ?)",
                (created_at, created_at),
            )
        return ChatSummary(id=_inserted_id(cursor), title=None, updated_at=created_at)

    def get_chat(self, chat_id: int) -> Chat:
        """The chat with its exchanges, oldest first."""
        with self._connection() as connection:
            summary = _summary_of(connection, chat_id)
            rows = connection.execute(
                "SELECT question, answer_json, asked_at FROM exchanges"
                " WHERE chat_id = ? ORDER BY position",
                (chat_id,),
            ).fetchall()
        exchanges = tuple(_exchange_from(row) for row in rows)
        return Chat(**summary.model_dump(), exchanges=exchanges)

    def rename_chat(self, chat_id: int, title: str) -> ChatSummary:
        """The chat under its new title; saving later exchanges keeps that title."""
        with self._connection() as connection:
            cursor = connection.execute("UPDATE chats SET title = ? WHERE id = ?", (title, chat_id))
            _fail_if_no_chat_changed(cursor, chat_id)
            return _summary_of(connection, chat_id)

    def delete_chat(self, chat_id: int) -> None:
        """Removes the chat and its exchanges."""
        with self._connection() as connection:
            cursor = connection.execute("DELETE FROM chats WHERE id = ?", (chat_id,))
            _fail_if_no_chat_changed(cursor, chat_id)

    def save_exchange(self, chat_id: int, question: str, answer: Answer) -> None:
        """Appends the exchange, titles an untitled chat after its question and marks the chat
        updated, all in one transaction."""
        asked_at = _now()
        with self._connection() as connection:
            # Updating the chat first opens the write transaction, so the chat cannot be deleted
            # between this check and the insert.
            cursor = connection.execute(
                "UPDATE chats SET title = COALESCE(title, ?), updated_at = ? WHERE id = ?",
                (shorten_to_title(question), asked_at, chat_id),
            )
            _fail_if_no_chat_changed(cursor, chat_id)
            connection.execute(
                "INSERT INTO exchanges (chat_id, position, question, answer_json, asked_at)"
                " SELECT ?, COALESCE(MAX(position) + 1, 0), ?, ?, ?"
                " FROM exchanges WHERE chat_id = ?",
                (chat_id, question, answer.model_dump_json(), asked_at, chat_id),
            )

    @contextmanager
    def _connection(self) -> Generator[sqlite3.Connection]:
        """A connection with foreign keys on, committed when the block ends and rolled back when
        it raises; every SQLite failure becomes a ChatStoreError naming the file."""
        try:
            with closing(sqlite3.connect(self._database_path)) as connection, connection:
                connection.row_factory = sqlite3.Row
                connection.execute("PRAGMA foreign_keys = ON")
                yield connection
        except sqlite3.Error as error:
            message = f"The chat database at {self._database_path} cannot be used: {error}"
            raise ChatStoreError(message) from error


def _now() -> str:
    return datetime.now(UTC).isoformat()


def _inserted_id(cursor: sqlite3.Cursor) -> int:
    inserted_id = cursor.lastrowid
    if inserted_id is None:
        message = "SQLite returned no id for the new chat"
        raise ChatStoreError(message)
    return inserted_id


def _summary_of(connection: sqlite3.Connection, chat_id: int) -> ChatSummary:
    row = connection.execute(
        "SELECT id, title, updated_at FROM chats WHERE id = ?", (chat_id,)
    ).fetchone()
    if row is None:
        raise ChatNotFoundError(_not_found_message(chat_id))
    return ChatSummary.model_validate(dict(row))


def _fail_if_no_chat_changed(cursor: sqlite3.Cursor, chat_id: int) -> None:
    no_chat_changed = cursor.rowcount == 0
    if no_chat_changed:
        raise ChatNotFoundError(_not_found_message(chat_id))


def _not_found_message(chat_id: int) -> str:
    return f"There is no chat {chat_id}; it may have been deleted."


def _exchange_from(row: sqlite3.Row) -> Exchange:
    answer = Answer.model_validate_json(row["answer_json"])
    return Exchange(question=row["question"], answer=answer, asked_at=row["asked_at"])
