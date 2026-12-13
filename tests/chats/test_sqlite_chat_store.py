"""What the SQLite chat store adds to the contract: its file on disk."""

import re
from typing import TYPE_CHECKING

import pytest

from archon.answering.answer import Answer, Coverage
from archon.chats.sqlite_store import SqliteChatStore
from archon.chats.store import ChatStoreError

if TYPE_CHECKING:
    from pathlib import Path


def test_new_store_creates_folder_and_database(tmp_path: Path) -> None:
    database_path = tmp_path / "data" / "archon.db"

    SqliteChatStore(database_path)

    assert database_path.is_file()


def test_reopened_store_keeps_chats(tmp_path: Path) -> None:
    database_path = tmp_path / "archon.db"
    chat_id = SqliteChatStore(database_path).create_chat().id
    SqliteChatStore(database_path).save_exchange(
        chat_id,
        "What is a leader?",
        Answer(text="Leaders replicate.", references=[], coverage=Coverage.NOT_COVERED),
    )

    reopened_chat = SqliteChatStore(database_path).get_chat(chat_id)

    assert len(reopened_chat.exchanges) == 1


def test_unusable_database_raises_store_error(tmp_path: Path) -> None:
    database_path = tmp_path / "archon.db"
    database_path.mkdir()  # a folder where the file should be

    with pytest.raises(ChatStoreError, match=re.escape("archon.db")):
        SqliteChatStore(database_path)
