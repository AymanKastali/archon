import re
from typing import TYPE_CHECKING, Any

import pytest

from archon.answering.answer import Answer, Coverage, Reference
from archon.chats.store import ChatNotFoundError, ChatStore, ChatStoreError
from archon.library.locations import Location

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

UNKNOWN_CHAT_ID = 999


def make_answer(text: str = "Leaders replicate [1].") -> Answer:
    location = Location(
        book_title="DDIA",
        page_start=170,
        page_end=172,
        printed_page_start="151",
        printed_page_end="153",
        chapter="5. Replication",
        section="Leaders and Followers",
    )
    return Answer(
        text=text,
        references=[Reference(number=1, location=location)],
        coverage=Coverage.COVERED,
    )


@pytest.fixture
def store(tmp_path: Path) -> ChatStore:
    return ChatStore(tmp_path / "data" / "archon.db")


def test_new_store_creates_folder_and_database(tmp_path: Path) -> None:
    database_path = tmp_path / "data" / "archon.db"

    ChatStore(database_path)

    assert database_path.is_file()


def test_created_chat_is_untitled_and_listed(store: ChatStore) -> None:
    chat = store.create_chat()

    assert chat.title is None
    assert store.list_chats() == [chat]


def test_chats_list_most_recently_updated_first(store: ChatStore) -> None:
    older_chat = store.create_chat()
    newer_chat = store.create_chat()
    store.save_exchange(older_chat.id, "What is a leader?", make_answer())

    listed_ids = [chat.id for chat in store.list_chats()]

    assert listed_ids == [older_chat.id, newer_chat.id]


def test_saved_exchanges_come_back_in_order(store: ChatStore) -> None:
    chat_id = store.create_chat().id
    first_answer = make_answer("First [1].")
    second_answer = make_answer("Second [1].")
    store.save_exchange(chat_id, "First question?", first_answer)
    store.save_exchange(chat_id, "Second question?", second_answer)

    chat = store.get_chat(chat_id)

    assert [exchange.question for exchange in chat.exchanges] == [
        "First question?",
        "Second question?",
    ]
    assert [exchange.answer for exchange in chat.exchanges] == [first_answer, second_answer]


def test_first_exchange_titles_the_chat(store: ChatStore) -> None:
    chat_id = store.create_chat().id

    store.save_exchange(chat_id, "What  is a\nleader?", make_answer())
    store.save_exchange(chat_id, "And a follower?", make_answer())

    assert store.get_chat(chat_id).title == "What is a leader?"


def test_renamed_chat_keeps_its_title_after_first_exchange(store: ChatStore) -> None:
    chat_id = store.create_chat().id

    renamed = store.rename_chat(chat_id, "Replication")
    store.save_exchange(chat_id, "What is a leader?", make_answer())

    assert renamed.title == "Replication"
    assert store.get_chat(chat_id).title == "Replication"


def test_delete_removes_chat_and_exchanges(store: ChatStore) -> None:
    chat_id = store.create_chat().id
    store.save_exchange(chat_id, "What is a leader?", make_answer())

    store.delete_chat(chat_id)

    assert store.list_chats() == []
    with pytest.raises(ChatNotFoundError):
        store.get_chat(chat_id)


@pytest.mark.parametrize(
    "use_store",
    [
        lambda store: store.get_chat(UNKNOWN_CHAT_ID),
        lambda store: store.rename_chat(UNKNOWN_CHAT_ID, "Replication"),
        lambda store: store.delete_chat(UNKNOWN_CHAT_ID),
        lambda store: store.save_exchange(UNKNOWN_CHAT_ID, "Why?", make_answer()),
    ],
    ids=["get", "rename", "delete", "save_exchange"],
)
def test_unknown_chat_raises_not_found(
    store: ChatStore, use_store: Callable[[ChatStore], Any]
) -> None:
    with pytest.raises(ChatNotFoundError, match=str(UNKNOWN_CHAT_ID)):
        use_store(store)


def test_reopened_store_keeps_chats(tmp_path: Path) -> None:
    database_path = tmp_path / "archon.db"
    chat_id = ChatStore(database_path).create_chat().id
    ChatStore(database_path).save_exchange(chat_id, "What is a leader?", make_answer())

    reopened_chat = ChatStore(database_path).get_chat(chat_id)

    assert len(reopened_chat.exchanges) == 1


def test_unusable_database_raises_store_error(tmp_path: Path) -> None:
    database_path = tmp_path / "archon.db"
    database_path.mkdir()  # a folder where the file should be

    with pytest.raises(ChatStoreError, match=re.escape("archon.db")):
        ChatStore(database_path)
