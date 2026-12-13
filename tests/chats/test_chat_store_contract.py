"""What every chat store must do, whatever database keeps the chats."""

from typing import TYPE_CHECKING, Any

import pytest

from archon.answering.answer import Answer, Coverage, Reference
from archon.chats.sqlite_store import SqliteChatStore
from archon.chats.store import ChatNotFoundError, ChatStore
from archon.library.books.locations import Location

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


def make_sqlite_store(tmp_path: Path) -> ChatStore:
    return SqliteChatStore(tmp_path / "archon.db")


# Every ChatStore implementation; a new one (another database) is added here and must pass.
CHAT_STORE_IMPLEMENTATIONS = [pytest.param(make_sqlite_store, id="sqlite")]


@pytest.fixture(params=CHAT_STORE_IMPLEMENTATIONS)
def store(request: pytest.FixtureRequest, tmp_path: Path) -> ChatStore:
    make_store: Callable[[Path], ChatStore] = request.param
    return make_store(tmp_path)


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
