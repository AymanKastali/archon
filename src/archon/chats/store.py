"""What the API needs from wherever chats are kept: the chat store interface and its errors. Each
database's implementation lives in its own module (e.g. `sqlite_store`)."""

from typing import TYPE_CHECKING, Protocol

if TYPE_CHECKING:
    from archon.answering.answer import Answer
    from archon.chats.chat import Chat, ChatSummary


class ChatStoreError(Exception):
    """The chat database cannot be opened, read or written; the message says which database and
    why, and is shown to the owner."""


class ChatNotFoundError(Exception):
    """No chat has the given id: it was never created, or it was deleted."""

    def __init__(self, chat_id: int) -> None:
        super().__init__(f"There is no chat {chat_id}; it may have been deleted.")


class ChatStore(Protocol):
    """The saved chats. Every method that names a chat raises ChatNotFoundError when it does not
    exist, and every database failure is a ChatStoreError."""

    def list_chats(self) -> list[ChatSummary]:
        """Every chat, the most recently updated first."""
        ...

    def create_chat(self) -> ChatSummary:
        """A new chat without exchanges or title."""
        ...

    def get_chat(self, chat_id: int) -> Chat:
        """The chat with its exchanges, oldest first."""
        ...

    def rename_chat(self, chat_id: int, title: str) -> ChatSummary:
        """The chat under its new title; saving later exchanges keeps that title."""
        ...

    def delete_chat(self, chat_id: int) -> None:
        """Removes the chat and its exchanges."""
        ...

    def save_exchange(self, chat_id: int, question: str, answer: Answer) -> None:
        """Appends the exchange, titles an untitled chat after its question and marks the chat
        updated, all at once: a chat deleted meanwhile raises ChatNotFoundError and keeps
        nothing."""
        ...
