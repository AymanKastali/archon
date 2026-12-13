"""The HTTP service: ask a question in a saved chat and receive the answer as Server-Sent Events,
keep the chats, and list the indexed books. Only this module imports FastAPI."""

import asyncio
from contextlib import AbstractAsyncContextManager, asynccontextmanager
from dataclasses import dataclass
from typing import TYPE_CHECKING, Annotated

from fastapi import APIRouter, Depends, FastAPI, HTTPException, Request, Response, status
from fastapi.responses import JSONResponse
from fastapi.sse import EventSourceResponse, ServerSentEvent

from archon.answering.answer import AskedQuestion
from archon.answering.events import ErrorEvent, FinalEvent
from archon.answering.graph import build_answering_graph, stream_answer
from archon.answering.services import build_answering_services
from archon.chats.chat import (  # noqa: TC001 (FastAPI needs them at runtime)
    Chat,
    ChatQuestion,
    ChatSummary,
    NewChatTitle,
)
from archon.chats.sqlite_store import SqliteChatStore
from archon.chats.store import ChatNotFoundError, ChatStore, ChatStoreError
from archon.library.store import LibraryUnreachableError
from archon.logs import configure_logging, get_logger
from archon.settings import get_settings
from archon.tracing import tracing_callbacks

if TYPE_CHECKING:
    from collections.abc import AsyncGenerator, AsyncIterator, Callable

    from langchain_core.callbacks import BaseCallbackHandler

    from archon.answering.events import AnswerEvent
    from archon.answering.graph import AnsweringGraph
    from archon.answering.services import AnsweringServices

router = APIRouter()
_log = get_logger(__name__)


def create_app(
    services: AnsweringServices | None = None, chat_store: ChatStore | None = None
) -> FastAPI:
    """The service. Without `services` and `chat_store`, it builds them from the settings at
    startup, so importing this module loads no model and opens no database."""
    app = FastAPI(title="Archon", lifespan=_answering_lifespan(services, chat_store))
    app.include_router(router)
    app.add_exception_handler(ChatNotFoundError, _chat_not_found)
    app.add_exception_handler(ChatStoreError, _chat_store_unusable)
    return app


def _answering_lifespan(
    services: AnsweringServices | None, chat_store: ChatStore | None
) -> Callable[[FastAPI], AbstractAsyncContextManager[None]]:
    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncGenerator[None]:
        ready_services = _services_from_settings() if services is None else services
        ready_chat_store = _chat_store_from_settings() if chat_store is None else chat_store
        app.state.answering = _Answering.from_services(ready_services)
        app.state.chat_store = ready_chat_store
        yield

    return lifespan


def _services_from_settings() -> AnsweringServices:
    settings = get_settings()
    configure_logging(settings.log_level, settings.log_format)
    return build_answering_services(settings)


def _chat_store_from_settings() -> ChatStore:
    """The one place that picks where chats are kept; the routes see only the ChatStore."""
    return SqliteChatStore(get_settings().chat_database_path)


def _chat_not_found(request: Request, error: Exception) -> JSONResponse:
    del request  # the error says which chat
    return JSONResponse({"detail": str(error)}, status_code=status.HTTP_404_NOT_FOUND)


def _chat_store_unusable(request: Request, error: Exception) -> JSONResponse:
    del request  # the error names the database file
    return JSONResponse({"detail": str(error)}, status_code=status.HTTP_503_SERVICE_UNAVAILABLE)


def _answering_of(request: Request) -> _Answering:
    return request.app.state.answering


def _chat_store_of(request: Request) -> ChatStore:
    return request.app.state.chat_store


type _ChatStoreOfRequest = Annotated[ChatStore, Depends(_chat_store_of)]


def _chat_asked_in(chat_question: ChatQuestion, chat_store: _ChatStoreOfRequest) -> Chat:
    """The chat the question is asked in; loaded before the stream starts, so an unknown chat
    is a 404 rather than an error event."""
    return chat_store.get_chat(chat_question.chat_id)


@router.post("/ask", response_class=EventSourceResponse)
async def ask(
    chat_question: ChatQuestion,
    chat: Annotated[Chat, Depends(_chat_asked_in)],
    request: Request,
) -> AsyncIterator[ServerSentEvent]:
    """The answer as it is written: `stage`, `token`, then `final` or `error` events. The
    exchange is saved before `final` is sent; an answer that fails is not saved."""
    answering = _answering_of(request)
    asked_question = AskedQuestion(
        question=chat_question.question, history=chat.history(), books=chat_question.books
    )
    async for event in stream_answer(answering.graph, asked_question, answering.callbacks):
        if not isinstance(event, FinalEvent):
            yield ServerSentEvent(event=event.kind, data=event)
            continue
        event_to_send = await _save_exchange_then_event_to_send(chat_question, event, request)
        yield ServerSentEvent(event=event_to_send.kind, data=event_to_send)


async def _save_exchange_then_event_to_send(
    chat_question: ChatQuestion, final_event: FinalEvent, request: Request
) -> AnswerEvent:
    """Saves the exchange and returns the final event to send, or an error event in its place
    when the database fails. A client that has gone, or a chat deleted meanwhile, saves nothing."""
    if await request.is_disconnected():
        _log.info("exchange_not_saved", chat_id=chat_question.chat_id, reason="client gone")
        return final_event
    chat_store = _chat_store_of(request)
    try:
        await asyncio.to_thread(
            chat_store.save_exchange,
            chat_question.chat_id,
            chat_question.question,
            final_event.answer,
        )
    except ChatNotFoundError:
        _log.info("exchange_not_saved", chat_id=chat_question.chat_id, reason="chat deleted")
    except ChatStoreError as error:
        _log.error("exchange_not_saved", chat_id=chat_question.chat_id, reason=str(error))
        return ErrorEvent(message=str(error))
    return final_event


@router.get("/chats")
def list_chats(chat_store: _ChatStoreOfRequest) -> list[ChatSummary]:
    """Every saved chat, the most recently updated first."""
    return chat_store.list_chats()


@router.post("/chats", status_code=status.HTTP_201_CREATED)
def create_chat(chat_store: _ChatStoreOfRequest) -> ChatSummary:
    """A new, untitled chat; its first exchange titles it."""
    return chat_store.create_chat()


@router.get("/chats/{chat_id}")
def get_chat(chat_id: int, chat_store: _ChatStoreOfRequest) -> Chat:
    """The chat with its exchanges, oldest first."""
    return chat_store.get_chat(chat_id)


@router.patch("/chats/{chat_id}")
def rename_chat(
    chat_id: int, new_title: NewChatTitle, chat_store: _ChatStoreOfRequest
) -> ChatSummary:
    """The chat under the owner's title."""
    return chat_store.rename_chat(chat_id, new_title.title)


@router.delete("/chats/{chat_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_chat(chat_id: int, chat_store: _ChatStoreOfRequest) -> Response:
    """Removes the chat and its exchanges."""
    chat_store.delete_chat(chat_id)
    return Response(status_code=status.HTTP_204_NO_CONTENT)


@router.get("/books")
def list_books(request: Request) -> list[str]:
    """The titles of the indexed books, sorted."""
    answering = _answering_of(request)
    try:
        return answering.indexed_book_titles()
    except LibraryUnreachableError as error:
        raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(error)) from error


@router.get("/health")
async def health() -> dict[str, str]:
    """Answers while the service runs, whether or not Qdrant and Ollama do."""
    return {"status": "ok"}


@dataclass(frozen=True)
class _Answering:
    """What answering a question needs, built once at startup."""

    services: AnsweringServices
    graph: AnsweringGraph
    callbacks: list[BaseCallbackHandler]

    @classmethod
    def from_services(cls, services: AnsweringServices) -> _Answering:
        settings = services.settings
        callbacks = tracing_callbacks(
            settings.langfuse_public_key, settings.langfuse_secret_key, settings.langfuse_base_url
        )
        graph = build_answering_graph(services)
        return cls(services=services, graph=graph, callbacks=callbacks)

    def indexed_book_titles(self) -> list[str]:
        return sorted(self.services.store.indexed_books())


app = create_app()
