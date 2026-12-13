"""The HTTP service: ask a question and receive the answer as Server-Sent Events, and list the
indexed books. Only this module imports FastAPI."""

from contextlib import AbstractAsyncContextManager, asynccontextmanager
from dataclasses import dataclass
from typing import TYPE_CHECKING

from fastapi import APIRouter, FastAPI, HTTPException, Request, status
from fastapi.sse import EventSourceResponse, ServerSentEvent
from pydantic import BaseModel, Field

from archon.answering.answer import ChatTurn  # noqa: TC001 (FastAPI needs it at runtime)
from archon.answering.graph import build_answering_graph, stream_answer
from archon.answering.services import build_answering_services
from archon.library.store import LibraryUnreachableError
from archon.logs import configure_logging
from archon.settings import get_settings
from archon.tracing import tracing_callbacks

if TYPE_CHECKING:
    from collections.abc import AsyncGenerator, AsyncIterator, Callable

    from langchain_core.callbacks import BaseCallbackHandler

    from archon.answering.graph import AnsweringGraph
    from archon.answering.services import AnsweringServices

router = APIRouter()


class AskRequest(BaseModel):
    """A question, the conversation so far, and optionally the books to answer from."""

    question: str = Field(min_length=1)
    history: list[ChatTurn] = []
    books: list[str] | None = None  # None: every indexed book


def create_app(services: AnsweringServices | None = None) -> FastAPI:
    """The service. Without `services`, it builds them from the settings at startup, so importing
    this module loads no model."""
    app = FastAPI(title="Archon", lifespan=_answering_lifespan(services))
    app.include_router(router)
    return app


def _answering_lifespan(
    services: AnsweringServices | None,
) -> Callable[[FastAPI], AbstractAsyncContextManager[None]]:
    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncGenerator[None]:
        ready_services = _services_from_settings() if services is None else services
        app.state.answering = _Answering.from_services(ready_services)
        yield

    return lifespan


def _services_from_settings() -> AnsweringServices:
    settings = get_settings()
    configure_logging(settings.log_level, settings.log_format)
    return build_answering_services(settings)


@router.post("/ask", response_class=EventSourceResponse)
async def ask(ask_request: AskRequest, request: Request) -> AsyncIterator[ServerSentEvent]:
    """The answer as it is written: `stage`, `token`, then `final` or `error` events."""
    answering = _answering_of(request)
    events = stream_answer(
        answering.graph,
        ask_request.question,
        ask_request.history,
        ask_request.books,
        answering.callbacks,
    )
    async for event in events:
        yield ServerSentEvent(event=event.kind, data=event)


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


def _answering_of(request: Request) -> _Answering:
    return request.app.state.answering


@dataclass(frozen=True)
class _Answering:
    """What the routes share, built once at startup."""

    services: AnsweringServices
    graph: AnsweringGraph
    callbacks: list[BaseCallbackHandler]

    @classmethod
    def from_services(cls, services: AnsweringServices) -> _Answering:
        settings = services.settings
        callbacks = tracing_callbacks(
            settings.langfuse_public_key, settings.langfuse_secret_key, settings.langfuse_host
        )
        return cls(services=services, graph=build_answering_graph(services), callbacks=callbacks)

    def indexed_book_titles(self) -> list[str]:
        return sorted(self.services.store.indexed_books())


app = create_app()
