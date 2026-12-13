import json
from typing import TYPE_CHECKING, Any

import pytest
from fastapi.testclient import TestClient
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage

from archon.answering.services import AnsweringServices
from archon.api import create_app
from archon.library.store import LibraryUnreachableError
from archon.settings import Settings

if TYPE_CHECKING:
    from collections.abc import Iterator, Sequence

    from langchain_core.language_models import BaseChatModel

    from archon.library.store import Candidate
    from tests.conftest import FakeEmbedder, FakeReranker

ANSWER_TEXT = "Leaders replicate their log."
LIBRARY_UNREACHABLE = (
    "The library is not reachable at http://localhost:6333; "
    "start Qdrant with: docker compose up -d qdrant"
)


class FakeStore:
    """An empty library holding the given titles, or one whose server is down."""

    def __init__(self, titles: Sequence[str] = (), *, is_unreachable: bool = False) -> None:
        self._titles = list(titles)
        self._is_unreachable = is_unreachable

    def indexed_books(self) -> dict[str, str]:
        self._fail_if_unreachable()
        return {title: f"fingerprint-of-{title}" for title in self._titles}

    def search(self, *arguments: Any) -> list[Candidate]:
        del arguments  # the library is empty
        self._fail_if_unreachable()
        return []

    def _fail_if_unreachable(self) -> None:
        if self._is_unreachable:
            raise LibraryUnreachableError(LIBRARY_UNREACHABLE)


class OllamaDownChatModel(GenericFakeChatModel):
    async def astream(self, input: Any, *args: Any, **kwargs: Any) -> Any:  # noqa: A002
        del input, args, kwargs  # it fails before reading them
        message = "Failed to connect to Ollama."
        raise ConnectionError(message)
        yield  # an async generator, like the real one


def make_services(
    fake_embedder: FakeEmbedder,
    fake_reranker: FakeReranker,
    store: FakeStore | None = None,
    chat_model: BaseChatModel | None = None,
) -> AnsweringServices:
    replying_model = GenericFakeChatModel(messages=iter([AIMessage(ANSWER_TEXT)]))
    return AnsweringServices(
        store=store or FakeStore(),  # ty: ignore[invalid-argument-type]
        embedder=fake_embedder,  # ty: ignore[invalid-argument-type]
        reranker=fake_reranker,  # ty: ignore[invalid-argument-type]
        chat_model=chat_model or replying_model,
        settings=Settings(_env_file=None),
    )


@pytest.fixture
def client(fake_embedder: FakeEmbedder, fake_reranker: FakeReranker) -> Iterator[TestClient]:
    with TestClient(create_app(make_services(fake_embedder, fake_reranker))) as test_client:
        yield test_client


def server_sent_events(body: str) -> list[tuple[str, dict[str, Any]]]:
    """Each event's name and its parsed data, in order."""
    events = []
    for block in body.strip().split("\n\n"):
        fields = dict(line.split(": ", 1) for line in block.splitlines() if ": " in line)
        events.append((fields["event"], json.loads(fields["data"])))
    return events


def test_ask_streams_stage_token_final_events(client: TestClient) -> None:
    response = client.post("/ask", json={"question": "How does replication work?"})

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/event-stream")
    names = [name for name, _ in server_sent_events(response.text)]
    assert names[:2] == ["stage", "stage"]  # searching, reranking (the library is empty)
    assert names[-1] == "final"
    assert "token" in names


def test_events_carry_their_kind_as_sse_event_name(client: TestClient) -> None:
    response = client.post("/ask", json={"question": "How does replication work?"})

    events = server_sent_events(response.text)
    assert all(name == data["kind"] for name, data in events)
    _, final = events[-1]
    assert final["answer"]["coverage"] == "not covered"  # the library is empty


def test_ask_rejects_empty_question(client: TestClient) -> None:
    assert client.post("/ask", json={"question": ""}).status_code == 422


def test_books_lists_indexed_titles(
    fake_embedder: FakeEmbedder, fake_reranker: FakeReranker
) -> None:
    services = make_services(fake_embedder, fake_reranker, FakeStore(["Raft", "DDIA"]))
    with TestClient(create_app(services)) as client:
        assert client.get("/books").json() == ["DDIA", "Raft"]


def test_books_answers_503_when_library_unreachable(
    fake_embedder: FakeEmbedder, fake_reranker: FakeReranker
) -> None:
    services = make_services(fake_embedder, fake_reranker, FakeStore(is_unreachable=True))
    with TestClient(create_app(services)) as client:
        response = client.get("/books")

    assert response.status_code == 503
    assert response.json()["detail"] == LIBRARY_UNREACHABLE


def test_health_needs_no_services() -> None:
    client = TestClient(create_app())  # no `with`: the lifespan, which loads models, never runs
    assert client.get("/health").json() == {"status": "ok"}


def test_ollama_down_yields_error_event(
    fake_embedder: FakeEmbedder, fake_reranker: FakeReranker
) -> None:
    failing_model = OllamaDownChatModel(messages=iter([]))
    services = make_services(fake_embedder, fake_reranker, chat_model=failing_model)
    with TestClient(create_app(services)) as client:
        response = client.post("/ask", json={"question": "How does replication work?"})

    name, data = server_sent_events(response.text)[-1]
    assert name == "error"
    assert data["message"] == (
        "Ollama is not reachable at http://localhost:11434; start it with: ollama serve"
    )
