import json
from typing import TYPE_CHECKING, Any

import pytest
from fastapi.testclient import TestClient
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage

from archon.answering.answer import ChatTurn
from archon.answering.services import AnsweringServices
from archon.chats.sqlite_store import SqliteChatStore
from archon.chats.store import ChatNotFoundError, ChatStore, ChatStoreError
from archon.entrypoints import api
from archon.entrypoints.api import create_app
from archon.library.store import LibraryUnreachableError
from archon.settings import Settings

if TYPE_CHECKING:
    from collections.abc import Iterator, Sequence
    from pathlib import Path

    from langchain_core.language_models import BaseChatModel

    from archon.answering.answer import Answer, AskedQuestion
    from archon.library.store import Candidate
    from tests.conftest import FakeEmbedder, FakeReranker

ANSWER_TEXT = "Leaders replicate their log."
QUESTION = "How does replication work?"
UNKNOWN_CHAT_ID = 999
DATABASE_DOWN = "The chat database at /nowhere/archon.db cannot be used: disk I/O error"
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


class ChatDeletedWhileAnsweringStore(SqliteChatStore):
    """A chat store whose chats disappear before an exchange can be saved."""

    def save_exchange(self, chat_id: int, question: str, answer: Answer) -> None:
        del question, answer  # nothing is saved
        raise ChatNotFoundError(chat_id)


class DatabaseDownStore(SqliteChatStore):
    """A chat store whose file can no longer be written or read once chats exist."""

    def save_exchange(self, chat_id: int, question: str, answer: Answer) -> None:
        del chat_id, question, answer  # nothing is saved
        raise ChatStoreError(DATABASE_DOWN)

    def list_chats(self) -> list[Any]:
        raise ChatStoreError(DATABASE_DOWN)


@pytest.fixture
def chat_store(tmp_path: Path) -> ChatStore:
    return SqliteChatStore(tmp_path / "archon.db")


@pytest.fixture
def client(
    fake_embedder: FakeEmbedder, fake_reranker: FakeReranker, chat_store: ChatStore
) -> Iterator[TestClient]:
    app = create_app(make_services(fake_embedder, fake_reranker), chat_store)
    with TestClient(app) as test_client:
        yield test_client


def new_chat_id(client: TestClient) -> int:
    return client.post("/chats").json()["id"]


def ask(client: TestClient, chat_id: int, question: str = QUESTION) -> list[tuple[str, Any]]:
    response = client.post("/ask", json={"chat_id": chat_id, "question": question})
    return server_sent_events(response.text)


def server_sent_events(body: str) -> list[tuple[str, dict[str, Any]]]:
    """Each event's name and its parsed data, in order."""
    events = []
    for block in body.strip().split("\n\n"):
        fields = dict(line.split(": ", 1) for line in block.splitlines() if ": " in line)
        events.append((fields["event"], json.loads(fields["data"])))
    return events


def test_ask_streams_stage_token_final_events(client: TestClient) -> None:
    response = client.post("/ask", json={"chat_id": new_chat_id(client), "question": QUESTION})

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/event-stream")
    names = [name for name, _ in server_sent_events(response.text)]
    assert names[:2] == ["stage", "stage"]  # searching, reranking (the library is empty)
    assert names[-1] == "final"
    assert "token" in names


def test_events_carry_their_kind_as_sse_event_name(client: TestClient) -> None:
    events = ask(client, new_chat_id(client))
    assert all(name == data["kind"] for name, data in events)
    _, final = events[-1]
    assert final["answer"]["coverage"] == "not covered"  # the library is empty


def test_ask_rejects_empty_question(client: TestClient) -> None:
    response = client.post("/ask", json={"chat_id": new_chat_id(client), "question": ""})

    assert response.status_code == 422


def test_books_lists_indexed_titles(
    fake_embedder: FakeEmbedder, fake_reranker: FakeReranker, chat_store: ChatStore
) -> None:
    services = make_services(fake_embedder, fake_reranker, FakeStore(["Raft", "DDIA"]))
    with TestClient(create_app(services, chat_store)) as client:
        assert client.get("/books").json() == ["DDIA", "Raft"]


def test_books_answers_503_when_library_unreachable(
    fake_embedder: FakeEmbedder, fake_reranker: FakeReranker, chat_store: ChatStore
) -> None:
    services = make_services(fake_embedder, fake_reranker, FakeStore(is_unreachable=True))
    with TestClient(create_app(services, chat_store)) as client:
        response = client.get("/books")

    assert response.status_code == 503
    assert response.json()["detail"] == LIBRARY_UNREACHABLE


def test_health_needs_no_services() -> None:
    client = TestClient(create_app())  # no `with`: the lifespan, which loads models, never runs
    assert client.get("/health").json() == {"status": "ok"}


def test_ollama_down_yields_error_event_and_saves_nothing(
    fake_embedder: FakeEmbedder, fake_reranker: FakeReranker, chat_store: ChatStore
) -> None:
    failing_model = OllamaDownChatModel(messages=iter([]))
    services = make_services(fake_embedder, fake_reranker, chat_model=failing_model)
    with TestClient(create_app(services, chat_store)) as client:
        chat_id = new_chat_id(client)
        name, data = ask(client, chat_id)[-1]

    assert name == "error"
    assert data["message"] == (
        "Ollama is not reachable at http://localhost:11434; start it with: make services"
    )
    assert chat_store.get_chat(chat_id).exchanges == ()


def test_create_and_list_chats(client: TestClient) -> None:
    response = client.post("/chats")

    assert response.status_code == 201
    created_chat = response.json()
    assert created_chat["title"] is None
    assert client.get("/chats").json() == [created_chat]


def test_ask_saves_exchange_on_final(client: TestClient) -> None:
    chat_id = new_chat_id(client)

    _, final = ask(client, chat_id)[-1]

    chat = client.get(f"/chats/{chat_id}").json()
    assert chat["title"] == QUESTION
    assert [exchange["question"] for exchange in chat["exchanges"]] == [QUESTION]
    assert chat["exchanges"][0]["answer"] == final["answer"]


def test_rename_chat(client: TestClient) -> None:
    chat_id = new_chat_id(client)

    response = client.patch(f"/chats/{chat_id}", json={"title": " Replication "})

    assert response.json()["title"] == "Replication"
    assert client.get(f"/chats/{chat_id}").json()["title"] == "Replication"


def test_rename_rejects_blank_title(client: TestClient) -> None:
    response = client.patch(f"/chats/{new_chat_id(client)}", json={"title": "  "})

    assert response.status_code == 422


def test_delete_chat(client: TestClient) -> None:
    chat_id = new_chat_id(client)

    assert client.delete(f"/chats/{chat_id}").status_code == 204
    assert client.get(f"/chats/{chat_id}").status_code == 404


@pytest.mark.parametrize(
    ("method", "body"),
    [("GET", None), ("PATCH", {"title": "Replication"}), ("DELETE", None)],
)
def test_unknown_chat_is_404(client: TestClient, method: str, body: Any) -> None:
    response = client.request(method, f"/chats/{UNKNOWN_CHAT_ID}", json=body)

    assert response.status_code == 404
    assert response.json()["detail"] == "There is no chat 999; it may have been deleted."


def test_ask_unknown_chat_is_404_before_streaming(client: TestClient) -> None:
    response = client.post("/ask", json={"chat_id": UNKNOWN_CHAT_ID, "question": QUESTION})

    assert response.status_code == 404
    assert not response.headers["content-type"].startswith("text/event-stream")


def test_ask_sends_stored_history_to_graph(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    chat_id = new_chat_id(client)
    _, first_final = ask(client, chat_id)[-1]
    asked_questions: list[AskedQuestion] = []
    original_stream_answer = api.stream_answer

    def recording_stream_answer(graph: Any, asked_question: AskedQuestion, callbacks: Any) -> Any:
        asked_questions.append(asked_question)
        return original_stream_answer(graph, asked_question, callbacks)

    monkeypatch.setattr(api, "stream_answer", recording_stream_answer)
    ask(client, chat_id, "And followers?")

    assert asked_questions[0].question == "And followers?"
    assert asked_questions[0].history == (
        ChatTurn(role="user", content=QUESTION),
        ChatTurn(role="assistant", content=first_final["answer"]["text"]),
    )


def test_ask_saves_nothing_when_client_disconnected(
    client: TestClient, chat_store: ChatStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def client_is_gone(request: Any) -> bool:
        del request  # every client is gone
        return True

    monkeypatch.setattr("starlette.requests.Request.is_disconnected", client_is_gone)
    chat_id = new_chat_id(client)

    ask(client, chat_id)

    assert chat_store.get_chat(chat_id).exchanges == ()


def test_chat_deleted_mid_answer_still_ends_with_final(
    fake_embedder: FakeEmbedder, fake_reranker: FakeReranker, tmp_path: Path
) -> None:
    chat_store = ChatDeletedWhileAnsweringStore(tmp_path / "archon.db")
    services = make_services(fake_embedder, fake_reranker)
    with TestClient(create_app(services, chat_store)) as client:
        name, _ = ask(client, new_chat_id(client))[-1]

    assert name == "final"


def test_database_down_while_saving_yields_error_event(
    fake_embedder: FakeEmbedder, fake_reranker: FakeReranker, tmp_path: Path
) -> None:
    chat_store = DatabaseDownStore(tmp_path / "archon.db")
    services = make_services(fake_embedder, fake_reranker)
    with TestClient(create_app(services, chat_store)) as client:
        name, data = ask(client, new_chat_id(client))[-1]

    assert (name, data["message"]) == ("error", DATABASE_DOWN)


def test_chats_answer_503_when_database_down(
    fake_embedder: FakeEmbedder, fake_reranker: FakeReranker, tmp_path: Path
) -> None:
    chat_store = DatabaseDownStore(tmp_path / "archon.db")
    with TestClient(create_app(make_services(fake_embedder, fake_reranker), chat_store)) as client:
        response = client.get("/chats")

    assert response.status_code == 503
    assert response.json()["detail"] == DATABASE_DOWN
