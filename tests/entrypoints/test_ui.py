import json
from pathlib import Path
from typing import TYPE_CHECKING, Any

import httpx
import pytest
import respx
from streamlit.testing.v1 import AppTest

from archon.answering.answer import Answer, Coverage, Reference
from archon.answering.events import ErrorEvent, FinalEvent, StageEvent, TokenEvent
from archon.entrypoints import ui
from archon.entrypoints.ui import read_answer_events
from archon.library.books.locations import Location

if TYPE_CHECKING:
    from collections.abc import Iterator

API_URL = "http://localhost:8000"
UI_SCRIPT = Path(ui.__file__)
QUESTION = "How do leaders replicate?"
UPDATED_AT = "2026-12-13T09:30:00+00:00"
LOCATION = Location(
    book_title="DDIA",
    page_start=170,
    page_end=172,
    printed_page_start="151",
    printed_page_end="153",
    chapter="5. Replication",
    section="Leaders and Followers",
)
ANSWER = Answer(
    text="Leaders ship their log [1].",
    references=[Reference(number=1, location=LOCATION)],
    coverage=Coverage.COVERED,
)


def sse(*events: Any) -> str:
    return "".join(f"event: {event.kind}\ndata: {event.model_dump_json()}\n\n" for event in events)


def chat_json(chat_id: int, exchanges: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    return {"id": chat_id, "title": None, "updated_at": UPDATED_AT, "exchanges": exchanges or []}


@pytest.fixture
def api() -> Iterator[respx.MockRouter]:
    """The Archon API with one book, no chats yet, and a new chat 1 when one is created."""
    with respx.mock(base_url=API_URL, assert_all_called=False) as router:
        router.get("/books").respond(json=["DDIA"])
        router.get("/chats").respond(json=[])
        router.post("/chats").respond(201, json=chat_json(1))
        router.get("/chats/1").respond(json=chat_json(1))
        yield router


def ask_in_app(question: str = QUESTION) -> AppTest:
    app = AppTest.from_file(UI_SCRIPT, default_timeout=10)
    app.run()
    app.chat_input[0].set_value(question).run()
    return app


def all_markdown(app: AppTest) -> str:
    return "\n".join(element.value for element in app.markdown)


def test_read_answer_events_parses_all_event_types() -> None:
    events = [
        StageEvent(stage="searching"),
        TokenEvent(text="Leaders"),
        FinalEvent(answer=ANSWER),
        ErrorEvent(message="Ollama is down."),
    ]

    assert list(read_answer_events(sse(*events).splitlines())) == events


def test_read_answer_events_ignores_keepalive_comments() -> None:
    lines = [": ping", "", *sse(TokenEvent(text="Leaders")).splitlines(), ": ping"]

    assert list(read_answer_events(lines)) == [TokenEvent(text="Leaders")]


def test_error_event_is_shown(api: respx.MockRouter) -> None:
    api.post("/ask").respond(text=sse(ErrorEvent(message="Ollama is not reachable.")))

    app = ask_in_app()

    assert [error.value for error in app.error] == ["Ollama is not reachable."]


def test_final_answer_shows_references_and_coverage(api: respx.MockRouter) -> None:
    api.post("/ask").respond(text=sse(TokenEvent(text="Leaders"), FinalEvent(answer=ANSWER)))

    app = ask_in_app()

    shown_text = all_markdown(app)
    assert "Leaders ship their log [1]." in shown_text
    assert f"[1] {LOCATION.label()}" in shown_text
    assert "covered" in shown_text
    assert app.query_params["chat"] == "1"


def test_question_is_asked_in_the_new_chat_across_every_book(api: respx.MockRouter) -> None:
    ask_route = api.post("/ask").respond(text=sse(FinalEvent(answer=ANSWER)))

    ask_in_app()

    assert json.loads(ask_route.calls.last.request.content) == {
        "chat_id": 1,
        "question": QUESTION,
        "books": None,
    }


def test_saved_chat_from_url_is_rendered(api: respx.MockRouter) -> None:
    exchange = {"question": QUESTION, "answer": ANSWER.model_dump(), "asked_at": UPDATED_AT}
    api.get("/chats/1").respond(json=chat_json(1, [exchange]))
    app = AppTest.from_file(UI_SCRIPT, default_timeout=10)
    app.query_params["chat"] = "1"

    app.run()

    shown_text = all_markdown(app)
    assert QUESTION in shown_text
    assert "Leaders ship their log [1]." in shown_text


def test_unknown_chat_in_url_shows_notice(api: respx.MockRouter) -> None:
    api.get("/chats/9").respond(404, json={"detail": "There is no chat 9."})
    app = AppTest.from_file(UI_SCRIPT, default_timeout=10)
    app.query_params["chat"] = "9"

    app.run()

    assert [notice.value for notice in app.info] == [ui.CHAT_GONE_NOTICE]
    assert "chat" not in app.query_params


def test_api_down_shows_readable_message() -> None:
    with respx.mock(base_url=API_URL) as router:
        router.route().mock(side_effect=httpx.ConnectError("Connection refused"))
        app = AppTest.from_file(UI_SCRIPT, default_timeout=10)
        app.run()

    assert [error.value for error in app.error] == [
        f"Can't reach the Archon API at {API_URL}. Is it running?"
    ]


def test_books_failure_still_lets_you_ask(api: respx.MockRouter) -> None:
    api.get("/books").respond(503, json={"detail": "Qdrant is down."})
    ask_route = api.post("/ask").respond(text=sse(FinalEvent(answer=ANSWER)))

    app = ask_in_app()

    assert any("Qdrant is down." in warning.value for warning in app.sidebar.warning)
    assert json.loads(ask_route.calls.last.request.content)["books"] is None


def test_chat_that_fails_to_load_is_not_taken_for_deleted(api: respx.MockRouter) -> None:
    api.get("/chats/1").respond(503, json={"detail": "The chat database is unusable."})
    app = AppTest.from_file(UI_SCRIPT, default_timeout=10)
    app.query_params["chat"] = "1"

    app.run()

    assert [error.value for error in app.error] == ["The chat database is unusable."]
    assert app.query_params["chat"] == "1"


@pytest.mark.usefixtures("api")
def test_malformed_chat_id_in_url_shows_notice() -> None:
    app = AppTest.from_file(UI_SCRIPT, default_timeout=10)
    app.query_params["chat"] = "abc"

    app.run()

    assert [notice.value for notice in app.info] == [ui.CHAT_GONE_NOTICE]


def test_deleting_a_chat_already_deleted_shows_warning(api: respx.MockRouter) -> None:
    api.get("/chats").respond(json=[{"id": 1, "title": "Leaders", "updated_at": UPDATED_AT}])
    api.delete("/chats/1").respond(404, json={"detail": "There is no chat 1."})
    app = AppTest.from_file(UI_SCRIPT, default_timeout=10)
    app.run()

    app.button(key="delete-1").click().run()

    assert not app.exception
    assert any("There is no chat 1." in warning.value for warning in app.sidebar.warning)


def test_error_page_without_json_body_shows_its_reason(api: respx.MockRouter) -> None:
    api.get("/books").respond(502, text="<html>Bad gateway</html>")

    app = AppTest.from_file(UI_SCRIPT, default_timeout=10)
    app.run()

    assert any("Bad Gateway" in warning.value for warning in app.sidebar.warning)
