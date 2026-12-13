"""The chat page: ask in a saved chat, watch the answer being written, read its references and
coverage, and open, rename or delete past chats. Run with
`streamlit run src/archon/entrypoints/ui.py`.

It talks to the API over HTTP only, so it never loads the models, Qdrant or the database."""

from typing import TYPE_CHECKING, Literal

import httpx
import streamlit as st
from pydantic import TypeAdapter

from archon.answering.answer import GENERAL_KNOWLEDGE_HEADING, Answer, Coverage
from archon.answering.events import AnswerEvent, ErrorEvent, FinalEvent, StageEvent, TokenEvent
from archon.chats.chat import Chat, ChatQuestion, ChatSummary
from archon.logs import configure_logging
from archon.settings import get_settings

if TYPE_CHECKING:
    from collections.abc import Iterable, Iterator

    from archon.answering.events import Stage

type BadgeColor = Literal["green", "orange", "red"]

CHAT_QUERY_PARAMETER = "chat"
PAGE_TITLE = "Archon"
PAGE_ICON = "📚"
QUESTION_PLACEHOLDER = "Ask about your books"
NEW_CHAT_BUTTON = "New chat"
NEW_CHAT_TITLE = "New chat"
CHATS_HEADING = "Chats"
BOOKS_LABEL = "Books"
REFERENCES_HEADING = "**References**"
CHAT_MENU_LABEL = "⋯"
TITLE_LABEL = "Title"
SAVE_TITLE_BUTTON = "Save"
DELETE_QUESTION = "Delete this chat?"
DELETE_BUTTON = "Delete"
# The chat title takes most of a sidebar row; its menu button the rest.
CHAT_ROW_COLUMN_WIDTHS = (5, 1)
CHAT_GONE_NOTICE = "That chat no longer exists, so this is a new chat."
QUESTION_NOT_ASKED_NOTICE = (
    "That chat was deleted, so the question was not asked. Ask it again in this new chat."
)
API_UNREACHABLE_MESSAGE = "Can't reach the Archon API at {api_url}. Is it running?"
BOOKS_UNAVAILABLE_WARNING = "The book list is unavailable ({detail}); questions search every book."
# Shown until the API reports its first stage, which comes as soon as answering starts.
STARTING_STATUS = "Starting"
ANSWERED_STATUS = "Answered"
FAILED_STATUS = "Failed"
STAGE_LABELS: dict[Stage, str] = {
    "condensing": "Rewriting the question",
    "searching": "Searching the books",
    "reranking": "Reranking",
    "writing": "Writing",
}
COVERAGE_COLORS: dict[Coverage, BadgeColor] = {
    Coverage.COVERED: "green",
    Coverage.PARTIALLY_COVERED: "orange",
    Coverage.NOT_COVERED: "red",
}
# Connecting is quick; reading waits through reranking (20-40 s on CPU) and a long answer.
API_TIMEOUT = httpx.Timeout(10.0, read=300.0)
SERVER_SENT_DATA_PREFIX = "data:"
NOT_FOUND = 404

_answer_event_reader = TypeAdapter[AnswerEvent](AnswerEvent)


def main() -> None:
    settings = get_settings()
    configure_logging(settings.log_level, settings.log_format)
    st.set_page_config(page_title=PAGE_TITLE, page_icon=PAGE_ICON)
    api = ArchonApi(settings.api_url)
    try:
        _show_page(api)
    except ApiUnreachableError:
        st.error(API_UNREACHABLE_MESSAGE.format(api_url=settings.api_url))
    except ApiRefusedError as error:
        st.error(str(error))


def _show_page(api: ArchonApi) -> None:
    """The sidebar controls, the open chat and the question box, then the chat list last, so
    it shows a chat the question just created or titled."""
    _show_new_chat_button()  # before the open chat is read: it closes that chat
    books_filter = _show_book_picker(api)
    open_chat = _open_chat(api)
    if open_chat is not None:
        for exchange in open_chat.exchanges:
            _show_question(exchange.question)
            with st.chat_message("assistant"):
                _show_answer(exchange.answer)
    question = st.chat_input(QUESTION_PLACEHOLDER)
    if question:
        _ask(api, open_chat, question, books_filter)
    _show_chat_list(api)


def _show_new_chat_button() -> None:
    if st.sidebar.button(NEW_CHAT_BUTTON, icon=":material/add:", use_container_width=True):
        _close_chat()


def _show_book_picker(api: ArchonApi) -> tuple[str, ...] | None:
    """The books to answer from; None (every book) unless the owner narrowed the selection."""
    try:
        all_books = api.list_books()
    except ApiRefusedError as error:
        st.sidebar.warning(BOOKS_UNAVAILABLE_WARNING.format(detail=error))
        return None
    chosen_books = st.sidebar.multiselect(BOOKS_LABEL, all_books, default=all_books)
    # Choosing no book would leave nothing to answer from, so it means every book, as all do.
    chose_some_books = bool(chosen_books)
    left_some_books_out = len(chosen_books) < len(all_books)
    is_narrowed = chose_some_books and left_some_books_out
    if not is_narrowed:
        return None
    return tuple(chosen_books)


def _open_chat(api: ArchonApi) -> Chat | None:
    """The chat named in the URL; None for a new chat, with a notice when the URL names a chat
    that does not exist."""
    chat_id_text = st.query_params.get(CHAT_QUERY_PARAMETER)
    if chat_id_text is None:
        return None
    try:
        return api.get_chat(int(chat_id_text))
    except ValueError, ChatNotFoundError:
        _close_chat()
        st.info(CHAT_GONE_NOTICE)
        return None


def _close_chat() -> None:
    st.query_params.pop(CHAT_QUERY_PARAMETER, None)


def _open_chat_id() -> int | None:
    """The id of the chat the page shows; None for a new chat."""
    chat_id_text = st.query_params.get(CHAT_QUERY_PARAMETER)
    if chat_id_text is None:
        return None
    return int(chat_id_text)  # _open_chat has already closed a chat whose id is no number


def _show_question(question: str) -> None:
    with st.chat_message("user"):
        st.markdown(_as_plain_markdown(question))


def _show_answer(answer: Answer) -> None:
    """The book part, the general-knowledge part on its own tinted background, the references
    with their full locations, and the coverage."""
    if answer.book_part:
        st.markdown(_as_plain_markdown(answer.book_part))
    general_knowledge_part = answer.general_knowledge_part
    if general_knowledge_part is not None:
        general_knowledge_text = _as_plain_markdown(general_knowledge_part)
        st.info(f"**{GENERAL_KNOWLEDGE_HEADING}**\n\n{general_knowledge_text}")
    if answer.references:
        reference_lines = [
            f"- [{reference.number}] {reference.label}" for reference in answer.references
        ]
        st.markdown(REFERENCES_HEADING + "\n\n" + "\n".join(reference_lines))
    st.badge(answer.coverage.value, color=COVERAGE_COLORS[answer.coverage])


def _as_plain_markdown(text: str) -> str:
    """The text with `$` escaped, so Streamlit does not read prices or shell variables as LaTeX."""
    return text.replace("$", r"\$")


def _ask(
    api: ArchonApi, open_chat: Chat | None, question: str, books_filter: tuple[str, ...] | None
) -> None:
    """Asks in the open chat, or in a chat created for the question, and shows the answer as it
    is written."""
    chat_id = _chat_id_to_ask_in(api, open_chat)
    st.query_params[CHAT_QUERY_PARAMETER] = str(chat_id)
    chat_question = ChatQuestion(chat_id=chat_id, question=question, books=books_filter)
    _show_question(question)
    with st.chat_message("assistant"):
        try:
            _stream_answer(api.ask(chat_question))
        except ChatNotFoundError:
            _close_chat()
            st.warning(QUESTION_NOT_ASKED_NOTICE)


def _chat_id_to_ask_in(api: ArchonApi, open_chat: Chat | None) -> int:
    """The open chat's id, or that of a chat created now: none is created before its first
    question."""
    if open_chat is not None:
        return open_chat.id
    new_chat = api.create_chat()
    return new_chat.id


def _stream_answer(events: Iterable[AnswerEvent]) -> None:
    """A status line for the current stage and the text as it arrives; then the finished
    answer in its place, or the error."""
    status = st.status(STARTING_STATUS)
    streamed_text = st.empty()
    text_so_far = ""
    for event in events:
        match event:
            case StageEvent(stage=stage):
                status.update(label=STAGE_LABELS[stage])
            case TokenEvent(text=text):
                text_so_far += text
                streamed_text.markdown(_as_plain_markdown(text_so_far))
            case FinalEvent(answer=answer):
                status.update(label=ANSWERED_STATUS, state="complete")
                streamed_text.empty()
                _show_answer(answer)
            case ErrorEvent(message=message):
                status.update(label=FAILED_STATUS, state="error")
                st.error(message)


def _show_chat_list(api: ArchonApi) -> None:
    """Every saved chat, the open one marked, each with a menu to rename or delete it."""
    open_chat_id = _open_chat_id()
    st.sidebar.subheader(CHATS_HEADING)
    for chat in api.list_chats():
        with st.sidebar:
            _show_chat_row(api, chat, is_open=chat.id == open_chat_id)


def _show_chat_row(api: ArchonApi, chat: ChatSummary, *, is_open: bool) -> None:
    title = chat.title or NEW_CHAT_TITLE
    title_column, menu_column = st.columns(CHAT_ROW_COLUMN_WIDTHS, vertical_alignment="center")
    button_type = "primary" if is_open else "tertiary"
    if title_column.button(title, key=f"open-{chat.id}", type=button_type):
        st.query_params[CHAT_QUERY_PARAMETER] = str(chat.id)
        st.rerun()
    with menu_column.popover(CHAT_MENU_LABEL):
        _show_chat_menu(api, chat, title, is_open=is_open)


def _show_chat_menu(api: ArchonApi, chat: ChatSummary, title: str, *, is_open: bool) -> None:
    """Rename and delete; a chat already deleted elsewhere, or a title the API refuses, is
    reported here instead of failing the page."""
    new_title = st.text_input(TITLE_LABEL, value=title, key=f"title-{chat.id}")
    st.caption(DELETE_QUESTION)
    try:
        if st.button(SAVE_TITLE_BUTTON, key=f"rename-{chat.id}"):
            api.rename_chat(chat.id, new_title)
            st.rerun()
        if st.button(DELETE_BUTTON, key=f"delete-{chat.id}", type="primary"):
            api.delete_chat(chat.id)
            if is_open:
                _close_chat()
            st.rerun()
    except ApiRefusedError as error:
        st.warning(str(error))


def read_answer_events(lines: Iterable[str]) -> Iterator[AnswerEvent]:
    """The answer events in a Server-Sent Events stream, read line by line. Each event's data
    names its kind, so `event:` lines and `:` keep-alive comments are skipped."""
    for line in lines:
        if not line.startswith(SERVER_SENT_DATA_PREFIX):
            continue
        event_data = line.removeprefix(SERVER_SENT_DATA_PREFIX).strip()
        yield _answer_event_reader.validate_json(event_data)


class ApiUnreachableError(Exception):
    """The API does not answer at its URL."""


class ApiRefusedError(Exception):
    """The API answered with an error; the message is its detail."""


class ChatNotFoundError(ApiRefusedError):
    """The API has no chat with that id: it was deleted, perhaps in another tab."""


class ArchonApi:
    """The API's routes as methods; every connection failure becomes ApiUnreachableError and
    every error answer ApiRefusedError (ChatNotFoundError for a 404)."""

    def __init__(self, api_url: str) -> None:
        self._api_url = api_url

    def list_books(self) -> list[str]:
        return self._request("GET", "/books").json()

    def list_chats(self) -> list[ChatSummary]:
        chats_json = self._request("GET", "/chats").json()
        return [ChatSummary.model_validate(chat_json) for chat_json in chats_json]

    def create_chat(self) -> ChatSummary:
        return ChatSummary.model_validate(self._request("POST", "/chats").json())

    def get_chat(self, chat_id: int) -> Chat:
        return Chat.model_validate(self._request("GET", f"/chats/{chat_id}").json())

    def rename_chat(self, chat_id: int, title: str) -> None:
        self._request("PATCH", f"/chats/{chat_id}", json={"title": title})

    def delete_chat(self, chat_id: int) -> None:
        self._request("DELETE", f"/chats/{chat_id}")

    def ask(self, chat_question: ChatQuestion) -> Iterator[AnswerEvent]:
        """The answer's events as the API streams them."""
        question_json = chat_question.model_dump(mode="json")
        try:
            with (
                httpx.Client(base_url=self._api_url, timeout=API_TIMEOUT) as client,
                client.stream("POST", "/ask", json=question_json) as response,
            ):
                if response.is_error:
                    response.read()
                    raise _refusal_of(response)
                yield from read_answer_events(response.iter_lines())
        except httpx.TransportError as error:
            raise ApiUnreachableError(self._api_url) from error

    def _request(self, method: str, path: str, json: object = None) -> httpx.Response:
        try:
            with httpx.Client(base_url=self._api_url, timeout=API_TIMEOUT) as client:
                response = client.request(method, path, json=json)
        except httpx.TransportError as error:
            raise ApiUnreachableError(self._api_url) from error
        if response.is_error:
            raise _refusal_of(response)
        return response


def _refusal_of(response: httpx.Response) -> ApiRefusedError:
    detail = _readable_detail(response)
    if response.status_code == NOT_FOUND:
        return ChatNotFoundError(detail)
    return ApiRefusedError(detail)


def _readable_detail(response: httpx.Response) -> str:
    """The API's own sentence when it gave one; otherwise the status's reason, for a proxy's
    HTML page or a validation error's list of problems."""
    try:
        detail = response.json().get("detail")
    except ValueError:
        return response.reason_phrase
    if not isinstance(detail, str):
        return response.reason_phrase
    return detail


if __name__ == "__main__":
    main()
