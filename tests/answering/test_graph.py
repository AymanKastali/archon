from typing import TYPE_CHECKING, Any

import pytest
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage, BaseMessage
from ollama import ResponseError

from archon.answering.answer import (
    GENERAL_KNOWLEDGE_HEADING,
    AskedQuestion,
    ChatTurn,
    Coverage,
)
from archon.answering.events import ErrorEvent, FinalEvent, StageEvent, TokenEvent
from archon.answering.graph import build_answering_graph, stream_answer
from archon.answering.services import AnsweringServices
from archon.library.books.chunks import Chunk
from archon.library.books.locations import Location
from archon.library.store import Candidate, LibraryUnreachableError
from archon.settings import Settings

if TYPE_CHECKING:
    from collections.abc import Sequence

    from langchain_core.language_models import BaseChatModel

    from archon.answering.events import AnswerEvent
    from tests.conftest import FakeEmbedder, FakeReranker

ANSWER_TEXT = "Leaders replicate their log [1]. Followers apply it [2]."
CONDENSED = "How does Raft elect a leader?"
LIBRARY_UNREACHABLE = (
    "The library is not reachable at http://localhost:6333; "
    "start Qdrant with: docker compose up -d qdrant"
)


def make_candidate(number: int) -> Candidate:
    location = Location(
        book_title="DDIA",
        page_start=number,
        page_end=number,
        printed_page_start=str(number),
        printed_page_end=str(number),
        chapter=f"{number}. Chapter",
    )
    chunk = Chunk(
        text=f"Passage {number}.", heading_path=location.heading_path(), location=location
    )
    return Candidate(chunk=chunk, score=1.0 / number)


CANDIDATES = [make_candidate(number) for number in range(1, 5)]


class FakeStore:
    def __init__(
        self, candidates: Sequence[Candidate] = CANDIDATES, error: Exception | None = None
    ) -> None:
        self._candidates = list(candidates)
        self._error = error
        self.searches: list[dict[str, Any]] = []

    def search(
        self,
        question: str,
        question_vector: list[float],
        limit: int,
        mode: str,
        books: Sequence[str] | None = None,
    ) -> list[Candidate]:
        del question_vector  # the fake's results do not depend on it
        self.searches.append({"question": question, "limit": limit, "mode": mode, "books": books})
        if self._error is not None:
            raise self._error
        return self._candidates[:limit]


class RecordingChatModel(GenericFakeChatModel):
    """Replies in turn and keeps every message list it was sent."""

    sent: list[list[BaseMessage]] = []  # noqa: RUF012 - pydantic field, replaced per instance

    async def ainvoke(self, input: Any, *args: Any, **kwargs: Any) -> Any:  # noqa: A002
        self.sent.append(list(input))
        return await super().ainvoke(input, *args, **kwargs)

    async def astream(self, input: Any, *args: Any, **kwargs: Any) -> Any:  # noqa: A002
        self.sent.append(list(input))
        async for chunk in super().astream(input, *args, **kwargs):
            yield chunk


class FailingChatModel(GenericFakeChatModel):
    """Condenses fine, then fails when it starts to write the answer."""

    error: Exception

    async def astream(self, input: Any, *args: Any, **kwargs: Any) -> Any:  # noqa: A002
        del input, args, kwargs  # it fails before reading them
        raise self.error
        yield  # an async generator, like the real one


def chat_model(*replies: str) -> RecordingChatModel:
    return RecordingChatModel(messages=iter([AIMessage(reply) for reply in replies]), sent=[])


def make_services(
    fake_embedder: FakeEmbedder,
    fake_reranker: FakeReranker,
    model: BaseChatModel,
    store: FakeStore | None = None,
    **setting_values: Any,
) -> AnsweringServices:
    settings = Settings(_env_file=None, source_count=2, **setting_values)
    return AnsweringServices(
        store=store or FakeStore(),  # ty: ignore[invalid-argument-type]
        embedder=fake_embedder,  # ty: ignore[invalid-argument-type]
        reranker=fake_reranker,  # ty: ignore[invalid-argument-type]
        chat_model=model,
        settings=settings,
    )


async def collect(
    services: AnsweringServices,
    question: str = "How does replication work?",
    history: Sequence[ChatTurn] = (),
    books: tuple[str, ...] | None = None,
) -> list[AnswerEvent]:
    graph = build_answering_graph(services)
    asked_question = AskedQuestion(question=question, history=tuple(history), books=books)
    return [event async for event in stream_answer(graph, asked_question)]


def stages(events: Sequence[AnswerEvent]) -> list[str]:
    return [event.stage for event in events if isinstance(event, StageEvent)]


def final_answer(events: Sequence[AnswerEvent]) -> FinalEvent:
    last = events[-1]
    assert isinstance(last, FinalEvent)
    return last


FOLLOW_UP_HISTORY = [
    ChatTurn(role="user", content="What is Raft?"),
    ChatTurn(role="assistant", content="A consensus algorithm [1]."),
]


async def test_events_arrive_in_stage_order(
    fake_embedder: FakeEmbedder, fake_reranker: FakeReranker
) -> None:
    events = await collect(make_services(fake_embedder, fake_reranker, chat_model(ANSWER_TEXT)))

    kinds = [event.kind for event in events]
    first_token = kinds.index("token")
    assert stages(events) == ["searching", "reranking", "writing"]
    assert kinds[:first_token] == ["stage", "stage", "stage"]
    assert set(kinds[first_token:-1]) == {"token"}
    assert kinds[-1] == "final"


async def test_follow_up_is_condensed_first(
    fake_embedder: FakeEmbedder, fake_reranker: FakeReranker
) -> None:
    store = FakeStore()
    services = make_services(
        fake_embedder, fake_reranker, chat_model(CONDENSED, ANSWER_TEXT), store
    )

    events = await collect(services, "How does it elect?", FOLLOW_UP_HISTORY)

    assert events[0] == StageEvent(stage="condensing")
    assert store.searches[0]["question"] == CONDENSED


async def test_tokens_concatenate_to_final_text(
    fake_embedder: FakeEmbedder, fake_reranker: FakeReranker
) -> None:
    events = await collect(make_services(fake_embedder, fake_reranker, chat_model(ANSWER_TEXT)))

    streamed = "".join(event.text for event in events if isinstance(event, TokenEvent))
    assert streamed == ANSWER_TEXT
    assert final_answer(events).answer.text == ANSWER_TEXT


async def test_rerank_disabled_keeps_fusion_order(
    fake_embedder: FakeEmbedder, fake_reranker: FakeReranker
) -> None:
    services = make_services(
        fake_embedder, fake_reranker, chat_model(ANSWER_TEXT), rerank_enabled=False
    )

    answer = final_answer(await collect(services)).answer

    cited_pages = [reference.location.page_start for reference in answer.references]
    assert cited_pages == [1, 2]  # the store's first two, not the fake reranker's reversed order


async def test_rerank_disabled_skips_reranking_stage(
    fake_embedder: FakeEmbedder, fake_reranker: FakeReranker
) -> None:
    services = make_services(
        fake_embedder, fake_reranker, chat_model(ANSWER_TEXT), rerank_enabled=False
    )

    assert stages(await collect(services)) == ["searching", "writing"]


async def test_reranked_sources_are_numbered_in_rank_order(
    fake_embedder: FakeEmbedder, fake_reranker: FakeReranker
) -> None:
    answer = final_answer(
        await collect(make_services(fake_embedder, fake_reranker, chat_model(ANSWER_TEXT)))
    ).answer

    cited_pages = [reference.location.page_start for reference in answer.references]
    assert cited_pages == [4, 3]  # the fake reranker reverses the four candidates


async def test_history_turns_zero_skips_condensing(
    fake_embedder: FakeEmbedder, fake_reranker: FakeReranker
) -> None:
    store = FakeStore()
    services = make_services(
        fake_embedder, fake_reranker, chat_model(ANSWER_TEXT), store, history_turns=0
    )

    events = await collect(services, "How does it elect?", FOLLOW_UP_HISTORY)

    assert "condensing" not in stages(events)
    assert store.searches[0]["question"] == "How does it elect?"


async def test_only_last_history_turns_reach_condense(
    fake_embedder: FakeEmbedder, fake_reranker: FakeReranker
) -> None:
    model = chat_model(CONDENSED, ANSWER_TEXT)
    services = make_services(fake_embedder, fake_reranker, model, history_turns=2)
    history = [
        ChatTurn(role="user", content="Oldest question"),
        ChatTurn(role="assistant", content="Oldest answer"),
        ChatTurn(role="user", content="Recent question"),
        ChatTurn(role="assistant", content="Recent answer"),
    ]

    await collect(services, "And then?", history)

    condense_material = str(model.sent[0][-1].content)
    assert "Recent question" in condense_material
    assert "Recent answer" in condense_material
    assert "Oldest" not in condense_material


async def test_empty_condense_reply_falls_back_to_question(
    fake_embedder: FakeEmbedder, fake_reranker: FakeReranker
) -> None:
    store = FakeStore()
    services = make_services(fake_embedder, fake_reranker, chat_model("  ", ANSWER_TEXT), store)

    await collect(services, "How does it elect?", FOLLOW_UP_HISTORY)

    assert store.searches[0]["question"] == "How does it elect?"


async def test_empty_library_yields_not_covered_answer(
    fake_embedder: FakeEmbedder, fake_reranker: FakeReranker
) -> None:
    general_only = f"## {GENERAL_KNOWLEDGE_HEADING}\n\nPaxos is a consensus protocol."
    services = make_services(
        fake_embedder, fake_reranker, chat_model(general_only), FakeStore(candidates=[])
    )

    answer = final_answer(await collect(services)).answer

    assert answer.coverage == Coverage.NOT_COVERED
    assert answer.references == []


async def test_book_filter_reaches_store(
    fake_embedder: FakeEmbedder, fake_reranker: FakeReranker
) -> None:
    store = FakeStore()
    services = make_services(fake_embedder, fake_reranker, chat_model(ANSWER_TEXT), store)

    await collect(services, books=("DDIA",))

    assert store.searches == [
        {
            "question": "How does replication work?",
            "limit": 20,
            "mode": "hybrid",
            "books": ("DDIA",),
        }
    ]


async def test_library_unreachable_yields_error_event(
    fake_embedder: FakeEmbedder, fake_reranker: FakeReranker
) -> None:
    unreachable = LibraryUnreachableError(LIBRARY_UNREACHABLE)
    store = FakeStore(error=unreachable)
    services = make_services(fake_embedder, fake_reranker, chat_model(ANSWER_TEXT), store)

    events = await collect(services)

    assert events[-1] == ErrorEvent(message=LIBRARY_UNREACHABLE)  # the store's sentence, as is


def failing_model(error: Exception) -> FailingChatModel:
    return FailingChatModel(messages=iter([AIMessage(CONDENSED)]), error=error)


@pytest.mark.parametrize(
    ("error", "message"),
    [
        (
            ConnectionError("Failed to connect to Ollama."),
            "Ollama is not reachable at http://localhost:11434; start it with: ollama serve",
        ),
        (
            ResponseError("model 'qwen3.5:9b' not found", 404),
            "Model qwen3.5:9b is not pulled; run: ollama pull qwen3.5:9b",
        ),
        (
            RuntimeError("boom"),
            "The answer failed: RuntimeError. The API log has the details.",
        ),
    ],
    ids=[
        "test_ollama_down_yields_error_event",
        "test_model_not_pulled_yields_error_event",
        "test_unexpected_failure_yields_generic_error_event",
    ],
)
async def test_failure_while_writing_yields_one_error_event(
    fake_embedder: FakeEmbedder, fake_reranker: FakeReranker, error: Exception, message: str
) -> None:
    services = make_services(fake_embedder, fake_reranker, failing_model(error))

    events = await collect(services, "How does it elect?", FOLLOW_UP_HISTORY)

    assert events[-1] == ErrorEvent(message=message)
    assert sum(isinstance(event, ErrorEvent) for event in events) == 1
    assert not any(isinstance(event, FinalEvent) for event in events)
