"""The answering graph: condense, retrieve, rerank, generate and assemble one question, streaming
its progress and the answer text as events. Only this module imports LangGraph."""

import asyncio
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, TypedDict, cast

from langgraph.config import get_stream_writer
from langgraph.graph import END, START, StateGraph

# LangGraph reads AnsweringState's annotations at runtime, so the types they name are imported here.
from archon.answering.answer import Answer, ChatTurn  # noqa: TC001
from archon.answering.assembly import assemble_answer
from archon.answering.chat_model import chat_model_failure_message
from archon.answering.events import ErrorEvent, FinalEvent, StageEvent, TokenEvent
from archon.answering.prompts import answer_messages, condense_messages
from archon.answering.sources import Source
from archon.library.store import Candidate, LibraryUnreachableError
from archon.logs import get_logger

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Sequence

    from langchain_core.callbacks import BaseCallbackHandler
    from langchain_core.runnables import RunnableConfig
    from langgraph.graph.state import CompiledStateGraph

    from archon.answering.events import AnswerEvent, Stage
    from archon.answering.services import AnsweringServices
    from archon.settings import Settings

# Names the trace of one question in Langfuse; each node's name names its span.
RUN_NAME = "answer"
# What the owner reads when a failure has no known cause; the traceback goes to the API log.
UNEXPECTED_FAILURE_MESSAGE = "The answer failed: {error_type}. The API log has the details."

_log = get_logger(__name__)


@dataclass(frozen=True)
class AnsweringGraph:
    """The compiled graph, with the settings its failure messages name."""

    compiled: CompiledStateGraph[Any]
    settings: Settings


class AnsweringState(TypedDict, total=False):
    """What the graph knows about one question as its nodes run."""

    question: str
    history: list[ChatTurn]
    books: list[str] | None  # None: search every book
    standalone_question: str
    candidates: list[Candidate]
    sources: list[Source]
    answer_text: str
    answer: Answer


def build_answering_graph(services: AnsweringServices) -> AnsweringGraph:
    """The five steps in a straight line, each calling the given services."""
    nodes = _AnsweringNodes(services)
    # ty does not yet see a TypedDict class as LangGraph's TypedDict-like state bound.
    graph = StateGraph(AnsweringState)  # ty: ignore[invalid-argument-type]
    # Each node is named after its method; the name is also its span's name in the trace.
    steps = [nodes.condense, nodes.retrieve, nodes.rerank, nodes.generate, nodes.assemble]
    graph.add_sequence(steps)
    graph.add_edge(START, steps[0].__name__)
    graph.add_edge(steps[-1].__name__, END)
    return AnsweringGraph(compiled=graph.compile(), settings=services.settings)


async def stream_answer(
    graph: AnsweringGraph,
    question: str,
    history: Sequence[ChatTurn],
    books: Sequence[str] | None,
    callbacks: Sequence[BaseCallbackHandler] = (),
) -> AsyncIterator[AnswerEvent]:
    """Stage and token events as they happen, then the final answer, or one error event in its
    place. A failure is never raised: every caller gets the same readable sentence."""
    initial_state: AnsweringState = {
        "question": question,
        "history": list(history),
        "books": None if books is None else list(books),
    }
    config: RunnableConfig = {"callbacks": list(callbacks), "run_name": RUN_NAME}
    final_state: AnsweringState = {}
    try:
        async for mode, payload in graph.compiled.astream(
            initial_state, config=config, stream_mode=["custom", "values"]
        ):
            if mode == "custom":
                yield cast("AnswerEvent", payload)  # the nodes write only answer events
            else:
                final_state = cast("AnsweringState", payload)
    # Exception, not BaseException: a client that disconnects cancels the stream, which is no
    # failure of the app's.
    except Exception as error:  # noqa: BLE001 - every failure becomes the stream's error event
        failure_message = _known_failure_message(error, graph.settings)
        if failure_message is None:
            error_type = type(error).__name__
            _log.error("answer_failed", error_type=error_type, exc_info=error)
            failure_message = UNEXPECTED_FAILURE_MESSAGE.format(error_type=error_type)
        yield ErrorEvent(message=failure_message)
        return
    yield FinalEvent(answer=final_state["answer"])


def _known_failure_message(error: Exception, settings: Settings) -> str | None:
    if isinstance(error, LibraryUnreachableError):
        return str(error)  # the store words it for the owner
    return chat_model_failure_message(error, settings.chat_model, settings.ollama_base_url)


class _AnsweringNodes:
    """The graph's steps. Embedding, search and reranking are synchronous and slow (reranking
    takes 20-40 s on CPU), so they run in a thread: the event loop keeps serving other requests
    and streaming tokens meanwhile."""

    def __init__(self, services: AnsweringServices) -> None:
        self._services = services
        self._settings = services.settings

    async def condense(self, state: AnsweringState) -> AnsweringState:
        question = state["question"]
        recent_history = _last_turns(state["history"], self._settings.history_turns)
        if not recent_history:
            return {"standalone_question": question}
        _report_stage("condensing")
        reply = await self._services.chat_model.ainvoke(condense_messages(question, recent_history))
        rewritten_question = reply.text.strip()
        if not rewritten_question:
            return {"standalone_question": question}
        return {"standalone_question": rewritten_question}

    async def retrieve(self, state: AnsweringState) -> AnsweringState:
        _report_stage("searching")
        question = state["standalone_question"]
        question_vector = await asyncio.to_thread(self._services.embedder.embed_question, question)
        candidates = await asyncio.to_thread(
            self._services.store.search,
            question,
            question_vector,
            self._settings.candidate_count,
            self._settings.search_mode,
            state["books"],
        )
        return {"candidates": candidates}

    async def rerank(self, state: AnsweringState) -> AnsweringState:
        candidates = state["candidates"]
        source_count = self._settings.source_count
        if self._settings.rerank_enabled:
            _report_stage("reranking")
            best_candidates = await asyncio.to_thread(
                self._services.reranker.rerank,
                state["standalone_question"],
                candidates,
                source_count,
            )
        else:
            best_candidates = candidates[:source_count]  # search's own order
        return {"sources": _numbered_sources(best_candidates)}

    async def generate(self, state: AnsweringState) -> AnsweringState:
        _report_stage("writing")
        write_event = get_stream_writer()
        messages = answer_messages(state["standalone_question"], state["sources"])
        answer_pieces: list[str] = []
        async for streamed_message in self._services.chat_model.astream(messages):
            answer_piece = streamed_message.text
            if not answer_piece:
                continue
            write_event(TokenEvent(text=answer_piece))
            answer_pieces.append(answer_piece)
        return {"answer_text": "".join(answer_pieces)}

    async def assemble(self, state: AnsweringState) -> AnsweringState:
        return {"answer": assemble_answer(state["answer_text"], state["sources"])}


def _last_turns(history: Sequence[ChatTurn], turn_count: int) -> list[ChatTurn]:
    if turn_count == 0:
        return []  # history[-0:] would be the whole history
    return list(history[-turn_count:])


def _numbered_sources(best_candidates: Sequence[Candidate]) -> list[Source]:
    return [
        Source(number=number, chunk=candidate.chunk)
        for number, candidate in enumerate(best_candidates, start=1)
    ]


def _report_stage(stage: Stage) -> None:
    write_event = get_stream_writer()
    write_event(StageEvent(stage=stage))
