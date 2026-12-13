"""The messages for the chat model's two calls: rewriting a follow-up into a standalone question,
and writing the answer from numbered sources."""

from typing import TYPE_CHECKING

from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage

from archon.answering.answer import GENERAL_KNOWLEDGE_HEADING

if TYPE_CHECKING:
    from collections.abc import Sequence

    from archon.answering.answer import ChatTurn
    from archon.answering.sources import Source

# A past answer can run to thousands of tokens; the rewrite needs only its topic, and four whole
# answers would crowd the context window. User turns are short and kept whole.
ASSISTANT_TURN_CHARACTER_LIMIT = 1500

# "Passage" is the prompt's word for a source: it is plainer for the model.
ANSWER_RULES = f"""\
You answer backend-engineering questions from passages of the owner's books.

Write a long, structured Markdown answer that brings the passages together.
Use headings and lists where they help.

After every claim taken from a passage, cite it by its number in square
brackets, like [2]. Cite each passage on its own: [1][3], never [1, 3].
Never write book titles, chapter names or page numbers; the app adds the
references.

Use only the passages for the cited part of the answer. If the passages do not
cover the whole question, say plainly what they do not cover. Then end with a
section headed exactly:

## {GENERAL_KNOWLEDGE_HEADING}

and answer the rest there from general knowledge, with no citations. Anything
not taken from a passage belongs in that section.

If there are no passages, write only that section."""

CONDENSE_RULES = """\
Rewrite the follow-up question so it can be understood without the
conversation: replace pronouns and references like "it" or "that approach"
with what they mean. Keep the question's language and intent. Do not answer
it. If it already stands alone, return it unchanged. Reply with the question
only."""

NO_PASSAGES_LINE = "Passages: none — the books have nothing on this question."
TRUNCATION_MARK = "…"
BLOCK_SEPARATOR = "\n\n"


def condense_messages(question: str, history: Sequence[ChatTurn]) -> list[BaseMessage]:
    """The messages asking the model to rewrite `question` so it stands without `history`."""
    material = _condense_material(question, history)
    return [SystemMessage(CONDENSE_RULES), HumanMessage(material)]


def _condense_material(question: str, history: Sequence[ChatTurn]) -> str:
    follow_up = f"Follow-up question: {question}"
    if not history:
        return follow_up
    transcript = BLOCK_SEPARATOR.join(_transcript_entry(turn) for turn in history)
    return f"Conversation:{BLOCK_SEPARATOR}{transcript}{BLOCK_SEPARATOR}{follow_up}"


def _transcript_entry(turn: ChatTurn) -> str:
    if turn.role == "user":
        return f"User: {turn.content}"
    return f"Assistant: {_opening_of(turn.content)}"


def _opening_of(answer_text: str) -> str:
    is_too_long = len(answer_text) > ASSISTANT_TURN_CHARACTER_LIMIT
    if not is_too_long:
        return answer_text
    return answer_text[:ASSISTANT_TURN_CHARACTER_LIMIT] + TRUNCATION_MARK


def answer_messages(question: str, sources: Sequence[Source]) -> list[BaseMessage]:
    """The messages asking the model to answer `question` from `sources`, citing them by number.
    The question comes last, nearest to where the model starts writing."""
    passages = _passages_section(sources)
    material = f"{passages}{BLOCK_SEPARATOR}Question: {question}"
    return [SystemMessage(ANSWER_RULES), HumanMessage(material)]


def _passages_section(sources: Sequence[Source]) -> str:
    if not sources:
        return NO_PASSAGES_LINE
    source_blocks = BLOCK_SEPARATOR.join(_source_block(source) for source in sources)
    return f"Passages:{BLOCK_SEPARATOR}{source_blocks}"


def _source_block(source: Source) -> str:
    # Numbered by the source's own number, which is what the model cites, never its position.
    return f"[{source.number}] {source.chunk.heading_path}\n{source.chunk.text}"
