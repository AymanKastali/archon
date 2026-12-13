"""Drafting golden questions: DeepEval's synthesizer writes a question per sampled chunk, and the
drafts point back at the chunk each was written from."""

from typing import TYPE_CHECKING

from deepeval.synthesizer import Synthesizer
from deepeval.synthesizer.config import EvolutionConfig, FiltrationConfig

from archon.entrypoints.evaluation.deepeval_judge import JUDGE_CONCURRENCY
from archon.entrypoints.evaluation.golden_set import DraftGoldenQuestion, ExpectedPassage
from archon.logs import get_logger

if TYPE_CHECKING:
    from collections.abc import Sequence

    from deepeval.dataset.golden import Golden

    from archon.entrypoints.evaluation.deepeval_judge import LangChainJudge
    from archon.library.books.chunks import Chunk
    from archon.library.books.locations import Location

PAGE_RANGE_DASH = "–"
# Technical, but outside the books: tempting to answer from general knowledge.
UNCOVERED_QUESTIONS = (
    "How do I center an element both vertically and horizontally with CSS grid?",
    "What is the difference between React's useEffect and useLayoutEffect?",
    "How do I write a reusable Terraform module for an AWS VPC?",
    "How does free-threaded CPython change the global interpreter lock?",
    "What does Kotlin's suspend keyword compile down to on the JVM?",
    "How do I configure a matrix build in GitHub Actions?",
)
# A 9B model writes clearer questions without DeepEval's multi-step rewrites ("evolutions"); 0 is
# the fewest the config allows. Its filtration still scores each question and rewrites weak ones.
EVOLUTION_COUNT = 0
QUESTIONS_PER_CHUNK = 1

_log = get_logger(__name__)


def covered_drafts(chunks: Sequence[Chunk], judge: LangChainJudge) -> list[DraftGoldenQuestion]:
    """A draft per chunk the judge model's synthesizer wrote a question for."""
    return drafts_from_goldens(chunks, _synthesize_goldens(chunks, judge))


def _synthesize_goldens(chunks: Sequence[Chunk], judge: LangChainJudge) -> list[Golden]:
    """One golden (a question and its expected answer) per chunk the synthesizer keeps, written
    and critiqued by the judge model."""
    synthesizer = Synthesizer(
        model=judge,
        max_concurrent=JUDGE_CONCURRENCY,
        evolution_config=EvolutionConfig(num_evolutions=EVOLUTION_COUNT),
        filtration_config=FiltrationConfig(critic_model=judge),
    )
    contexts = [[chunk.contextualized_text] for chunk in chunks]
    return synthesizer.generate_goldens_from_contexts(
        contexts=contexts,
        max_goldens_per_context=QUESTIONS_PER_CHUNK,
        include_expected_output=True,
    )


def drafts_from_goldens(
    chunks: Sequence[Chunk], goldens: Sequence[Golden]
) -> list[DraftGoldenQuestion]:
    """A draft per golden, pointing at the chunk it was written from; a chunk the synthesizer
    wrote no golden for is logged and left out."""
    chunk_by_context: dict[tuple[str, ...], Chunk] = {
        (chunk.contextualized_text,): chunk for chunk in chunks
    }
    drafts: list[DraftGoldenQuestion] = []
    drafted_contexts: set[tuple[str, ...]] = set()
    for golden in goldens:
        golden_context = tuple(golden.context or ())  # the context it was given, as given
        chunk = chunk_by_context[golden_context]
        expected_answer = golden.expected_output or ""
        drafts.append(draft_from_chunk(chunk, golden.input, expected_answer))
        drafted_contexts.add(golden_context)
    for context, chunk in chunk_by_context.items():
        is_left_out = context not in drafted_contexts
        if is_left_out:
            _log.warning("chunk_left_out_of_draft", source=chunk.location.label())
    return drafts


def draft_from_chunk(chunk: Chunk, question: str, expected_answer: str) -> DraftGoldenQuestion:
    location = chunk.location
    expected_passage = ExpectedPassage(
        book_title=location.book_title, page_start=location.page_start, page_end=location.page_end
    )
    return DraftGoldenQuestion(
        question=question,
        expected_answer=expected_answer,
        expected_passages=(expected_passage,),
        covered=True,
        heading_path=chunk.heading_path,
        printed_pages=_printed_pages(location),
        passage_text=chunk.text,
        reviewed=False,
    )


def _printed_pages(location: Location) -> str:
    """The printed page range, "123–125", or the one page, "123"."""
    is_single_page = location.printed_page_start == location.printed_page_end
    if is_single_page:
        return location.printed_page_start
    return f"{location.printed_page_start}{PAGE_RANGE_DASH}{location.printed_page_end}"


def uncovered_drafts() -> list[DraftGoldenQuestion]:
    """The fixed questions the books do not cover, already reviewed: there is nothing to check."""
    return [
        DraftGoldenQuestion(
            question=question,
            expected_answer="",
            expected_passages=(),
            covered=False,
            heading_path="",
            printed_pages="",
            passage_text="",
            reviewed=True,
        )
        for question in UNCOVERED_QUESTIONS
    ]
