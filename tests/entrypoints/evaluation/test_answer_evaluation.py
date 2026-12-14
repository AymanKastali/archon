from typing import TYPE_CHECKING, Any

import pytest
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage

from archon.answering.answer import GENERAL_KNOWLEDGE_HEADING_LINE, Answer, Coverage
from archon.answering.services import AnsweringServices
from archon.answering.sources import Source
from archon.entrypoints.evaluation import answer_evaluation
from archon.entrypoints.evaluation.answer_evaluation import (
    AnswerEvaluation,
    AnswerOutcome,
    NothingAnsweredError,
    answer_questions,
    score_answers,
)
from archon.entrypoints.evaluation.deepeval_judge import (
    AnswerMetrics,
    JudgedAnswer,
    MetricVerdict,
)
from archon.entrypoints.evaluation.golden_set import ExpectedPassage, GoldenQuestion
from archon.entrypoints.evaluation.scoring import QuestionRetrieval
from archon.settings import Settings
from tests.answering.conftest import FakeStore, make_candidate

if TYPE_CHECKING:
    from collections.abc import Sequence

    from tests.conftest import FakeEmbedder, FakeReranker

BOOK_PART = "Leaders replicate their log [1]."
GENERAL_PART = "Raft is widely used."
ANSWER_WITH_GENERAL_KNOWLEDGE = f"{BOOK_PART}\n\n{GENERAL_KNOWLEDGE_HEADING_LINE}\n\n{GENERAL_PART}"


def covered_question(text: str = "What does a leader do?") -> GoldenQuestion:
    passage = ExpectedPassage(book_title="DDIA", page_start=1, page_end=1)
    return GoldenQuestion(
        question=text, expected_answer="It replicates.", expected_passages=(passage,), covered=True
    )


UNCOVERED = GoldenQuestion(
    question="How does CSS grid work?", expected_answer="", expected_passages=(), covered=False
)


class OneFailureChatModel(GenericFakeChatModel):
    """Replies in turn, but fails with `ConnectionError` on its `failing_call`-th answer."""

    failing_call: int
    calls: int = 0

    async def astream(self, input: Any, *args: Any, **kwargs: Any) -> Any:  # noqa: A002
        self.calls += 1
        if self.calls == self.failing_call:
            raise ConnectionError
        async for chunk in super().astream(input, *args, **kwargs):
            yield chunk


async def test_answer_questions_records_error_and_continues(
    fake_embedder: FakeEmbedder, fake_reranker: FakeReranker
) -> None:
    replies = iter([AIMessage("First [1]."), AIMessage("Third [1].")])
    services = AnsweringServices(
        store=FakeStore(),  # ty: ignore[invalid-argument-type]
        embedder=fake_embedder,
        reranker=fake_reranker,
        chat_model=OneFailureChatModel(messages=replies, failing_call=2),
        settings=Settings(_env_file=None, source_count=2),
    )
    questions = [covered_question("one"), covered_question("two"), covered_question("three")]
    retrievals = [retrieval_for(question) for question in questions]

    outcomes = await answer_questions(services, retrievals)

    assert [outcome.retrieval for outcome in outcomes] == retrievals
    assert [outcome.question for outcome in outcomes] == questions
    assert outcomes[0].answer is not None
    assert outcomes[1].answer is None
    assert "Ollama is not reachable" in (outcomes[1].error or "")
    assert outcomes[2].answer is not None
    assert outcomes[2].answer.text.startswith("Third")


def answered(
    question: GoldenQuestion, text: str = BOOK_PART, coverage: Coverage = Coverage.COVERED
) -> AnswerOutcome:
    answer = Answer(text=text, references=[], coverage=coverage)
    return AnswerOutcome(retrieval=retrieval_for(question), answer=answer, error=None, seconds=2.0)


def failed(question: GoldenQuestion) -> AnswerOutcome:
    return AnswerOutcome(
        retrieval=retrieval_for(question), answer=None, error="Ollama is down", seconds=0.1
    )


def retrieval_for(question: GoldenQuestion) -> QuestionRetrieval:
    source = Source(number=1, chunk=make_candidate(1).chunk)
    return QuestionRetrieval(question=question, candidates=(), sources=(source,), seconds=0.1)


METRICS = AnswerMetrics(
    faithfulness="faithfulness",  # ty: ignore[invalid-argument-type]
    answer_relevancy="answer relevancy",  # ty: ignore[invalid-argument-type]
    contextual_precision="contextual precision",  # ty: ignore[invalid-argument-type]
    contextual_recall="contextual recall",  # ty: ignore[invalid-argument-type]
)


class RecordingJudge:
    """Stands in for `judge_answers`: scores every answer 0.5 and keeps what each metric got."""

    def __init__(self) -> None:
        self.answers_by_metric: dict[str, list[JudgedAnswer]] = {}

    async def __call__(self, metric: str, answers: Sequence[JudgedAnswer]) -> list[MetricVerdict]:
        self.answers_by_metric[metric] = list(answers)
        return [MetricVerdict(score=0.5, reason="half") for _ in answers]


@pytest.fixture
def judge(monkeypatch: pytest.MonkeyPatch) -> RecordingJudge:
    recording_judge = RecordingJudge()
    monkeypatch.setattr(answer_evaluation, "judge_answers", recording_judge)
    return recording_judge


async def score(outcomes: Sequence[AnswerOutcome]) -> AnswerEvaluation:
    return await score_answers(outcomes, METRICS)


async def test_score_answers_uses_book_part_for_faithfulness(judge: RecordingJudge) -> None:
    await score([answered(covered_question(), text=ANSWER_WITH_GENERAL_KNOWLEDGE)])

    [faithfulness_answer] = judge.answers_by_metric["faithfulness"]
    [relevancy_answer] = judge.answers_by_metric["answer relevancy"]
    assert faithfulness_answer.scored_text == BOOK_PART
    assert relevancy_answer.scored_text == ANSWER_WITH_GENERAL_KNOWLEDGE
    assert faithfulness_answer.source_texts == (make_candidate(1).chunk.text,)
    assert faithfulness_answer.expected_answer == "It replicates."


async def test_score_answers_leaves_not_covered_out_of_faithfulness(
    judge: RecordingJudge,
) -> None:
    abstaining = answered(covered_question("two"), coverage=Coverage.NOT_COVERED)

    evaluation = await score([answered(covered_question("one")), abstaining])

    assert [answer.question for answer in judge.answers_by_metric["faithfulness"]] == ["one"]
    assert len(judge.answers_by_metric["answer relevancy"]) == 2
    assert evaluation.scores.left_out_of_faithfulness == 1


async def test_score_answers_judges_covered_questions_only(judge: RecordingJudge) -> None:
    evaluation = await score(
        [answered(covered_question()), answered(UNCOVERED, coverage=Coverage.NOT_COVERED)]
    )

    for judged_answers in judge.answers_by_metric.values():
        assert [answer.question for answer in judged_answers] == ["What does a leader do?"]
    assert evaluation.scores.abstention_accuracy == 1.0
    assert evaluation.scores.faithfulness == 0.5


async def test_score_answers_counts_failed_questions_and_skips_them(
    judge: RecordingJudge,
) -> None:
    evaluation = await score([answered(covered_question("one")), failed(covered_question("two"))])

    assert evaluation.scores.failed_questions == 1
    assert len(judge.answers_by_metric["contextual recall"]) == 1
    assert evaluation.scores.latency.p50 == 2.0


async def test_score_answers_keeps_each_question_verdicts(judge: RecordingJudge) -> None:
    evaluation = await score([answered(covered_question()), answered(UNCOVERED)])

    covered_result, uncovered_result = evaluation.results
    covered_verdicts = covered_result.verdicts
    assert covered_result.outcome.question == covered_question()
    assert covered_verdicts["faithfulness"] == MetricVerdict(score=0.5, reason="half")
    assert set(covered_verdicts) == {
        "faithfulness",
        "answer relevancy",
        "contextual precision",
        "contextual recall",
    }
    assert uncovered_result.verdicts == {}
    del judge


async def test_score_answers_without_judged_answers_has_no_judge_means(
    judge: RecordingJudge,
) -> None:
    evaluation = await score([failed(covered_question()), answered(UNCOVERED)])

    assert evaluation.scores.faithfulness is None
    assert evaluation.scores.contextual_recall is None
    assert evaluation.scores.abstention_accuracy == 0.0
    del judge


async def test_score_answers_refuses_when_nothing_was_answered(judge: RecordingJudge) -> None:
    with pytest.raises(NothingAnsweredError, match="Ollama is down"):
        await score([failed(covered_question()), failed(UNCOVERED)])
    assert judge.answers_by_metric == {}
