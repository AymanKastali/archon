"""Answering the golden questions with the full pipeline, then scoring the answers: the judge's
four metrics, and the checks that need no judge."""

import statistics
from dataclasses import dataclass
from typing import TYPE_CHECKING

from archon.answering.answer import AskedQuestion
from archon.answering.events import ErrorEvent, FinalEvent
from archon.answering.graph import build_answering_graph, stream_answer
from archon.entrypoints.evaluation.deepeval_judge import JudgedAnswer, judge_answers
from archon.entrypoints.evaluation.results import (
    ANSWER_RELEVANCY,
    CONTEXTUAL_PRECISION,
    CONTEXTUAL_RECALL,
    FAITHFULNESS,
    AnswerScores,
)
from archon.entrypoints.evaluation.scoring import (
    abstention_accuracy,
    citation_hit_rate,
    coverage_breakdown,
    faithfulness_eligible,
    false_abstention_rate,
    latency_of,
)
from archon.logs import Stopwatch, get_logger

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from archon.answering.answer import Answer
    from archon.answering.graph import AnsweringGraph
    from archon.answering.services import AnsweringServices
    from archon.entrypoints.evaluation.deepeval_judge import (
        AnswerMetric,
        AnswerMetrics,
        MetricVerdict,
    )
    from archon.entrypoints.evaluation.golden_set import GoldenQuestion
    from archon.entrypoints.evaluation.scoring import QuestionRetrieval

NOTHING_ANSWERED_MESSAGE = "no question was answered: {first_failure}"

_log = get_logger(__name__)


class NothingAnsweredError(Exception):
    """Every answer failed, such as with Ollama down: there is nothing to score. The message
    carries the first failure, which says what to fix."""


# eq=False: each outcome is one event, told apart by identity, so it can key the judge's verdicts.
@dataclass(frozen=True, eq=False)
class AnswerOutcome:
    """What answering one golden question gave: the answer, or the sentence saying why it
    failed. The retrieval holds the sources the judge checks the answer against."""

    retrieval: QuestionRetrieval
    answer: Answer | None
    error: str | None
    seconds: float

    @property
    def question(self) -> GoldenQuestion:
        return self.retrieval.question


@dataclass(frozen=True)
class QuestionResult:
    """One question's outcome, and each metric's verdict on its answer, by metric name; no
    verdicts when the judge did not score it."""

    outcome: AnswerOutcome
    verdicts: dict[str, MetricVerdict]


@dataclass(frozen=True)
class AnswerEvaluation:
    scores: AnswerScores
    results: tuple[QuestionResult, ...]  # in question order


async def answer_questions(
    services: AnsweringServices, retrievals: Sequence[QuestionRetrieval]
) -> list[AnswerOutcome]:
    """Answers each retrieval's question alone, against every book, one at a time: one local
    model writes every answer. A failed answer is recorded, and the next question still runs."""
    graph = build_answering_graph(services)
    outcomes: list[AnswerOutcome] = []
    for question_number, retrieval in enumerate(retrievals, start=1):
        outcome = await _answer_question(graph, retrieval)
        _log.info(
            "question_answered",
            question_number=question_number,
            question_count=len(retrievals),
            failed=outcome.error is not None,
            seconds=outcome.seconds,
        )
        outcomes.append(outcome)
    return outcomes


async def _answer_question(graph: AnsweringGraph, retrieval: QuestionRetrieval) -> AnswerOutcome:
    stopwatch = Stopwatch()
    answer = None
    error = None
    asked_question = AskedQuestion(question=retrieval.question.question)
    async for event in stream_answer(graph, asked_question):
        if isinstance(event, FinalEvent):
            answer = event.answer
        elif isinstance(event, ErrorEvent):
            error = event.message
    return AnswerOutcome(
        retrieval=retrieval, answer=answer, error=error, seconds=stopwatch.elapsed_seconds()
    )


async def score_answers(
    outcomes: Sequence[AnswerOutcome], metrics: AnswerMetrics
) -> AnswerEvaluation:
    """Scores the answered questions. The judge scores covered questions only, since only they
    have an expected answer. Raises `NothingAnsweredError` when every answer failed."""
    answered = [
        _AnsweredQuestion(outcome, outcome.answer)
        for outcome in outcomes
        if outcome.answer is not None
    ]
    if not answered:
        first_failure = outcomes[0].error
        raise NothingAnsweredError(NOTHING_ANSWERED_MESSAGE.format(first_failure=first_failure))
    judged = [answered_question for answered_question in answered if answered_question.covered]
    verdicts_by_metric = await _judge_all(metrics, judged)
    scores = _answer_scores(outcomes, answered, verdicts_by_metric)
    results = tuple(
        QuestionResult(outcome, _verdicts_on(outcome, verdicts_by_metric)) for outcome in outcomes
    )
    return AnswerEvaluation(scores=scores, results=results)


async def _judge_all(
    metrics: AnswerMetrics, judged: Sequence[_AnsweredQuestion]
) -> dict[str, dict[AnswerOutcome, MetricVerdict]]:
    """Each metric's verdicts, by metric name, then by outcome. Faithfulness checks the book
    part against the sources, and leaves out abstentions, which have none to check; the other
    metrics read the whole answer."""
    faithfulness_judged = [
        judged_question
        for judged_question in judged
        if faithfulness_eligible(judged_question.answer)
    ]
    book_parts = {
        judged_question.outcome: judged_question.as_judged_answer(judged_question.answer.book_part)
        for judged_question in faithfulness_judged
    }
    full_texts = {
        judged_question.outcome: judged_question.as_judged_answer(judged_question.answer.text)
        for judged_question in judged
    }
    faithfulness_verdicts = await _judge(metrics.faithfulness, book_parts)
    relevancy_verdicts = await _judge(metrics.answer_relevancy, full_texts)
    precision_verdicts = await _judge(metrics.contextual_precision, full_texts)
    recall_verdicts = await _judge(metrics.contextual_recall, full_texts)
    return {
        FAITHFULNESS: faithfulness_verdicts,
        ANSWER_RELEVANCY: relevancy_verdicts,
        CONTEXTUAL_PRECISION: precision_verdicts,
        CONTEXTUAL_RECALL: recall_verdicts,
    }


async def _judge(
    metric: AnswerMetric, answers_by_outcome: Mapping[AnswerOutcome, JudgedAnswer]
) -> dict[AnswerOutcome, MetricVerdict]:
    verdicts = await judge_answers(metric, list(answers_by_outcome.values()))
    return dict(zip(answers_by_outcome, verdicts, strict=True))


def _answer_scores(
    outcomes: Sequence[AnswerOutcome],
    answered: Sequence[_AnsweredQuestion],
    verdicts_by_metric: Mapping[str, Mapping[AnswerOutcome, MetricVerdict]],
) -> AnswerScores:
    """The judge's means, and the judge-free checks over every answered question."""
    answered_questions = [answered_question.question for answered_question in answered]
    answers = [answered_question.answer for answered_question in answered]
    answer_seconds = [answered_question.outcome.seconds for answered_question in answered]
    judged_count = sum(1 for answered_question in answered if answered_question.covered)
    faithfulness_verdicts = verdicts_by_metric[FAITHFULNESS]
    return AnswerScores(
        faithfulness=_mean_score(faithfulness_verdicts),
        answer_relevancy=_mean_score(verdicts_by_metric[ANSWER_RELEVANCY]),
        contextual_precision=_mean_score(verdicts_by_metric[CONTEXTUAL_PRECISION]),
        contextual_recall=_mean_score(verdicts_by_metric[CONTEXTUAL_RECALL]),
        abstention_accuracy=abstention_accuracy(answered_questions, answers),
        false_abstention_rate=false_abstention_rate(answered_questions, answers),
        citation_hit_rate=citation_hit_rate(answered_questions, answers),
        coverage=coverage_breakdown(answered_questions, answers),
        latency=latency_of(answer_seconds),
        left_out_of_faithfulness=judged_count - len(faithfulness_verdicts),
        failed_questions=len(outcomes) - len(answered),
    )


def _mean_score(verdicts_by_outcome: Mapping[AnswerOutcome, MetricVerdict]) -> float | None:
    """The mean score, or None when the judge scored no answer."""
    scores = [verdict.score for verdict in verdicts_by_outcome.values()]
    if not scores:
        return None
    return statistics.fmean(scores)


def _verdicts_on(
    outcome: AnswerOutcome,
    verdicts_by_metric: Mapping[str, Mapping[AnswerOutcome, MetricVerdict]],
) -> dict[str, MetricVerdict]:
    return {
        metric_name: verdicts[outcome]
        for metric_name, verdicts in verdicts_by_metric.items()
        if outcome in verdicts
    }


@dataclass(frozen=True)
class _AnsweredQuestion:
    """An outcome that holds an answer, with that answer."""

    outcome: AnswerOutcome
    answer: Answer

    @property
    def question(self) -> GoldenQuestion:
        return self.outcome.question

    @property
    def covered(self) -> bool:
        return self.question.covered

    def as_judged_answer(self, scored_text: str) -> JudgedAnswer:
        """The answer as a metric reads it, scoring `scored_text`."""
        source_texts = tuple(source.chunk.text for source in self.outcome.retrieval.sources)
        return JudgedAnswer(
            question=self.question.question,
            scored_text=scored_text,
            expected_answer=self.question.expected_answer,
            source_texts=source_texts,
        )
