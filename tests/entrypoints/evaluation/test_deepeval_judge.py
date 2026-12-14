import asyncio
from typing import TYPE_CHECKING, Any

from deepeval.metrics import (
    AnswerRelevancyMetric,
    BaseMetric,
    ContextualPrecisionMetric,
    ContextualRecallMetric,
    FaithfulnessMetric,
)

# DeepEval's metric copy reads the fake metric's signature, annotations included, at runtime.
from deepeval.test_case import LLMTestCase  # noqa: TC002
from langchain_core.language_models import GenericFakeChatModel
from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda
from pydantic import BaseModel

from archon.entrypoints.evaluation.deepeval_judge import (
    JUDGE_TEMPERATURE,
    JudgedAnswer,
    LangChainJudge,
    MetricVerdict,
    answer_metrics,
    build_judge,
    judge_answers,
)

if TYPE_CHECKING:
    from collections.abc import Iterator

    from langchain_core.runnables import Runnable

MODEL_NAME = "judge-model"
UNUSED_URL = "http://localhost:1"
CONTEXT_WINDOW_TOKENS = 4096


class Verdict(BaseModel):
    verdict: str


class FakeJudgeChatModel(GenericFakeChatModel):
    """Replies with a fixed text, or with a `Verdict` when asked for structured output."""

    def with_structured_output(self, *_args: Any, **_kwargs: Any) -> Runnable[Any, Any]:
        return RunnableLambda(lambda _prompt: Verdict(verdict="yes"))


def make_judge() -> LangChainJudge:
    replies: Iterator[AIMessage] = iter([AIMessage(content="plain reply")] * 3)
    return LangChainJudge(FakeJudgeChatModel(messages=replies), MODEL_NAME)


def test_judge_returns_schema_instance_when_schema_given() -> None:
    assert make_judge().generate("Is it?", schema=Verdict) == Verdict(verdict="yes")


def test_judge_returns_text_without_schema() -> None:
    assert make_judge().generate("Is it?") == "plain reply"


def test_judge_async_matches_sync() -> None:
    judge = make_judge()

    assert asyncio.run(judge.a_generate("Is it?", schema=Verdict)) == Verdict(verdict="yes")
    assert asyncio.run(judge.a_generate("Is it?")) == "plain reply"


def test_judge_reports_its_model_name() -> None:
    assert make_judge().get_model_name() == MODEL_NAME


def test_build_judge_is_deterministic() -> None:
    judge = build_judge(MODEL_NAME, UNUSED_URL, CONTEXT_WINDOW_TOKENS)

    assert judge.load_model().temperature == JUDGE_TEMPERATURE == 0.0


def test_answer_metrics_use_the_judge_and_explain_their_scores() -> None:
    judge = make_judge()

    metrics = answer_metrics(judge)

    assert isinstance(metrics.faithfulness, FaithfulnessMetric)
    assert isinstance(metrics.answer_relevancy, AnswerRelevancyMetric)
    assert isinstance(metrics.contextual_precision, ContextualPrecisionMetric)
    assert isinstance(metrics.contextual_recall, ContextualRecallMetric)
    for metric in vars(metrics).values():
        assert metric.model is judge
        assert metric.async_mode is True
        assert metric.include_reason is True


class TextLengthMetric(BaseMetric):
    """Scores the scored text by its length, and records each test case it was given."""

    def __init__(self, threshold: float = 0.5, cases: list[LLMTestCase] | None = None) -> None:
        self.threshold = threshold
        self.cases = cases if cases is not None else []

    def measure(self, test_case: LLMTestCase, *_args: Any, **_kwargs: Any) -> float:
        raise NotImplementedError

    async def a_measure(self, test_case: LLMTestCase, *_args: Any, **_kwargs: Any) -> float:
        self.cases.append(test_case)
        self.score = len(test_case.actual_output or "") / 10
        self.reason = f"{len(test_case.actual_output or '')} characters"
        return self.score

    def is_successful(self) -> bool:
        return True

    @property
    def __name__(self) -> str:
        return "Text length"


JUDGED = [
    JudgedAnswer(
        question="What is a leader?",
        scored_text="A replica.",
        expected_answer="The replica that accepts writes.",
        source_texts=("Leaders accept writes.", "Followers copy them."),
    ),
    JudgedAnswer(
        question="What is a log?",
        scored_text="An append-only list.",
        expected_answer="An append-only sequence.",
        source_texts=("A log is append-only.",),
    ),
]


def test_judge_answers_gives_one_verdict_per_answer_in_order() -> None:
    verdicts = asyncio.run(judge_answers(TextLengthMetric(), JUDGED))

    assert verdicts == [
        MetricVerdict(score=1.0, reason="10 characters"),
        MetricVerdict(score=2.0, reason="20 characters"),
    ]


def test_judge_answers_hands_the_metric_each_answer_as_a_test_case() -> None:
    cases: list[LLMTestCase] = []

    asyncio.run(judge_answers(TextLengthMetric(cases=cases), JUDGED[:1]))

    [case] = cases
    assert case.input == "What is a leader?"
    assert case.actual_output == "A replica."
    assert case.expected_output == "The replica that accepts writes."
    assert case.retrieval_context == ["Leaders accept writes.", "Followers copy them."]
