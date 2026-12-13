import asyncio
from typing import TYPE_CHECKING, Any

from deepeval.metrics import (
    AnswerRelevancyMetric,
    ContextualPrecisionMetric,
    ContextualRecallMetric,
    FaithfulnessMetric,
)
from langchain_core.language_models import GenericFakeChatModel
from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda
from pydantic import BaseModel

from archon.entrypoints.evaluation.deepeval_judge import (
    JUDGE_TEMPERATURE,
    LangChainJudge,
    answer_metrics,
    build_judge,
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
