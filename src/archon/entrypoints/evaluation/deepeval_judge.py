"""The judge model DeepEval scores answers with: Archon's own chat model behind DeepEval's
interface, the four answer metrics built on it, and judging answers with one of them."""

import asyncio
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, cast

from deepeval.metrics import (
    AnswerRelevancyMetric,
    ContextualPrecisionMetric,
    ContextualRecallMetric,
    FaithfulnessMetric,
)
from deepeval.metrics.utils import copy_metrics
from deepeval.models import DeepEvalBaseLLM
from deepeval.test_case import LLMTestCase

from archon.answering.chat_model import build_chat_model

if TYPE_CHECKING:
    from collections.abc import Sequence

    from deepeval.metrics import BaseMetric
    from langchain_core.language_models import BaseChatModel
    from pydantic import BaseModel

# The same input must earn the same score on every run.
JUDGE_TEMPERATURE = 0.0
# One local model serves the judge calls, so more than two at once only queue.
JUDGE_CONCURRENCY = 2

# Any of DeepEval's metrics, named here so the rest of the evaluation never imports DeepEval.
type AnswerMetric = BaseMetric


class LangChainJudge(DeepEvalBaseLLM):
    """Gives DeepEval a LangChain chat model to judge with. `generate` returns a schema instance
    when given a schema, else text; DeepEval takes both from a custom model as is, with no cost."""

    def __init__(self, chat_model: BaseChatModel, model_name: str) -> None:
        self._chat_model = chat_model
        self._model_name = model_name
        super().__init__(model_name)

    def load_model(self) -> Any:  # noqa: ANN401 (DeepEval's base type is not a chat model)
        return self._chat_model

    def generate(self, prompt: str, schema: type[BaseModel] | None = None) -> Any:  # noqa: ANN401 (text or schema instance)
        if schema is None:
            return self._chat_model.invoke(prompt).text
        return self._chat_model.with_structured_output(schema).invoke(prompt)

    async def a_generate(self, prompt: str, schema: type[BaseModel] | None = None) -> Any:  # noqa: ANN401 (text or schema instance)
        if schema is None:
            reply = await self._chat_model.ainvoke(prompt)
            return reply.text
        return await self._chat_model.with_structured_output(schema).ainvoke(prompt)

    def get_model_name(self) -> str:
        return self._model_name


@dataclass(frozen=True)
class AnswerMetrics:
    faithfulness: FaithfulnessMetric
    answer_relevancy: AnswerRelevancyMetric
    contextual_precision: ContextualPrecisionMetric
    contextual_recall: ContextualRecallMetric


def build_judge(model_name: str, base_url: str, context_window_tokens: int) -> LangChainJudge:
    chat_model = build_chat_model(model_name, base_url, context_window_tokens, JUDGE_TEMPERATURE)
    return LangChainJudge(chat_model, model_name)


def answer_metrics(judge: LangChainJudge) -> AnswerMetrics:
    return AnswerMetrics(
        faithfulness=FaithfulnessMetric(model=judge, async_mode=True, include_reason=True),
        answer_relevancy=AnswerRelevancyMetric(model=judge, async_mode=True, include_reason=True),
        contextual_precision=ContextualPrecisionMetric(
            model=judge, async_mode=True, include_reason=True
        ),
        contextual_recall=ContextualRecallMetric(model=judge, async_mode=True, include_reason=True),
    )


@dataclass(frozen=True)
class JudgedAnswer:
    """What a metric reads about one answer: the text it scores, and what to score it against."""

    question: str
    scored_text: str  # the answer's full text, or only its book part, depending on the metric
    expected_answer: str
    source_texts: tuple[str, ...]


@dataclass(frozen=True)
class MetricVerdict:
    score: float
    reason: str | None


async def judge_answers(
    metric: AnswerMetric, answers: Sequence[JudgedAnswer]
) -> list[MetricVerdict]:
    """The metric's verdict on each answer, in order, with at most `JUDGE_CONCURRENCY` judge
    calls at a time. A judge failure is raised: an answer is never scored as if it had passed."""
    concurrency_limit = asyncio.Semaphore(JUDGE_CONCURRENCY)

    async def judge(answer: JudgedAnswer) -> MetricVerdict:
        async with concurrency_limit:
            return await _verdict_of(metric, answer)

    return await asyncio.gather(*(judge(answer) for answer in answers))


async def _verdict_of(metric: AnswerMetric, answer: JudgedAnswer) -> MetricVerdict:
    # A metric keeps its last score on itself, so each answer is judged by its own copy, of the
    # same type as the original.
    [metric_copy] = copy_metrics([metric])
    answer_metric = cast("AnswerMetric", metric_copy)
    test_case = LLMTestCase(
        input=answer.question,
        actual_output=answer.scored_text,
        expected_output=answer.expected_answer,
        retrieval_context=list(answer.source_texts),
    )
    score = await answer_metric.a_measure(test_case, _show_indicator=False)
    return MetricVerdict(score=score, reason=answer_metric.reason)
