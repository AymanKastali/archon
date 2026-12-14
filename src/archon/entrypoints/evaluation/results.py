"""The evaluation's outputs: the Markdown results file and the per-question details file."""

import json
from dataclasses import asdict, dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence
    from datetime import date
    from pathlib import Path

    from archon.answering.answer import Coverage
    from archon.entrypoints.evaluation.deepeval_judge import MetricVerdict
    from archon.entrypoints.evaluation.retrieval_metrics import Interval
    from archon.entrypoints.evaluation.scoring import Latency, RetrievalScores

# The answer metrics' names, in the answer table and the per-question details.
FAITHFULNESS = "faithfulness"
ANSWER_RELEVANCY = "answer relevancy"
CONTEXTUAL_PRECISION = "contextual precision"
CONTEXTUAL_RECALL = "contextual recall"
# A judge mean over no answers: none was left to judge, which is not a score of 0.
NOT_AVAILABLE = "n/a"

CAVEATS = (
    "Answer scores come from a 9-billion-parameter local judge grading answers written by the "
    "same model, so they are biased and indicative only. With {covered} covered questions, "
    "differences smaller than the intervals shown are noise. Questions were drafted by the "
    "same model from the books, then reviewed by hand."
)


@dataclass(frozen=True)
class RunDescription:
    run_date: date
    git_commit: str
    golden_set_size: int
    covered_question_count: int
    golden_set_sha256: str
    chat_model: str
    judge_model: str
    embedding_model: str
    reranker_model: str
    candidate_count: int
    source_count: int
    chunk_max_tokens: int


@dataclass(frozen=True)
class AnswerScores:
    """The full pipeline's answer scores. A judge mean is None when the judge scored no answer."""

    faithfulness: float | None
    answer_relevancy: float | None
    contextual_precision: float | None
    contextual_recall: float | None
    abstention_accuracy: float
    false_abstention_rate: float
    citation_hit_rate: float
    coverage: dict[Coverage, int]
    latency: Latency
    left_out_of_faithfulness: int
    failed_questions: int


def render_results(
    run: RunDescription,
    retrieval: Mapping[str, RetrievalScores],
    answers: AnswerScores | None,
) -> str:
    sections = [_render_header(run), _render_retrieval_table(run, retrieval)]
    if answers is not None:
        sections.append(_render_answer_table(answers))
        sections.append(_render_answer_notes(answers))
    sections.append(CAVEATS.format(covered=run.covered_question_count))
    return "\n\n".join(sections) + "\n"


@dataclass(frozen=True)
class QuestionDetails:
    """What the evaluation saw for one golden question: enough to see why it scored badly."""

    question: str
    covered: bool
    sources_by_variant: dict[str, list[str]]  # each variant's sources, as reference labels
    answer: AnswerDetails | None  # None when only retrieval was scored


@dataclass(frozen=True)
class AnswerDetails:
    text: str | None  # None when answering failed
    coverage: Coverage | None
    error: str | None
    seconds: float
    verdicts: dict[str, MetricVerdict]  # by metric name; empty when the judge skipped it


def write_results(path: Path, results: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(results)


def write_details(path: Path, details: Sequence[QuestionDetails]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    details_records = [asdict(question_details) for question_details in details]
    path.write_text(json.dumps(details_records, indent=2, ensure_ascii=False) + "\n")


def _render_header(run: RunDescription) -> str:
    return "\n".join(
        [
            "# Evaluation results",
            "",
            f"- Run date: {run.run_date.isoformat()}",
            f"- Git commit: {run.git_commit}",
            f"- Golden set: {run.golden_set_size} questions, SHA-256 {run.golden_set_sha256}",
            f"- Chat model: {run.chat_model}; judge model: {run.judge_model}",
            f"- Embedding model: {run.embedding_model}; reranker model: {run.reranker_model}",
            (
                f"- candidate_count {run.candidate_count}, source_count {run.source_count}, "
                f"chunk_max_tokens {run.chunk_max_tokens}"
            ),
        ]
    )


def _render_retrieval_table(run: RunDescription, retrieval: Mapping[str, RetrievalScores]) -> str:
    k = _source_count_of(retrieval)
    columns = [
        "variant",
        f"hit rate@{k}",
        "MRR",
        f"nDCG@{k}",
        f"candidate recall@{run.candidate_count}",
        "latency p50 / p95 (s)",
    ]
    rows = [
        [
            variant_name,
            _format_interval(scores.hit_rate),
            _format_interval(scores.mrr),
            _format_interval(scores.ndcg),
            f"{scores.candidate_recall:.2f}",
            _format_latency(scores.latency),
        ]
        for variant_name, scores in retrieval.items()
    ]
    return "## Retrieval\n\n" + _markdown_table(columns, rows)


def _source_count_of(retrieval: Mapping[str, RetrievalScores]) -> int:
    """The `k` of the scores: every variant is scored over the same number of sources."""
    return next(iter(retrieval.values())).k


def _render_answer_table(answers: AnswerScores) -> str:
    columns = [
        FAITHFULNESS,
        ANSWER_RELEVANCY,
        CONTEXTUAL_PRECISION,
        CONTEXTUAL_RECALL,
        "abstention accuracy",
        "false abstention rate",
        "citation hit rate",
        "latency p50 / p95 (s)",
    ]
    row = [
        _format_judge_mean(answers.faithfulness),
        _format_judge_mean(answers.answer_relevancy),
        _format_judge_mean(answers.contextual_precision),
        _format_judge_mean(answers.contextual_recall),
        f"{answers.abstention_accuracy:.2f}",
        f"{answers.false_abstention_rate:.2f}",
        f"{answers.citation_hit_rate:.2f}",
        _format_latency(answers.latency),
    ]
    return "## Answers (full pipeline)\n\n" + _markdown_table(columns, [row])


def _format_judge_mean(mean: float | None) -> str:
    if mean is None:
        return NOT_AVAILABLE
    return f"{mean:.2f}"


def _render_answer_notes(answers: AnswerScores) -> str:
    coverage_counts = ", ".join(
        f"{coverage.value} {count}" for coverage, count in answers.coverage.items()
    )
    return "\n\n".join(
        [
            f"Coverage of the covered questions: {coverage_counts}.",
            (
                f"{answers.left_out_of_faithfulness} answers were left out of the faithfulness "
                f"mean (answered not covered). "
                f"{answers.failed_questions} question(s) failed during the run."
            ),
        ]
    )


def _markdown_table(columns: Sequence[str], rows: Sequence[Sequence[str]]) -> str:
    header = _markdown_row(columns)
    separator = _markdown_row(["---"] * len(columns))
    body = [_markdown_row(row) for row in rows]
    return "\n".join([header, separator, *body])


def _markdown_row(cells: Sequence[str]) -> str:
    return "| " + " | ".join(cells) + " |"


def _format_interval(interval: Interval) -> str:
    return f"{interval.mean:.2f} [{interval.low:.2f}–{interval.high:.2f}]"


def _format_latency(latency: Latency) -> str:
    return f"{latency.p50:.2f} / {latency.p95:.2f}"
