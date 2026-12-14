import json
from dataclasses import replace
from datetime import date
from typing import TYPE_CHECKING

from archon.answering.answer import Coverage
from archon.entrypoints.evaluation.deepeval_judge import MetricVerdict
from archon.entrypoints.evaluation.results import (
    AnswerDetails,
    AnswerScores,
    QuestionDetails,
    RunDescription,
    render_results,
    write_details,
    write_results,
)
from archon.entrypoints.evaluation.retrieval_metrics import Interval
from archon.entrypoints.evaluation.scoring import Latency, RetrievalScores

if TYPE_CHECKING:
    from pathlib import Path


def _run_description() -> RunDescription:
    return RunDescription(
        run_date=date(2026, 12, 13),
        git_commit="abc1234",
        golden_set_size=33,
        covered_question_count=27,
        golden_set_sha256="deadbeef",
        chat_model="chat-model",
        judge_model="judge-model",
        embedding_model="embedding-model",
        reranker_model="reranker-model",
        candidate_count=20,
        source_count=6,
        chunk_max_tokens=512,
    )


def _retrieval_scores(hit_rate: Interval | None = None) -> RetrievalScores:
    interval = hit_rate or Interval(0.5, 0.4, 0.6)
    return RetrievalScores(
        k=6,
        hit_rate=interval,
        mrr=Interval(0.3, 0.2, 0.4),
        ndcg=Interval(0.25, 0.1, 0.35),
        candidate_recall=0.9,
        latency=Latency(p50=0.12, p95=0.34),
    )


def _answer_scores() -> AnswerScores:
    return AnswerScores(
        faithfulness=0.71,
        answer_relevancy=0.72,
        contextual_precision=0.73,
        contextual_recall=0.74,
        abstention_accuracy=0.83,
        false_abstention_rate=0.07,
        citation_hit_rate=0.81,
        coverage={Coverage.COVERED: 20, Coverage.PARTIALLY_COVERED: 4, Coverage.NOT_COVERED: 3},
        latency=Latency(p50=11.0, p95=19.0),
        left_out_of_faithfulness=5,
        failed_questions=1,
    )


def test_render_results_has_one_row_per_variant() -> None:
    retrieval = {"full pipeline": _retrieval_scores(), "dense only": _retrieval_scores()}

    text = render_results(_run_description(), retrieval, answers=None)

    assert "| full pipeline |" in text
    assert "| dense only |" in text
    assert "abc1234" in text
    assert "deadbeef" in text


def test_retrieval_table_header_takes_k_from_the_scores() -> None:
    scores_over_three_sources = replace(_retrieval_scores(), k=3)

    text = render_results(
        _run_description(), {"full pipeline": scores_over_three_sources}, answers=None
    )

    assert "hit rate@3" in text
    assert "nDCG@3" in text


def test_render_results_formats_interval() -> None:
    retrieval = {"full pipeline": _retrieval_scores(Interval(0.8125, 0.6667, 0.9259))}

    text = render_results(_run_description(), retrieval, answers=None)

    assert "0.81 [0.67–0.93]" in text


def test_render_results_without_answers_has_no_answer_table() -> None:
    text = render_results(_run_description(), {"full pipeline": _retrieval_scores()}, answers=None)

    assert "faithfulness" not in text.lower()
    assert "Coverage" not in text


def test_render_results_with_answers_has_answer_table_and_coverage() -> None:
    text = render_results(
        _run_description(), {"full pipeline": _retrieval_scores()}, answers=_answer_scores()
    )

    assert "0.71" in text
    assert "0.83" in text
    assert "covered 20, partially covered 4, not covered 3" in text


def test_render_results_states_caveats_and_left_out_count() -> None:
    text = render_results(
        _run_description(), {"full pipeline": _retrieval_scores()}, answers=_answer_scores()
    )

    assert "With 27 covered questions" in text
    assert "biased and indicative only" in text
    assert "5 answers" in text
    assert "1 question(s) failed" in text


def test_render_results_shows_a_mean_nothing_was_scored_on_as_not_available() -> None:
    nothing_judged = replace(_answer_scores(), faithfulness=None)

    text = render_results(
        _run_description(), {"full pipeline": _retrieval_scores()}, answers=nothing_judged
    )

    assert "| n/a | 0.72 |" in text


def test_write_results_creates_folder(tmp_path: Path) -> None:
    path = tmp_path / "eval" / "results.md"

    write_results(path, "# Evaluation results\n")

    assert path.read_text() == "# Evaluation results\n"


def test_write_details_creates_folder(tmp_path: Path) -> None:
    path = tmp_path / "runs" / "details.json"
    details = QuestionDetails(
        question="What is a saga?",
        covered=True,
        sources_by_variant={"full pipeline": ["DDIA, p. 12"]},
        answer=AnswerDetails(
            text="A sequence of local transactions [1].",
            coverage=Coverage.COVERED,
            error=None,
            seconds=9.5,
            verdicts={"faithfulness": MetricVerdict(score=1.0, reason="supported")},
        ),
    )

    write_details(path, [details])

    assert json.loads(path.read_text()) == [
        {
            "question": "What is a saga?",
            "covered": True,
            "sources_by_variant": {"full pipeline": ["DDIA, p. 12"]},
            "answer": {
                "text": "A sequence of local transactions [1].",
                "coverage": "covered",
                "error": None,
                "seconds": 9.5,
                "verdicts": {"faithfulness": {"score": 1.0, "reason": "supported"}},
            },
        }
    ]
