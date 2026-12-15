import json
import sys
from typing import TYPE_CHECKING

import pytest
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage

from archon.answering.services import AnsweringServices
from archon.entrypoints.evaluation import answer_evaluation, run
from archon.entrypoints.evaluation.deepeval_judge import MetricVerdict
from archon.entrypoints.evaluation.golden_set import (
    GOLDEN_SET_PATH,
    ExpectedPassage,
    GoldenQuestion,
    save_golden_set,
)
from archon.library.store import LibraryUnreachableError
from archon.settings import Settings
from tests.answering.conftest import FakeStore

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from langchain_core.language_models import BaseChatModel

    from archon.entrypoints.evaluation.deepeval_judge import JudgedAnswer
    from tests.conftest import FakeEmbedder, FakeReranker

LIBRARY_UNREACHABLE = "The library is not reachable at http://localhost:6333"
ANSWER_TEXT = "Leaders replicate their log [1]."

COVERED = GoldenQuestion(
    question="What does a leader do?",
    expected_answer="It replicates its log.",
    expected_passages=(ExpectedPassage(book_title="DDIA", page_start=1, page_end=1),),
    covered=True,
)
UNCOVERED = GoldenQuestion(
    question="How does CSS grid work?", expected_answer="", expected_passages=(), covered=False
)


class LibraryStoreWithBooks(FakeStore):
    """The answering fake store, holding the books it is given."""

    def __init__(self, book_titles: Sequence[str] = ("DDIA",)) -> None:
        super().__init__()
        self._book_titles = list(book_titles)

    def indexed_books(self) -> dict[str, str]:
        return {title: f"fingerprint-{title}" for title in self._book_titles}


class UnreachableLibraryStore(FakeStore):
    def indexed_books(self) -> dict[str, str]:
        raise LibraryUnreachableError(LIBRARY_UNREACHABLE)


class FailingChatModel(GenericFakeChatModel):
    async def astream(self, *_args: object, **_kwargs: object) -> object:
        raise ConnectionError
        yield  # an async generator, like the real one


def replying(*replies: str) -> GenericFakeChatModel:
    return GenericFakeChatModel(messages=iter([AIMessage(reply) for reply in replies]))


@pytest.fixture
def golden_set_saved() -> None:
    GOLDEN_SET_PATH.parent.mkdir(parents=True)
    save_golden_set(GOLDEN_SET_PATH, [COVERED, UNCOVERED])


@pytest.fixture
def use_services(
    monkeypatch: pytest.MonkeyPatch, fake_embedder: FakeEmbedder, fake_reranker: FakeReranker
) -> Callable[..., None]:
    """Makes the command build its services from the given store and chat model."""

    def use(store: FakeStore, chat_model: BaseChatModel | None = None) -> None:
        services = AnsweringServices(
            store=store,  # ty: ignore[invalid-argument-type]
            embedder=fake_embedder,
            reranker=fake_reranker,
            chat_model=chat_model or replying(),
            settings=Settings(_env_file=None, source_count=2),
        )
        monkeypatch.setattr(run, "build_answering_services", lambda _: services)

    return use


async def half_marks(_metric: object, answers: Sequence[JudgedAnswer]) -> list[MetricVerdict]:
    return [MetricVerdict(score=0.5, reason="half") for _ in answers]


def run_eval(monkeypatch: pytest.MonkeyPatch, *arguments: str) -> int | str | None:
    """Run the command and return its exit code, or None when it finished without exiting."""
    monkeypatch.setattr(sys, "argv", [run.COMMAND_NAME, *arguments])
    try:
        run.main()
    except SystemExit as exited:
        return exited.code
    return None


def one_error_line(capsys: pytest.CaptureFixture[str]) -> str:
    error_lines = capsys.readouterr().err.strip().splitlines()
    assert len(error_lines) == 1
    return error_lines[0]


def test_main_refuses_missing_golden_set(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    exit_code = run_eval(monkeypatch)

    assert exit_code == 1
    assert "eval/README.md" in one_error_line(capsys)


@pytest.mark.usefixtures("golden_set_saved")
def test_main_on_empty_library_stops_with_one_line(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    use_services: Callable[..., None],
) -> None:
    use_services(LibraryStoreWithBooks(book_titles=()))

    exit_code = run_eval(monkeypatch)

    assert exit_code == 1
    assert "make ingest" in one_error_line(capsys)


@pytest.mark.usefixtures("golden_set_saved")
def test_main_with_library_unreachable_stops_with_one_line(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    use_services: Callable[..., None],
) -> None:
    use_services(UnreachableLibraryStore())

    exit_code = run_eval(monkeypatch)

    assert exit_code == 1
    assert LIBRARY_UNREACHABLE in one_error_line(capsys)


@pytest.mark.usefixtures("golden_set_saved")
def test_main_retrieval_only_writes_results_without_answer_table(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    use_services: Callable[..., None],
) -> None:
    use_services(LibraryStoreWithBooks())

    exit_code = run_eval(monkeypatch, "--retrieval-only")

    assert exit_code is None
    results = run.RESULTS_PATH.read_text()
    assert "## Retrieval" in results
    assert "| full pipeline |" in results
    assert "## Answers" not in results
    assert str(run.RESULTS_PATH) in capsys.readouterr().out
    [details_path] = run.RUNS_DIR.iterdir()
    details = json.loads(details_path.read_text())
    assert [entry["question"] for entry in details] == [COVERED.question, UNCOVERED.question]
    assert details[0]["answer"] is None


@pytest.mark.usefixtures("golden_set_saved")
def test_main_scores_answers_and_writes_their_details(
    monkeypatch: pytest.MonkeyPatch, use_services: Callable[..., None]
) -> None:
    use_services(LibraryStoreWithBooks(), replying(ANSWER_TEXT, ANSWER_TEXT))
    monkeypatch.setattr(answer_evaluation, "judge_answers", half_marks)

    exit_code = run_eval(monkeypatch)

    assert exit_code is None
    assert "## Answers (full pipeline)" in run.RESULTS_PATH.read_text()
    [details_path] = run.RUNS_DIR.iterdir()
    covered_details, uncovered_details = json.loads(details_path.read_text())
    assert len(covered_details["sources_by_variant"]["dense only"]) == 2
    assert covered_details["answer"]["text"] == ANSWER_TEXT
    assert covered_details["answer"]["verdicts"]["faithfulness"] == {
        "score": 0.5,
        "reason": "half",
    }
    assert uncovered_details["answer"]["verdicts"] == {}


@pytest.mark.usefixtures("golden_set_saved")
def test_main_stops_when_no_question_is_answered(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    use_services: Callable[..., None],
) -> None:
    use_services(LibraryStoreWithBooks(), FailingChatModel(messages=iter([])))

    exit_code = run_eval(monkeypatch)

    assert exit_code == 1
    # Each failed answer is logged as it happens; the stop's own line comes last.
    last_error_line = capsys.readouterr().err.strip().splitlines()[-1]
    assert last_error_line.startswith(f"{run.COMMAND_NAME}: no question was answered")
    assert "Ollama is not reachable" in last_error_line
    assert not run.RESULTS_PATH.exists()


async def judge_unreachable(_metric: object, _answers: object) -> list[MetricVerdict]:
    raise ConnectionError


async def judge_broken(_metric: object, _answers: object) -> list[MetricVerdict]:
    message = "the judge replied with malformed output"
    raise ValueError(message)


@pytest.mark.usefixtures("golden_set_saved")
def test_main_stops_when_the_judge_is_unreachable(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    use_services: Callable[..., None],
) -> None:
    use_services(LibraryStoreWithBooks(), replying(ANSWER_TEXT, ANSWER_TEXT))
    monkeypatch.setattr(answer_evaluation, "judge_answers", judge_unreachable)

    exit_code = run_eval(monkeypatch)

    assert exit_code == 1
    last_error_line = capsys.readouterr().err.strip().splitlines()[-1]
    assert last_error_line.startswith(f"{run.COMMAND_NAME}: Ollama is not reachable")
    assert not run.RESULTS_PATH.exists()


@pytest.mark.usefixtures("golden_set_saved")
def test_main_logs_an_unknown_judge_failure_as_a_crash(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    use_services: Callable[..., None],
) -> None:
    use_services(LibraryStoreWithBooks(), replying(ANSWER_TEXT, ANSWER_TEXT))
    monkeypatch.setattr(answer_evaluation, "judge_answers", judge_broken)

    exit_code = run_eval(monkeypatch)

    assert exit_code == 1
    assert "crashed" in capsys.readouterr().err
    assert not run.RESULTS_PATH.exists()


def test_current_commit_hash_outside_a_checkout_is_unknown(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Git sets GIT_DIR for hooks run from a worktree, which points git back at the checkout.
    monkeypatch.delenv("GIT_DIR", raising=False)
    assert run.current_commit_hash() == run.UNKNOWN_COMMIT
