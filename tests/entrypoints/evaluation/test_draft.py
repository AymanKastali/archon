import sys
from types import SimpleNamespace

import pytest

from archon.entrypoints.evaluation import draft
from archon.entrypoints.evaluation.drafting import draft_from_chunk
from archon.entrypoints.evaluation.golden_set import (
    DRAFT_PATH,
    GOLDEN_SET_PATH,
    load_golden_set,
    save_draft,
)
from tests.entrypoints.evaluation.conftest import FakeStore, make_chunk


def run_draft_on(monkeypatch: pytest.MonkeyPatch, store: FakeStore) -> int | str | None:
    """Run the drafting command on `store` and return its exit code."""
    monkeypatch.setattr(sys, "argv", [draft.COMMAND_NAME])
    monkeypatch.setattr(draft, "build_text_embedder", lambda _: SimpleNamespace(dimension=4))
    monkeypatch.setattr(draft, "connect_library_store", lambda *_: store)
    with pytest.raises(SystemExit) as exited:
        draft.main()
    return exited.value.code


def one_error_line(capsys: pytest.CaptureFixture[str]) -> str:
    error_lines = capsys.readouterr().err.strip().splitlines()
    assert len(error_lines) == 1
    return error_lines[0]


def test_draft_on_empty_library_stops_with_one_line(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    exit_code = run_draft_on(monkeypatch, FakeStore({}))

    assert exit_code == 1
    assert "make ingest" in one_error_line(capsys)


def test_draft_without_content_chunks_stops_with_one_line(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    front_matter_only = FakeStore({"DDIA": [make_chunk("DDIA", 1, chapter="Preface")]})

    exit_code = run_draft_on(monkeypatch, front_matter_only)

    assert exit_code == 1
    assert "no content chunks" in one_error_line(capsys)


def test_finalize_writes_the_reviewed_entries_and_prints_counts(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    reviewed = draft_from_chunk(make_chunk("DDIA", 1), "What is replication?", "Copies.")
    not_reviewed = draft_from_chunk(make_chunk("DDIA", 9), "What is a leader?", "A replica.")
    DRAFT_PATH.parent.mkdir(parents=True)
    save_draft(DRAFT_PATH, [reviewed.model_copy(update={"reviewed": True}), not_reviewed])
    monkeypatch.setattr(sys, "argv", [draft.COMMAND_NAME, "--finalize"])

    draft.main()

    assert [question.question for question in load_golden_set(GOLDEN_SET_PATH)] == [
        "What is replication?"
    ]
    assert "DDIA: 1" in capsys.readouterr().out


def test_finalize_without_a_draft_stops_with_one_line(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(sys, "argv", [draft.COMMAND_NAME, "--finalize"])

    with pytest.raises(SystemExit) as exited:
        draft.main()

    assert exited.value.code == 1
    assert str(DRAFT_PATH) in one_error_line(capsys)


def test_finalize_with_a_malformed_draft_stops_with_one_line(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    DRAFT_PATH.parent.mkdir(parents=True)
    DRAFT_PATH.write_text("[{not json", encoding="utf-8")
    monkeypatch.setattr(sys, "argv", [draft.COMMAND_NAME, "--finalize"])

    with pytest.raises(SystemExit) as exited:
        draft.main()

    assert exited.value.code == 1
    error_line = one_error_line(capsys)
    assert str(DRAFT_PATH) in error_line
    assert "eval/README.md" in error_line
