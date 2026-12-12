import json
import logging
import sys
import time
import warnings
from datetime import UTC, datetime
from typing import TYPE_CHECKING

from archon.logs import Stopwatch, configure_logging, get_logger

if TYPE_CHECKING:
    import pytest


def json_events(error_output: str) -> list[dict]:
    return [json.loads(line) for line in error_output.splitlines() if line.strip()]


def test_console_format_renders_an_event_and_its_fields_on_one_line(
    capsys: pytest.CaptureFixture[str],
) -> None:
    configure_logging("info", "console")
    get_logger("archon.test").info("book_stored", title="DDIA", chunks=612)
    output = capsys.readouterr()
    lines = output.err.splitlines()
    assert len(lines) == 1
    for expected in ["book_stored", "title=DDIA", "chunks=612", "info"]:
        assert expected in lines[0]
    assert output.out == ""


def test_console_format_has_no_colors_when_stderr_is_not_a_terminal(
    capsys: pytest.CaptureFixture[str],
) -> None:
    configure_logging("info", "console")
    get_logger("archon.test").info("book_stored", title="DDIA")
    assert "\x1b[" not in capsys.readouterr().err


def test_json_format_renders_one_object_per_event(capsys: pytest.CaptureFixture[str]) -> None:
    configure_logging("info", "json")
    log = get_logger("archon.test")
    log.info("book_stored", title="DDIA")
    log.info("book_skipped", title="Kafka")
    events = json_events(capsys.readouterr().err)
    assert len(events) == 2
    first = events[0]
    assert first["event"] == "book_stored"
    assert first["level"] == "info"
    assert first["logger"] == "archon.test"
    assert first["title"] == "DDIA"
    assert datetime.fromisoformat(first["timestamp"]).tzinfo == UTC


def test_json_format_keeps_non_ascii_fields_parseable(capsys: pytest.CaptureFixture[str]) -> None:
    configure_logging("info", "json")
    title = 'Kafka — "The Guide"'
    get_logger("archon.test").info("book_stored", title=title)
    assert json_events(capsys.readouterr().err)[0]["title"] == title


def test_archon_debug_event_appears_only_at_debug_level(
    capsys: pytest.CaptureFixture[str],
) -> None:
    configure_logging("info", "json")
    get_logger("archon.test").debug("detail")
    assert capsys.readouterr().err == ""
    configure_logging("debug", "json")
    get_logger("archon.test").debug("detail")
    assert len(json_events(capsys.readouterr().err)) == 1


def test_outside_library_info_is_hidden_and_warning_shown(
    capsys: pytest.CaptureFixture[str],
) -> None:
    configure_logging("debug", "json")
    outside_logger = logging.getLogger("docling")
    outside_logger.info("chatty")
    outside_logger.warning("careful")
    events = json_events(capsys.readouterr().err)
    assert len(events) == 1
    assert events[0]["event"] == "careful"
    assert events[0]["logger"] == "docling"
    assert events[0]["level"] == "warning"


def test_outside_library_warning_is_hidden_at_error_level(
    capsys: pytest.CaptureFixture[str],
) -> None:
    configure_logging("error", "json")
    logging.getLogger("docling").warning("careful")
    assert capsys.readouterr().err == ""


def test_python_warning_comes_out_as_a_log_event(capsys: pytest.CaptureFixture[str]) -> None:
    configure_logging("info", "json")
    with warnings.catch_warnings():
        warnings.simplefilter("always")
        warnings.warn("old API", DeprecationWarning, stacklevel=1)
    events = json_events(capsys.readouterr().err)
    assert len(events) == 1
    assert events[0]["logger"] == "py.warnings"
    assert "old API" in events[0]["event"]


def test_library_with_its_own_handler_logs_once_in_the_shared_format(
    capsys: pytest.CaptureFixture[str],
) -> None:
    propagating_library = logging.getLogger("huggingface_hub")
    propagating_library.addHandler(logging.StreamHandler(sys.stderr))
    isolated_library = logging.getLogger("transformers")
    isolated_library.addHandler(logging.StreamHandler(sys.stderr))
    isolated_library.propagate = False
    configure_logging("info", "json")
    propagating_library.warning("hub warning")
    isolated_library.warning("transformers warning")
    events = json_events(capsys.readouterr().err)
    assert [event["event"] for event in events] == ["hub warning", "transformers warning"]


def log_crashed_while_handling_an_error() -> None:
    error = ValueError("bad value")
    try:
        raise error
    except ValueError:
        get_logger("archon.test").exception("crashed")


def test_exception_in_json_format_is_a_structured_field(
    capsys: pytest.CaptureFixture[str],
) -> None:
    configure_logging("info", "json")
    log_crashed_while_handling_an_error()
    events = json_events(capsys.readouterr().err)
    assert len(events) == 1
    assert events[0]["event"] == "crashed"
    assert events[0]["level"] == "error"
    assert events[0]["exception"][0]["exc_type"] == "ValueError"


def test_exception_in_console_format_shows_a_traceback(
    capsys: pytest.CaptureFixture[str],
) -> None:
    configure_logging("info", "console")
    log_crashed_while_handling_an_error()
    error_output = capsys.readouterr().err
    assert "ValueError" in error_output
    assert "Traceback" in error_output


def test_configuring_twice_leaves_one_handler(capsys: pytest.CaptureFixture[str]) -> None:
    configure_logging("info", "json")
    configure_logging("info", "json")
    assert len(logging.getLogger().handlers) == 1
    get_logger("archon.test").info("book_stored")
    assert len(json_events(capsys.readouterr().err)) == 1


def test_stopwatch_gives_elapsed_seconds_to_one_decimal(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(time, "perf_counter", lambda: 9.66)
    stopwatch = Stopwatch()
    monkeypatch.setattr(time, "perf_counter", lambda: 12.0)
    assert stopwatch.elapsed_seconds() == 2.3


def test_console_traceback_has_no_colors_when_stderr_is_not_a_terminal(
    capsys: pytest.CaptureFixture[str],
) -> None:
    configure_logging("info", "console")
    log_crashed_while_handling_an_error()
    assert "\x1b[" not in capsys.readouterr().err


def test_python_warning_is_one_line_in_console_format(capsys: pytest.CaptureFixture[str]) -> None:
    configure_logging("info", "console")
    with warnings.catch_warnings():
        warnings.simplefilter("always")
        warnings.warn("old API", DeprecationWarning, stacklevel=1)
    lines = capsys.readouterr().err.splitlines()
    assert len(lines) == 1
    assert "old API" in lines[0]


def test_python_warning_keeps_every_line_of_its_message(capsys: pytest.CaptureFixture[str]) -> None:
    configure_logging("info", "json")
    with warnings.catch_warnings():
        warnings.simplefilter("always")
        warnings.warn("first line\nsecond line", UserWarning, stacklevel=1)
    [event] = json_events(capsys.readouterr().err)
    assert event["event"].endswith("first line\nsecond line")
