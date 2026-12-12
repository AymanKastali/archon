"""Archon's log events: structlog, set up once per command, writing to standard error."""

import logging
import sys
import time
from typing import TYPE_CHECKING

import structlog
from structlog.dev import ConsoleRenderer, RichTracebackFormatter
from structlog.stdlib import ProcessorFormatter

if TYPE_CHECKING:
    from structlog.typing import EventDict, Processor

    from archon.settings import LogFormat, LogLevel

ARCHON_LOGGER_NAME = "archon"  # the parent of every module's logger
# Outside libraries show this level and up, or Archon's own level when it is stricter:
# Docling and transformers are noisy below it.
OUTSIDE_LIBRARY_LEVEL = logging.WARNING
# These attach their own standard-error handler when imported, and transformers also stops its
# records from propagating; left alone, they would print in their own style, or twice.
OUTSIDE_LOGGERS_WITH_OWN_HANDLERS = ("transformers", "huggingface_hub")
PYTHON_WARNINGS_LOGGER_NAME = "py.warnings"  # where logging.captureWarnings sends warnings
SOURCE_INDENT = "  "  # how warnings.formatwarning sets off the source line under a warning
TERMINAL_COLOR_SYSTEM = "truecolor"  # Rich's colors for a traceback on a terminal
JSON_FORMAT: LogFormat = "json"  # the other format, console, is the default
CONSOLE_TIME_FORMAT = "%H:%M:%S"
SECONDS_DECIMALS = 1  # of a timed event's `seconds` field


def configure_logging(level: LogLevel, log_format: LogFormat) -> None:
    """Send Archon's log events, outside libraries' records and Python warnings to standard error,
    all in one format. Each entry point calls it once; a later call replaces the earlier setup."""
    shared_processors = _shared_processors(log_format)
    structlog.configure(
        processors=[*shared_processors, ProcessorFormatter.wrap_for_formatter],
        logger_factory=structlog.stdlib.LoggerFactory(),
        wrapper_class=structlog.stdlib.BoundLogger,
        # Off, so a logger created at import time, before an entry point configures logging,
        # follows that configuration (and any later one, as in tests).
        cache_logger_on_first_use=False,
    )
    handler = _standard_error_handler(shared_processors, log_format)
    _route_every_record_to(handler)
    _set_archon_and_outside_levels(level)
    logging.captureWarnings(capture=True)


def get_logger(name: str) -> structlog.stdlib.BoundLogger:
    """The logger for the module `name` (pass `__name__`); its events carry it as `logger`."""
    return structlog.stdlib.get_logger(name)


class Stopwatch:
    """Times a step for the `seconds` field of its log event; starts when created."""

    def __init__(self) -> None:
        self._started_at = time.perf_counter()

    def elapsed_seconds(self) -> float:
        """Wall-clock seconds since the stopwatch started, to one decimal."""
        elapsed = time.perf_counter() - self._started_at
        return round(elapsed, SECONDS_DECIMALS)


def _shared_processors(log_format: LogFormat) -> list[Processor]:
    """What every event gets, whether it comes from structlog or from the standard library: its
    level, its logger's name, and the time in the format's style."""
    timestamper = _timestamper(log_format)
    return [structlog.stdlib.add_log_level, structlog.stdlib.add_logger_name, timestamper]


def _timestamper(log_format: LogFormat) -> Processor:
    if log_format == JSON_FORMAT:
        return structlog.processors.TimeStamper(fmt="iso", utc=True)
    return structlog.processors.TimeStamper(fmt=CONSOLE_TIME_FORMAT, utc=False)


def _standard_error_handler(
    shared_processors: list[Processor], log_format: LogFormat
) -> logging.Handler:
    formatter = ProcessorFormatter(
        # Completes records from the standard library, and drops a Python warning's source line
        # (in both formats: it is the code that warned, not the warning).
        foreign_pre_chain=[*shared_processors, _drop_source_line_of_python_warning],
        processors=[ProcessorFormatter.remove_processors_meta, *_renderers(log_format)],
    )
    handler = logging.StreamHandler(sys.stderr)
    handler.setFormatter(formatter)
    return handler


def _drop_source_line_of_python_warning(
    _logger: object, _method_name: str, event_dict: EventDict
) -> EventDict:
    """A captured warning's text is its file, line number, category and message, then the
    indented source line that raised it; the source line goes, so a one-line message stays one
    event line."""
    is_python_warning = event_dict.get("logger") == PYTHON_WARNINGS_LOGGER_NAME
    if not is_python_warning:
        return event_dict
    warning_lines = str(event_dict["event"]).splitlines()
    ends_with_source_line = len(warning_lines) > 1 and warning_lines[-1].startswith(SOURCE_INDENT)
    if ends_with_source_line:
        event_dict["event"] = "\n".join(warning_lines[:-1])
    return event_dict


def _renderers(log_format: LogFormat) -> list[Processor]:
    """JSON: one object per line, an exception as a structured field. Console: aligned lines,
    colored only on a terminal, an exception as a Rich traceback without local variables (they
    run for pages with Docling's objects, and can hold book text)."""
    if log_format == JSON_FORMAT:
        json_renderer = structlog.processors.JSONRenderer(ensure_ascii=False)
        return [structlog.processors.dict_tracebacks, json_renderer]
    is_terminal = sys.stderr.isatty()
    # None turns Rich's colors off; it would otherwise write color codes into a redirected file.
    color_system = TERMINAL_COLOR_SYSTEM if is_terminal else None
    traceback_formatter = RichTracebackFormatter(color_system=color_system, show_locals=False)
    return [ConsoleRenderer(colors=is_terminal, exception_formatter=traceback_formatter)]


def _route_every_record_to(handler: logging.Handler) -> None:
    """Make `handler` the only one: it replaces an earlier call's, and the outside libraries that
    bring their own hand their records to it, at the level the root logger sets."""
    logging.getLogger().handlers = [handler]
    for name in OUTSIDE_LOGGERS_WITH_OWN_HANDLERS:
        outside_logger = logging.getLogger(name)
        outside_logger.handlers.clear()
        outside_logger.setLevel(logging.NOTSET)
        outside_logger.propagate = True


def _set_archon_and_outside_levels(level: LogLevel) -> None:
    """Archon's loggers get `level`; the root logger, which every outside library inherits,
    gets the stricter of `level` and OUTSIDE_LIBRARY_LEVEL."""
    archon_level = logging.getLevelNamesMapping()[level.upper()]
    logging.getLogger(ARCHON_LOGGER_NAME).setLevel(archon_level)
    outside_level = max(OUTSIDE_LIBRARY_LEVEL, archon_level)
    logging.getLogger().setLevel(outside_level)
