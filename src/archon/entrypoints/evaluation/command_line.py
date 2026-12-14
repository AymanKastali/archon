"""What the evaluation commands share on the command line: how they stop when they cannot
finish."""

import sys
from typing import NoReturn

RUN_NOT_FINISHED = 1  # a crash, logged as `crashed`, exits with it too
EMPTY_LIBRARY_MESSAGE = "the library holds no books; ingest the books first: make ingest"


def stop_unfinished(command_name: str, message: str) -> NoReturn:
    """One plain line on standard error, with no traceback: an expected stop is a message for the
    person running the command, and it already says what to do."""
    sys.stderr.write(f"{command_name}: {message}\n")
    sys.exit(RUN_NOT_FINISHED)
