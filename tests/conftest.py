import os
from typing import TYPE_CHECKING

import pytest

from archon.settings import get_settings

if TYPE_CHECKING:
    from collections.abc import Iterator
    from pathlib import Path

SETTINGS_ENVIRONMENT_PREFIXES = ("ARCHON_", "LANGFUSE_")


@pytest.fixture(autouse=True)
def isolated_settings_environment(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> Iterator[None]:
    """Keep the developer's shell variables, `.env` file and cached settings out of every test."""
    monkeypatch.chdir(tmp_path)  # Settings reads .env from the working directory
    for name in list(os.environ):
        if name.startswith(SETTINGS_ENVIRONMENT_PREFIXES):
            monkeypatch.delenv(name)
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()
