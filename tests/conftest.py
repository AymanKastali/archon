import os
from typing import TYPE_CHECKING

import pytest

from archon.settings import get_settings

if TYPE_CHECKING:
    from collections.abc import Iterator

SETTINGS_ENVIRONMENT_PREFIXES = ("ARCHON_", "LANGFUSE_")


@pytest.fixture(autouse=True)
def isolated_settings_environment(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """Keep the developer's shell variables and cached settings out of every test."""
    for name in list(os.environ):
        if name.startswith(SETTINGS_ENVIRONMENT_PREFIXES):
            monkeypatch.delenv(name)
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()
