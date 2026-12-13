from typing import TYPE_CHECKING, Any

import pytest
from langfuse.langchain import CallbackHandler
from pydantic import SecretStr

from archon import tracing

if TYPE_CHECKING:
    from collections.abc import Iterator

BASE_URL = "http://localhost:3000"


class RecordingLangfuse:
    """Stands in for the Langfuse client: records how it was built and sends nothing."""

    built_with: list[dict[str, Any]] = []  # noqa: RUF012 - reset by the fixture

    def __init__(self, **options: Any) -> None:
        self.built_with.append(options)


@pytest.fixture(autouse=True)
def recording_langfuse(monkeypatch: pytest.MonkeyPatch) -> Iterator[type[RecordingLangfuse]]:
    RecordingLangfuse.built_with = []
    monkeypatch.setattr(tracing, "Langfuse", RecordingLangfuse)
    tracing._start_langfuse_client_once.cache_clear()  # noqa: SLF001
    yield RecordingLangfuse
    tracing._start_langfuse_client_once.cache_clear()  # noqa: SLF001


@pytest.mark.parametrize(
    ("public_key", "secret_key"),
    [(None, None), ("pk-lf-1", None), (None, SecretStr("sk-lf-1"))],
    ids=["no_keys", "no_secret_key", "no_public_key"],
)
def test_no_keys_means_no_callbacks(
    recording_langfuse: type[RecordingLangfuse],
    public_key: str | None,
    secret_key: SecretStr | None,
) -> None:
    assert tracing.tracing_callbacks(public_key, secret_key, BASE_URL) == []
    assert recording_langfuse.built_with == []


def test_keys_produce_langfuse_handler(recording_langfuse: type[RecordingLangfuse]) -> None:
    callbacks = tracing.tracing_callbacks("pk-lf-1", SecretStr("sk-lf-1"), BASE_URL)

    assert recording_langfuse.built_with == [
        {
            "public_key": "pk-lf-1",
            "secret_key": "sk-lf-1",  # pragma: allowlist secret (a fake key)
            "base_url": BASE_URL,
        }
    ]
    assert len(callbacks) == 1
    assert isinstance(callbacks[0], CallbackHandler)


def test_langfuse_client_built_once(recording_langfuse: type[RecordingLangfuse]) -> None:
    tracing.tracing_callbacks("pk-lf-1", SecretStr("sk-lf-1"), BASE_URL)
    tracing.tracing_callbacks("pk-lf-1", SecretStr("sk-lf-1"), BASE_URL)

    assert len(recording_langfuse.built_with) == 1
