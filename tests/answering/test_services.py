from typing import TYPE_CHECKING, Any

from archon.answering import services as services_module
from archon.answering.chat_model import ANSWER_TEMPERATURE
from archon.answering.services import build_answering_services
from archon.settings import Settings

if TYPE_CHECKING:
    import pytest


class Recorder:
    """Stands in for a constructor: records its arguments and returns itself."""

    dimension = 8

    def __init__(self) -> None:
        self.calls: list[tuple[Any, ...]] = []

    def __call__(self, *arguments: Any) -> Recorder:
        self.calls.append(arguments)
        return self


def test_build_answering_services_passes_settings_to_each_part(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    embedder, store, reranker, chat_model = Recorder(), Recorder(), Recorder(), Recorder()
    monkeypatch.setattr(services_module, "build_text_embedder", embedder)
    monkeypatch.setattr(services_module, "connect_library_store", store)
    monkeypatch.setattr(services_module, "CrossEncoderReranker", reranker)
    monkeypatch.setattr(services_module, "build_chat_model", chat_model)
    settings = Settings(_env_file=None, model_device="cuda")

    services = build_answering_services(settings)

    assert embedder.calls == [(settings,)]
    assert store.calls == [(settings, 8)]
    assert reranker.calls == [("BAAI/bge-reranker-v2-m3", "cuda")]
    assert chat_model.calls == [("qwen3.5:9b", "http://localhost:11434", 16384, ANSWER_TEMPERATURE)]
    assert services.settings is settings
