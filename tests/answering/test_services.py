from typing import TYPE_CHECKING, Any

from archon.answering import services as services_module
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
    monkeypatch.setattr(services_module, "TextEmbedder", embedder)
    monkeypatch.setattr(services_module.LibraryStore, "connect", store)
    monkeypatch.setattr(services_module, "Reranker", reranker)
    monkeypatch.setattr(services_module, "build_chat_model", chat_model)
    settings = Settings(_env_file=None, model_device="cuda")

    services = build_answering_services(settings)

    assert embedder.calls == [("BAAI/bge-m3", "cuda")]
    assert store.calls == [("http://localhost:6333", "library", 8, "BAAI/bge-m3")]
    assert reranker.calls == [("BAAI/bge-reranker-v2-m3", "cuda")]
    assert chat_model.calls == [("qwen3.5:9b", "http://localhost:11434", 16384)]
    assert services.settings is settings
