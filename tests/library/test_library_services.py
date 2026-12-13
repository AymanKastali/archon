from typing import Any

import pytest

from archon.library import services as services_module
from archon.library.services import (
    build_text_embedder,
    connect_library_store,
    connect_library_store_for_ingestion,
)
from archon.library.store import IncompatibleLibraryError
from archon.settings import Settings


class StoreRecorder:
    """Stands in for `QdrantLibraryStore.connect`: records its arguments and the store's setup."""

    def __init__(self, setup_error: Exception | None = None) -> None:
        self.connect_calls: list[tuple[Any, ...]] = []
        self.collection_ensured = False
        self._setup_error = setup_error

    def __call__(self, *arguments: Any) -> StoreRecorder:
        self.connect_calls.append(arguments)
        return self

    def ensure_collection(self) -> None:
        if self._setup_error is not None:
            raise self._setup_error
        self.collection_ensured = True


def patch_store(monkeypatch: pytest.MonkeyPatch, store: StoreRecorder) -> None:
    monkeypatch.setattr(services_module.QdrantLibraryStore, "connect", store)


def test_build_text_embedder_passes_model_and_device(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[tuple[str, str]] = []
    monkeypatch.setattr(
        services_module, "SentenceTransformerEmbedder", lambda *arguments: calls.append(arguments)
    )

    build_text_embedder(Settings(_env_file=None, model_device="cuda"))

    assert calls == [("BAAI/bge-m3", "cuda")]


def test_connect_library_store_contacts_nothing(monkeypatch: pytest.MonkeyPatch) -> None:
    store = StoreRecorder()
    patch_store(monkeypatch, store)

    connect_library_store(Settings(_env_file=None), 8)

    assert store.connect_calls == [("http://localhost:6333", "library", 8, "BAAI/bge-m3")]
    assert store.collection_ensured is False


def test_connect_library_store_for_ingestion_readies_the_store(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store = StoreRecorder()
    patch_store(monkeypatch, store)

    connected = connect_library_store_for_ingestion(Settings(_env_file=None), 8)

    assert connected is store
    assert store.collection_ensured is True


def test_connect_library_store_for_ingestion_raises_when_the_library_is_incompatible(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    patch_store(monkeypatch, StoreRecorder(IncompatibleLibraryError("records no model")))

    with pytest.raises(IncompatibleLibraryError, match="records no model"):
        connect_library_store_for_ingestion(Settings(_env_file=None), 8)
