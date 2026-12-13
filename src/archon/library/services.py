"""The library's parts, built from the settings: the one place that picks which library store and
text embedder implementations Archon runs on."""

from typing import TYPE_CHECKING

from archon.library.qdrant_store import QdrantLibraryStore
from archon.library.sentence_transformer_embedder import SentenceTransformerEmbedder

if TYPE_CHECKING:
    from archon.library.embedder import TextEmbedder
    from archon.library.store import LibraryStore
    from archon.settings import Settings


def build_text_embedder(settings: Settings) -> TextEmbedder:
    """Loads the embedding model (seconds)."""
    return SentenceTransformerEmbedder(settings.embedding_model, settings.model_device)


def connect_library_store(settings: Settings, embedding_dimension: int) -> LibraryStore:
    """A store for searching the library; contacts the database only on its first call."""
    return _connect_qdrant_store(settings, embedding_dimension)


def connect_library_store_for_ingestion(
    settings: Settings, embedding_dimension: int
) -> LibraryStore:
    """A store ready to be written: its index is created, or checked against the embedding model.
    Raises LibraryUnreachableError or IncompatibleLibraryError."""
    store = _connect_qdrant_store(settings, embedding_dimension)
    store.ensure_collection()
    return store


def _connect_qdrant_store(settings: Settings, embedding_dimension: int) -> QdrantLibraryStore:
    return QdrantLibraryStore.connect(
        settings.qdrant_url, settings.collection_name, embedding_dimension, settings.embedding_model
    )
