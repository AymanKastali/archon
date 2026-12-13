"""The parts that answer a question, built in one place from the settings."""

from dataclasses import dataclass
from typing import TYPE_CHECKING

from archon.answering.chat_model import ANSWER_TEMPERATURE, build_chat_model
from archon.answering.cross_encoder_reranker import CrossEncoderReranker
from archon.library.services import build_text_embedder, connect_library_store

if TYPE_CHECKING:
    from langchain_core.language_models import BaseChatModel

    from archon.answering.reranker import Reranker
    from archon.library.embedder import TextEmbedder
    from archon.library.store import LibraryStore
    from archon.settings import Settings


@dataclass(frozen=True)
class AnsweringServices:
    """Everything the answering graph calls, plus the settings that tune it."""

    store: LibraryStore
    embedder: TextEmbedder
    reranker: Reranker
    chat_model: BaseChatModel
    settings: Settings


def build_answering_services(settings: Settings) -> AnsweringServices:
    """Loads the embedder and reranker models (seconds); contacts neither Qdrant nor Ollama."""
    embedder = build_text_embedder(settings)
    store = connect_library_store(settings, embedder.dimension)
    reranker = CrossEncoderReranker(settings.reranker_model, settings.model_device)
    chat_model = build_chat_model(
        settings.chat_model,
        settings.ollama_base_url,
        settings.context_window_tokens,
        ANSWER_TEMPERATURE,
    )
    return AnsweringServices(
        store=store, embedder=embedder, reranker=reranker, chat_model=chat_model, settings=settings
    )
