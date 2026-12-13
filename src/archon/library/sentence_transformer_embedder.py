"""The text embedder on sentence-transformers: chunks and questions as normalized vectors in one
space, from a model loaded in this process."""

from typing import TYPE_CHECKING

from sentence_transformers import SentenceTransformer

from archon.library.embedder import TextEmbedder
from archon.logs import Stopwatch, get_logger

if TYPE_CHECKING:
    from collections.abc import Sequence

# Small enough for modest memory use on CPU with 800-token chunks, large enough to keep cores busy.
CHUNK_BATCH_SIZE = 16

_log = get_logger(__name__)


class SentenceTransformerEmbedder(TextEmbedder):
    """Embeds chunks and questions with one model, loaded once, here, on the given device."""

    def __init__(self, model_name: str, device: str) -> None:
        stopwatch = Stopwatch()
        self._model = SentenceTransformer(model_name, device=device)
        dimension = self._model.get_embedding_dimension()
        if dimension is None:
            message = f"Embedding model {model_name!r} reports no fixed vector size"
            raise ValueError(message)
        self._dimension = dimension
        _log.debug(
            "embedding_model_loaded",
            model=model_name,
            device=device,
            dimension=dimension,
            seconds=stopwatch.elapsed_seconds(),
        )

    @property
    def dimension(self) -> int:
        """How many numbers each vector holds; the library store sizes its index with it."""
        return self._dimension

    def embed_chunks(self, contextualized_texts: Sequence[str]) -> list[list[float]]:
        """One vector per chunk's contextualized text, in input order."""
        stopwatch = Stopwatch()
        vectors = self._model.encode_document(
            list(contextualized_texts),
            batch_size=CHUNK_BATCH_SIZE,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        _log.debug(
            "chunks_embedded",
            chunks=len(contextualized_texts),
            seconds=stopwatch.elapsed_seconds(),
        )
        return vectors.tolist()

    def embed_question(self, question: str) -> list[float]:
        """The question's vector, encoded the way the model expects queries."""
        vector = self._model.encode_query(
            question, normalize_embeddings=True, show_progress_bar=False
        )
        return vector.tolist()
