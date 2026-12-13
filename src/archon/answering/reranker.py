"""What answering needs from a reranking model: the reranker interface. Each model library's
implementation lives in its own module (e.g. `cross_encoder_reranker`)."""

from typing import TYPE_CHECKING, Protocol

if TYPE_CHECKING:
    from collections.abc import Sequence

    from archon.library.store import Candidate


class Reranker(Protocol):
    """Orders search candidates by how well each answers the question."""

    def rerank(self, question: str, candidates: Sequence[Candidate], keep: int) -> list[Candidate]:
        """The `keep` candidates that best answer the question, best first, each carrying the
        reranker's score from 0 to 1. Always the top `keep`, however low they score."""
        ...
