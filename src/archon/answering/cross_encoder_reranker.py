"""The reranker on a sentence-transformers cross-encoder, loaded in this process."""

from dataclasses import replace
from typing import TYPE_CHECKING

from sentence_transformers import CrossEncoder

from archon.answering.reranker import Reranker
from archon.logs import Stopwatch, get_logger

if TYPE_CHECKING:
    from collections.abc import Sequence

    from archon.library.store import Candidate

# Keeps CPU memory modest for pairs of a question and a whole chunk, and the cores still busy.
PAIR_BATCH_SIZE = 16

_log = get_logger(__name__)


class CrossEncoderReranker(Reranker):
    """Scores each candidate together with the question, loaded once, here, on the given device."""

    def __init__(self, model_name: str, device: str) -> None:
        stopwatch = Stopwatch()
        # The model's own input limit is kept: the chunker already caps a chunk's length, so a
        # second, smaller cap here could only cut chunks short.
        self._model = CrossEncoder(model_name, device=device)
        _log.debug(
            "reranker_model_loaded",
            model=model_name,
            device=device,
            seconds=stopwatch.elapsed_seconds(),
        )

    def rerank(self, question: str, candidates: Sequence[Candidate], keep: int) -> list[Candidate]:
        """The `keep` candidates that best answer the question, best first, each carrying its
        cross-encoder score from 0 to 1. Always the top `keep`, however low they score."""
        if not candidates:
            return []
        stopwatch = Stopwatch()
        contextualized_texts = [candidate.chunk.contextualized_text for candidate in candidates]
        best_first = self._model.rank(
            question,
            contextualized_texts,
            top_k=keep,
            batch_size=PAIR_BATCH_SIZE,
            show_progress_bar=False,
        )
        reranked = []
        for ranking in best_first:
            candidate_position = int(ranking["corpus_id"])
            cross_encoder_score = float(ranking["score"])
            candidate = candidates[candidate_position]
            reranked_candidate = replace(candidate, score=cross_encoder_score)
            reranked.append(reranked_candidate)
        _log.debug(
            "candidates_reranked",
            candidates=len(candidates),
            kept=len(reranked),
            seconds=stopwatch.elapsed_seconds(),
        )
        return reranked
