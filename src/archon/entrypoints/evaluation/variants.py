"""The pipeline variants an evaluation compares, ablations expressed as settings changes, and
scoring retrieval through each of them."""

from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

from archon.entrypoints.evaluation.scoring import retrieve_for_question, score_retrieval

if TYPE_CHECKING:
    from collections.abc import Sequence

    from archon.answering.services import AnsweringServices
    from archon.entrypoints.evaluation.golden_set import GoldenQuestion
    from archon.entrypoints.evaluation.scoring import QuestionRetrieval, RetrievalScores
    from archon.settings import SearchMode


@dataclass(frozen=True)
class PipelineVariant:
    name: str
    search_mode: SearchMode
    rerank_enabled: bool

    def apply(self, services: AnsweringServices) -> AnsweringServices:
        """The same services with only the settings this variant changes."""
        variant_settings = services.settings.model_copy(
            update={"search_mode": self.search_mode, "rerank_enabled": self.rerank_enabled}
        )
        return replace(services, settings=variant_settings)


VARIANTS = (
    PipelineVariant("full pipeline", search_mode="hybrid", rerank_enabled=True),
    PipelineVariant("no rerank", search_mode="hybrid", rerank_enabled=False),
    PipelineVariant("dense + rerank", search_mode="dense", rerank_enabled=True),
    PipelineVariant("dense only", search_mode="dense", rerank_enabled=False),
)
FULL_PIPELINE = VARIANTS[0]


@dataclass(frozen=True)
class VariantRetrieval:
    """One variant's retrieval scores, and what it retrieved for each question, in order."""

    scores: RetrievalScores
    retrievals: tuple[QuestionRetrieval, ...]


def score_retrieval_by_variant(
    services: AnsweringServices, questions: Sequence[GoldenQuestion]
) -> dict[str, VariantRetrieval]:
    """Every question through each variant's search and source picking, scored at the
    settings' source count; keyed by variant name, in `VARIANTS` order."""
    source_count = services.settings.source_count
    retrieval_by_variant: dict[str, VariantRetrieval] = {}
    for variant in VARIANTS:
        variant_services = variant.apply(services)
        retrievals = tuple(
            retrieve_for_question(variant_services, question) for question in questions
        )
        scores = score_retrieval(retrievals, k=source_count)
        retrieval_by_variant[variant.name] = VariantRetrieval(scores, retrievals)
    return retrieval_by_variant
