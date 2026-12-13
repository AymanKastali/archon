"""The pipeline variants an evaluation compares: ablations expressed as settings changes."""

from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from archon.answering.services import AnsweringServices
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
