from typing import TYPE_CHECKING

from archon.answering.services import AnsweringServices
from archon.entrypoints.evaluation.variants import FULL_PIPELINE, VARIANTS
from archon.settings import Settings
from tests.answering.conftest import FakeStore

if TYPE_CHECKING:
    from tests.conftest import FakeEmbedder, FakeReranker


def test_variant_changes_only_settings(
    fake_embedder: FakeEmbedder, fake_reranker: FakeReranker
) -> None:
    services = AnsweringServices(
        store=FakeStore(),  # ty: ignore[invalid-argument-type]
        embedder=fake_embedder,
        reranker=fake_reranker,
        chat_model=None,  # ty: ignore[invalid-argument-type]
        settings=Settings(_env_file=None),
    )
    dense_only = VARIANTS[-1]

    varied = dense_only.apply(services)

    assert varied.store is services.store
    assert varied.embedder is services.embedder
    assert varied.reranker is services.reranker
    assert varied.chat_model is services.chat_model
    assert varied.settings.search_mode == "dense"
    assert varied.settings.rerank_enabled is False
    unchanged = services.settings.model_dump(exclude={"search_mode", "rerank_enabled"})
    assert varied.settings.model_dump(exclude={"search_mode", "rerank_enabled"}) == unchanged


def test_variants_are_named_in_order() -> None:
    assert [(v.name, v.search_mode, v.rerank_enabled) for v in VARIANTS] == [
        ("full pipeline", "hybrid", True),
        ("no rerank", "hybrid", False),
        ("dense + rerank", "dense", True),
        ("dense only", "dense", False),
    ]
    assert FULL_PIPELINE is VARIANTS[0]
