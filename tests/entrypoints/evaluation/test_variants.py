from typing import TYPE_CHECKING

from archon.answering.services import AnsweringServices
from archon.entrypoints.evaluation.golden_set import ExpectedPassage, GoldenQuestion
from archon.entrypoints.evaluation.variants import (
    FULL_PIPELINE,
    VARIANTS,
    score_retrieval_by_variant,
)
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


def test_score_retrieval_by_variant_scores_every_variant(
    fake_embedder: FakeEmbedder, fake_reranker: FakeReranker
) -> None:
    store = FakeStore()
    services = AnsweringServices(
        store=store,  # ty: ignore[invalid-argument-type]
        embedder=fake_embedder,
        reranker=fake_reranker,
        chat_model=None,  # ty: ignore[invalid-argument-type]
        settings=Settings(_env_file=None, source_count=1),
    )
    # The fake store returns pages 1 to 4 in order; the fake reranker reverses them.
    passage = ExpectedPassage(book_title="DDIA", page_start=1, page_end=1)
    question = GoldenQuestion(
        question="q", expected_answer="a", expected_passages=(passage,), covered=True
    )

    retrieval_by_variant = score_retrieval_by_variant(services, [question])

    assert list(retrieval_by_variant) == [variant.name for variant in VARIANTS]
    hit_rates = {
        name: variant_retrieval.scores.hit_rate.mean
        for name, variant_retrieval in retrieval_by_variant.items()
    }
    assert hit_rates == {
        "full pipeline": 0.0,
        "no rerank": 1.0,
        "dense + rerank": 0.0,
        "dense only": 1.0,
    }
    assert [search["mode"] for search in store.searches] == ["hybrid", "hybrid", "dense", "dense"]
    assert retrieval_by_variant["full pipeline"].retrievals[0].question == question
