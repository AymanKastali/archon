import math
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import numpy as np
import pytest
from structlog.testing import capture_logs

from archon.library import sentence_transformer_embedder
from archon.library.sentence_transformer_embedder import SentenceTransformerEmbedder

if TYPE_CHECKING:
    from collections.abc import Sequence

    from tests.conftest import FakeEmbedder


@dataclass
class StubModel:
    """Records how the embedder builds and calls sentence-transformers' model."""

    dimension: int | None = 3
    model_name: str | None = None
    init_kwargs: dict[str, object] = field(default_factory=dict)
    document_calls: list[dict[str, object]] = field(default_factory=list)
    query_calls: list[tuple[str, dict[str, object]]] = field(default_factory=list)


@pytest.fixture
def stub_model(monkeypatch: pytest.MonkeyPatch) -> StubModel:
    stub = StubModel()

    class StubSentenceTransformer:
        def __init__(self, model_name_or_path: str, **kwargs: object) -> None:
            stub.model_name = model_name_or_path
            stub.init_kwargs = kwargs

        def get_embedding_dimension(self) -> int | None:
            return stub.dimension

        def encode_document(self, texts: Sequence[str], **kwargs: object) -> np.ndarray:
            stub.document_calls.append(kwargs)
            rows = [[float(i), 0.0, 0.0] for i in range(len(texts))]
            return np.array(rows, dtype=np.float32).reshape(len(texts), 3)

        def encode_query(self, text: str, **kwargs: object) -> np.ndarray:
            stub.query_calls.append((text, kwargs))
            return np.array([1.0, 0.0, 0.0], dtype=np.float32)

    monkeypatch.setattr(
        sentence_transformer_embedder, "SentenceTransformer", StubSentenceTransformer
    )
    return stub


def test_model_is_loaded_with_given_name_and_device(stub_model: StubModel) -> None:
    SentenceTransformerEmbedder("BAAI/bge-m3", "cpu")
    assert stub_model.model_name == "BAAI/bge-m3"
    assert stub_model.init_kwargs == {"device": "cpu"}


def test_dimension_comes_from_model(stub_model: StubModel) -> None:
    stub_model.dimension = 1024
    assert SentenceTransformerEmbedder("BAAI/bge-m3", "cpu").dimension == 1024


def test_model_without_fixed_dimension_is_rejected(stub_model: StubModel) -> None:
    stub_model.dimension = None
    with pytest.raises(ValueError, match="BAAI/bge-m3"):
        SentenceTransformerEmbedder("BAAI/bge-m3", "cpu")


def test_embed_chunks_encodes_documents_normalized_in_batches_of_16(
    stub_model: StubModel,
) -> None:
    SentenceTransformerEmbedder("BAAI/bge-m3", "cpu").embed_chunks(["a", "b"])
    [call] = stub_model.document_calls
    assert call["batch_size"] == 16
    assert call["normalize_embeddings"] is True
    assert call["show_progress_bar"] is False
    assert stub_model.query_calls == []


@pytest.mark.usefixtures("stub_model")
def test_embed_chunks_returns_one_list_per_text_in_order() -> None:
    vectors = SentenceTransformerEmbedder("BAAI/bge-m3", "cpu").embed_chunks(("a", "b", "c"))
    assert vectors == [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.0, 0.0, 0.0]]


@pytest.mark.usefixtures("stub_model")
def test_embed_chunks_of_nothing_returns_empty_list() -> None:
    assert SentenceTransformerEmbedder("BAAI/bge-m3", "cpu").embed_chunks([]) == []


def test_embed_question_encodes_query_normalized(stub_model: StubModel) -> None:
    vector = SentenceTransformerEmbedder("BAAI/bge-m3", "cpu").embed_question("What is Raft?")
    assert vector == [1.0, 0.0, 0.0]
    [(text, kwargs)] = stub_model.query_calls
    assert text == "What is Raft?"
    assert kwargs["normalize_embeddings"] is True
    assert kwargs["show_progress_bar"] is False
    assert stub_model.document_calls == []


@pytest.mark.usefixtures("stub_model")
def test_vectors_are_plain_python_floats() -> None:
    text_embedder = SentenceTransformerEmbedder("BAAI/bge-m3", "cpu")
    [chunk_vector] = text_embedder.embed_chunks(["a"])
    question_vector = text_embedder.embed_question("q")
    assert all(type(number) is float for number in [*chunk_vector, *question_vector])


@pytest.fixture(scope="module")
def bge_m3() -> SentenceTransformerEmbedder:
    return SentenceTransformerEmbedder("BAAI/bge-m3", "cpu")


def _dot(first: Sequence[float], second: Sequence[float]) -> float:
    return sum(a * b for a, b in zip(first, second, strict=True))


@pytest.mark.integration
def test_bge_m3_embeds_into_1024_normalized_dimensions(bge_m3: SentenceTransformerEmbedder) -> None:
    raft, b_tree = bge_m3.embed_chunks(
        [
            "Raft elects one leader per term by majority vote.",
            "A B-tree index keeps keys sorted on disk pages.",
        ]
    )
    question = bge_m3.embed_question("How does a cluster elect a leader?")
    assert bge_m3.dimension == 1024
    for vector in (raft, b_tree, question):
        assert len(vector) == 1024
        assert math.hypot(*vector) == pytest.approx(1.0, abs=1e-5)
    assert _dot(question, raft) > _dot(question, b_tree)


@pytest.mark.integration
def test_batched_vectors_match_one_at_a_time(bge_m3: SentenceTransformerEmbedder) -> None:
    texts = [
        "Quorums.",
        " ".join(["Replication keeps a copy of the same data on several machines."] * 30),
        "Partitioning splits a large dataset across nodes.",
    ]
    batched = bge_m3.embed_chunks(texts)
    for text, vector in zip(texts, batched, strict=True):
        [alone] = bge_m3.embed_chunks([text])
        assert vector == pytest.approx(alone, abs=1e-4)


def test_fake_embedder_is_deterministic(fake_embedder: FakeEmbedder) -> None:
    assert fake_embedder.embed_chunks(["Raft"]) == fake_embedder.embed_chunks(["Raft"])
    assert fake_embedder.embed_chunks(["Raft"]) != fake_embedder.embed_chunks(["Paxos"])


def test_fake_embedder_vectors_are_normalized_to_its_dimension(
    fake_embedder: FakeEmbedder,
) -> None:
    [vector] = fake_embedder.embed_chunks(["Raft"])
    assert len(vector) == fake_embedder.dimension == 8
    assert math.hypot(*vector) == pytest.approx(1.0)


def test_fake_embedder_embeds_chunk_and_question_alike(fake_embedder: FakeEmbedder) -> None:
    assert fake_embedder.embed_question("Raft") == fake_embedder.embed_chunks(["Raft"])[0]


def test_loading_the_model_logs_its_name_device_dimension_and_time(stub_model: StubModel) -> None:
    stub_model.dimension = 1024
    with capture_logs() as events:
        SentenceTransformerEmbedder("BAAI/bge-m3", "cpu")
    [loaded] = events
    assert loaded["event"] == "embedding_model_loaded"
    assert loaded["log_level"] == "debug"
    assert (loaded["model"], loaded["device"], loaded["dimension"]) == ("BAAI/bge-m3", "cpu", 1024)
    assert loaded["seconds"] >= 0.0


@pytest.mark.usefixtures("stub_model")
def test_embed_chunks_logs_the_chunk_count_and_time() -> None:
    text_embedder = SentenceTransformerEmbedder("model", "cpu")
    with capture_logs() as events:
        text_embedder.embed_chunks(["one", "two"])
    [embedded] = events
    assert embedded["event"] == "chunks_embedded"
    assert embedded["log_level"] == "debug"
    assert embedded["chunks"] == 2
    assert embedded["seconds"] >= 0.0
