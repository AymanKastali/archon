"""What every library store must do, whatever database keeps the books' chunks."""

from typing import TYPE_CHECKING

import pytest

from archon.library.books.chunks import Chunk
from archon.library.books.locations import Location

if TYPE_CHECKING:
    from archon.library.store import LibraryStore
    from tests.conftest import FakeEmbedder
    from tests.library.conftest import BookIndexer, ChunkMaker

# Every LibraryStore implementation, by the fixture that builds it on an empty library; a new one
# (another database) is added here and must pass.
LIBRARY_STORE_IMPLEMENTATIONS = [
    pytest.param("qdrant_store", id="qdrant", marks=[pytest.mark.integration, pytest.mark.qdrant]),
]


@pytest.fixture(params=LIBRARY_STORE_IMPLEMENTATIONS)
def store(request: pytest.FixtureRequest) -> LibraryStore:
    return request.getfixturevalue(request.param)


def test_empty_library_has_no_books(store: LibraryStore) -> None:
    assert store.indexed_books() == {}
    assert store.stored_titles() == set()


def test_replace_book_then_indexed_books(store: LibraryStore, index_book: BookIndexer) -> None:
    index_book(store, "Book A", ["one", "two"], "fp-a")
    index_book(store, "Book B", ["three"], "fp-b")

    assert store.indexed_books() == {"Book A": "fp-a", "Book B": "fp-b"}
    assert store.stored_titles() == {"Book A", "Book B"}


def test_same_file_under_two_titles_keeps_both(
    store: LibraryStore, index_book: BookIndexer
) -> None:
    index_book(store, "Copy A", ["one", "two"], "same-fp")
    index_book(store, "Copy B", ["one", "two"], "same-fp")

    assert store.indexed_books() == {"Copy A": "same-fp", "Copy B": "same-fp"}


def test_replace_book_drops_old_chunks(
    store: LibraryStore, index_book: BookIndexer, fake_embedder: FakeEmbedder
) -> None:
    index_book(store, "Book A", ["one", "two", "three"], "fp-1")
    [revised] = index_book(store, "Book A", ["one, revised"], "fp-2")

    candidates = store.search("one", fake_embedder.embed_question("one"), 10, "dense")

    assert store.indexed_books() == {"Book A": "fp-2"}
    assert [candidate.chunk for candidate in candidates] == [revised]


def test_replace_book_rejects_mismatched_vectors(
    store: LibraryStore, make_chunks: ChunkMaker
) -> None:
    chunks = make_chunks("Book A", ["one", "two"])

    with pytest.raises(ValueError, match="Book A"):
        store.replace_book("Book A", "fp", chunks, [[0.0] * 8])

    assert store.stored_titles() == set()


def test_replace_book_rejects_chunks_of_another_book(
    store: LibraryStore, make_chunks: ChunkMaker
) -> None:
    chunks = make_chunks("Book B", ["one"])

    with pytest.raises(ValueError, match="Book B"):
        store.replace_book("Book A", "fp", chunks, [[0.0] * 8])

    assert store.stored_titles() == set()


def test_replace_book_rejects_a_book_without_chunks(store: LibraryStore) -> None:
    with pytest.raises(ValueError, match="Book A"):
        store.replace_book("Book A", "fp", [], [])

    assert store.stored_titles() == set()


def test_book_chunks_returns_only_that_book_in_page_order(
    store: LibraryStore, index_book: BookIndexer
) -> None:
    index_book(store, "Book A", ["one", "two", "three"])
    index_book(store, "Book B", ["four"])

    book_a_chunks = store.book_chunks("Book A")

    assert [chunk.text for chunk in book_a_chunks] == ["one", "two", "three"]


def test_book_chunks_of_unknown_title_is_empty(store: LibraryStore) -> None:
    assert store.book_chunks("Not There") == []


def test_remove_book(store: LibraryStore, index_book: BookIndexer) -> None:
    index_book(store, "Book A", ["one"])
    index_book(store, "Book B", ["two"])

    store.remove_book("Book A")
    store.remove_book("Not There")

    assert store.indexed_books() == {"Book B": "fp-Book B"}


@pytest.mark.parametrize(
    ("chapter", "section"), [("Preface", None), (None, None), ("2. Logs", "2.1 Segments")]
)
def test_search_returns_chunk_with_its_location(
    store: LibraryStore, fake_embedder: FakeEmbedder, chapter: str | None, section: str | None
) -> None:
    location = Location(
        book_title="Book A",
        page_start=12,
        page_end=14,
        printed_page_start="xii",
        printed_page_end="xiv",
        chapter=chapter,
        section=section,
    )
    chunk = Chunk(text="Why this book.", heading_path=location.heading_path(), location=location)
    [vector] = fake_embedder.embed_chunks([chunk.contextualized_text])
    store.replace_book("Book A", "fp-a", [chunk], [vector])

    [candidate] = store.search("Why?", vector, 5, "dense")

    assert candidate.chunk == chunk


def test_hybrid_search_finds_exact_keyword(
    store: LibraryStore, index_book: BookIndexer, fake_embedder: FakeEmbedder
) -> None:
    index_book(
        store,
        "Book A",
        [
            "Raft elects a leader per term.",
            "B-trees keep keys sorted.",
            "Caches trade memory for speed.",
        ],
    )
    question = "Raft leader election"

    candidates = store.search(question, fake_embedder.embed_question(question), 3, "hybrid")

    assert candidates[0].chunk.text.startswith("Raft")


def test_book_filter_limits_results(
    store: LibraryStore, index_book: BookIndexer, fake_embedder: FakeEmbedder
) -> None:
    index_book(store, "Book A", ["one", "two"])
    index_book(store, "Book B", ["three", "four"])
    question = "three"

    candidates = store.search(
        question, fake_embedder.embed_question(question), 10, "hybrid", books=["Book B"]
    )

    assert [candidate.chunk.location.book_title for candidate in candidates] == ["Book B", "Book B"]


def test_dense_search_ranks_the_closest_chunk_first(
    store: LibraryStore, index_book: BookIndexer, fake_embedder: FakeEmbedder
) -> None:
    chunks = index_book(store, "Book A", ["one", "two", "three"])
    target = chunks[1].contextualized_text

    candidates = store.search("two", fake_embedder.embed_question(target), 3, "dense")

    assert candidates[0].chunk == chunks[1]
    assert len(candidates) == 3


def test_search_of_empty_library_returns_nothing(
    store: LibraryStore, fake_embedder: FakeEmbedder
) -> None:
    assert store.search("Raft", fake_embedder.embed_question("Raft"), 5, "hybrid") == []
