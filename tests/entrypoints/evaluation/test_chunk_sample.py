from archon.entrypoints.evaluation.chunk_sample import (
    MIN_CONTENT_CHARACTERS,
    is_content_chunk,
    sample_chunks,
)
from tests.entrypoints.evaluation.conftest import FakeStore, content_chunks, make_chunk

SEED = 0


def test_sample_chunks_spreads_across_books_and_is_seeded() -> None:
    store = FakeStore({"DDIA": content_chunks("DDIA", 10), "SRE": content_chunks("SRE", 10)})

    sample = sample_chunks(store, store.indexed_books(), per_book=4, seed=SEED)  # ty: ignore[invalid-argument-type]

    titles = [chunk.location.book_title for chunk in sample]
    assert titles.count("DDIA") == 4
    assert titles.count("SRE") == 4
    assert sample == sample_chunks(store, store.indexed_books(), per_book=4, seed=SEED)  # ty: ignore[invalid-argument-type]


def test_sample_takes_all_when_book_has_fewer_content_chunks() -> None:
    short_front_matter = make_chunk("DDIA", 50, chapter="Preface")
    store = FakeStore({"DDIA": [*content_chunks("DDIA", 2), short_front_matter]})

    sample = sample_chunks(store, store.indexed_books(), per_book=4, seed=SEED)  # ty: ignore[invalid-argument-type]

    assert sorted(chunk.location.page_start for chunk in sample) == [1, 2]


def test_short_and_front_matter_chunks_are_not_content() -> None:
    short_text = "x" * (MIN_CONTENT_CHARACTERS - 1)

    assert is_content_chunk(make_chunk())
    assert not is_content_chunk(make_chunk(text=short_text))
    assert not is_content_chunk(make_chunk(chapter="Preface"))
    assert not is_content_chunk(make_chunk(chapter=None))


def test_front_and_back_matter_words_inside_a_chapter_title_stay_content() -> None:
    assert is_content_chunk(make_chunk(chapter="3. Secondary Indexes"))
    assert is_content_chunk(make_chunk(chapter="4. References and Pointers"))
    assert not is_content_chunk(make_chunk(chapter="Index"))
    assert not is_content_chunk(make_chunk(chapter="Contents"))
    assert not is_content_chunk(make_chunk(chapter="  Preface to the Second Edition"))


def test_chapters_that_only_start_like_back_matter_words_stay_content() -> None:
    assert is_content_chunk(make_chunk(chapter="Indexing Strategies"))
    assert is_content_chunk(make_chunk(chapter="Indexes and Query Plans"))
    assert is_content_chunk(make_chunk(chapter="Referenced Data"))
    assert not is_content_chunk(make_chunk(chapter="Acknowledgments"))
    assert not is_content_chunk(make_chunk(chapter="Acknowledgements"))
