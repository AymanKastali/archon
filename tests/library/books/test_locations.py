from typing import TYPE_CHECKING

import pytest

from archon.library.books.locations import (
    Bookmark,
    BookStructure,
    Location,
    OutlineEntry,
    build_outline,
    locate,
)

if TYPE_CHECKING:
    from collections.abc import Sequence


def structure(*entries: tuple[int, str, int], printed: Sequence[str] = ()) -> BookStructure:
    outline = tuple(OutlineEntry(level, title, page) for level, title, page in entries)
    return BookStructure(outline, tuple(printed))


def test_outline_wins_over_headings() -> None:
    book = structure((1, "5. Replication", 10), (2, "Leaders", 11))
    location = locate("DDIA", [12], ["X", "Y"], book)
    assert (location.chapter, location.section) == ("5. Replication", "Leaders")


def test_deepest_section_is_reported() -> None:
    book = structure((1, "Ch", 10), (2, "Sec", 11), (3, "Sub", 12))
    assert locate("DDIA", [13], [], book).section == "Sub"


def test_section_resets_at_new_chapter() -> None:
    book = structure((1, "Ch1", 1), (2, "Ch1 sec", 2), (1, "Ch2", 5))
    location = locate("DDIA", [6], [], book)
    assert (location.chapter, location.section) == ("Ch2", None)


def test_trailing_bookmark_to_an_earlier_page_is_ignored() -> None:
    book = structure((1, "Ch1", 3), (1, "Ch2", 8), (1, "Cover", 1))
    assert locate("DDIA", [9], [], book).chapter == "Ch2"


def test_chapters_on_the_same_page_pick_the_later_one() -> None:
    book = structure((1, "Ch1", 5), (1, "Ch2", 5))
    assert locate("DDIA", [5], [], book).chapter == "Ch2"


def test_section_entry_before_first_chapter_belongs_to_no_chapter() -> None:
    book = structure((2, "Preface note", 1), (1, "Ch1", 5))
    location = locate("DDIA", [6], [], book)
    assert (location.chapter, location.section) == ("Ch1", None)


def test_chunk_before_first_chapter_uses_headings() -> None:
    location = locate("DDIA", [2], ["Copyright"], structure((1, "Ch1", 5)))
    assert (location.chapter, location.section) == ("Copyright", None)


def test_headings_used_without_outline() -> None:
    location = locate("DDIA", [3], ["Replication", "Leaders"], structure())
    assert (location.chapter, location.section) == ("Replication", "Leaders")


def test_pages_only_when_nothing_known() -> None:
    location = locate("DDIA", [3], [], structure())
    assert (location.chapter, location.section) == (None, None)


def test_page_range_is_min_and_max_position() -> None:
    location = locate("DDIA", [153, 151, 152], [], structure())
    assert (location.page_start, location.page_end) == (151, 153)


def test_printed_page_numbers_are_used() -> None:
    book = structure(printed=("i",) * 159 + ("151", "152", "153"))
    location = locate("DDIA", [160, 162], [], book)
    assert (location.printed_page_start, location.printed_page_end) == ("151", "153")


def test_page_outside_the_label_table_falls_back_to_position() -> None:
    location = locate("DDIA", [7], [], structure(printed=("i", "ii")))
    assert location.printed_page_start == "7"


def test_locate_rejects_empty_pages() -> None:
    with pytest.raises(ValueError, match="page"):
        locate("DDIA", [], [], structure())


@pytest.mark.parametrize(
    ("location", "label"),
    [
        (
            Location("DDIA", 160, 162, "151", "153", "5. Replication", "Leaders and Followers"),
            "DDIA — 5. Replication › Leaders and Followers, pp. 151–153",
        ),
        (Location("DDIA", 14, 14, "xiv", "xiv", "Preface"), "DDIA — Preface, p. xiv"),
        (Location("DDIA", 7, 7, "7", "7"), "DDIA, p. 7"),
        (Location("DDIA", 16, 17, "xvi", "1", "Preface"), "DDIA — Preface, pp. xvi–1"),
    ],
)
def test_label(location: Location, label: str) -> None:
    assert location.label() == label


def test_section_of_a_later_chapter_is_never_reported() -> None:
    book = structure((1, "Ch1", 3), (1, "Ch2", 8), (2, "Ch2 sec", 5))
    location = locate("DDIA", [6], [], book)
    assert (location.chapter, location.section) == ("Ch1", None)


def test_label_shows_one_page_when_printed_numbers_match() -> None:
    location = Location("DDIA", 5, 6, "5", "5", "Preface")
    assert location.label() == "DDIA — Preface, p. 5"


def bookmarks(*items: tuple[int, str, int | None]) -> list[Bookmark]:
    return [Bookmark(depth, title, page) for depth, title, page in items]


def outline_of(*items: tuple[int, str, int | None]) -> list[tuple[int, str, int]]:
    return [(entry.level, entry.title, entry.page) for entry in build_outline(bookmarks(*items))]


def test_build_outline_maps_depth_to_level() -> None:
    assert outline_of((0, "Ch1", 1), (1, "Sec", 2), (0, "Ch2", 5)) == [
        (1, "Ch1", 1),
        (2, "Sec", 2),
        (1, "Ch2", 5),
    ]


def test_build_outline_drops_single_wrapper_root() -> None:
    assert outline_of((0, "DDIA", 1), (1, "Ch1", 2), (2, "Sec", 3)) == [
        (1, "Ch1", 2),
        (2, "Sec", 3),
    ]


def test_build_outline_keeps_a_single_root_without_children() -> None:
    assert outline_of((0, "Only", 1)) == [(1, "Only", 1)]


def test_build_outline_drops_parts() -> None:
    assert outline_of(
        (0, "Preface", 1), (0, "Part II", 4), (1, "5. Replication", 5), (2, "Leaders", 6)
    ) == [(1, "Preface", 1), (1, "5. Replication", 5), (2, "Leaders", 6)]


@pytest.mark.parametrize("title", ["Part I", "PART TWO: Foundations", "part 3"])
def test_build_outline_recognizes_part_titles(title: str) -> None:
    assert outline_of((0, "Ch1", 1), (0, title, 4), (1, "Ch2", 5)) == [
        (1, "Ch1", 1),
        (1, "Ch2", 5),
    ]


def test_build_outline_keeps_childless_part() -> None:
    assert outline_of((0, "Ch1", 1), (0, "Part III", 9)) == [(1, "Ch1", 1), (1, "Part III", 9)]


def test_build_outline_keeps_titles_that_only_start_with_part_letters() -> None:
    assert outline_of((0, "Ch1", 1), (0, "Partitioning", 5), (1, "Sec", 6)) == [
        (1, "Ch1", 1),
        (1, "Partitioning", 5),
        (2, "Sec", 6),
    ]


def test_build_outline_drops_unresolvable_and_blank_bookmarks_but_keeps_children() -> None:
    assert outline_of(
        (0, "Ch1", 1), (0, "Ch2", None), (1, "Sec", 6), (0, "   ", 7), (1, "Sub", 8)
    ) == [(1, "Ch1", 1), (1, "Sec", 6), (1, "Sub", 8)]


def test_build_outline_collapses_whitespace_in_titles() -> None:
    assert outline_of((0, " 5.\nReplication ", 1)) == [(1, "5. Replication", 1)]


def test_build_outline_of_no_bookmarks_is_empty() -> None:
    assert build_outline([]) == ()
