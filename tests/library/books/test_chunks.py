from archon.library.books.chunks import build_chunk
from archon.library.books.locations import BookStructure, OutlineEntry

OUTLINED = BookStructure(
    outline=(OutlineEntry(1, "5. Replication", 1), OutlineEntry(2, "Leaders and Followers", 2)),
    printed_page_numbers=("i", "1", "2"),
)
UNSTRUCTURED = BookStructure(outline=(), printed_page_numbers=())


def test_heading_path_uses_outline_titles() -> None:
    headings = ["Docling Chapter", "Docling Section"]
    chunk = build_chunk("DDIA", "Text", headings, [2], OUTLINED)
    assert chunk.heading_path == "DDIA › 5. Replication › Leaders and Followers"


def test_heading_path_uses_headings_without_outline() -> None:
    chunk = build_chunk("DDIA", "Text", ["Replication", "Leaders"], [2], UNSTRUCTURED)
    assert chunk.heading_path == "DDIA › Replication › Leaders"


def test_heading_path_is_book_only_when_nothing_known() -> None:
    chunk = build_chunk("DDIA", "Text", [], [2], UNSTRUCTURED)
    assert chunk.heading_path == "DDIA"


def test_contextualized_text_prefixes_heading_path() -> None:
    chunk = build_chunk("DDIA", "Text", ["Replication"], [2], UNSTRUCTURED)
    assert chunk.contextualized_text == "DDIA › Replication\n\nText"


def test_chunk_location_comes_from_locate() -> None:
    location = build_chunk("DDIA", "Text", [], [3, 2], OUTLINED).location
    assert (location.page_start, location.page_end) == (2, 3)
    assert (location.printed_page_start, location.printed_page_end) == ("1", "2")
