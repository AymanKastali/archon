from archon.library.books.text import collapse_whitespace


def test_collapse_whitespace_joins_runs_and_trims_ends() -> None:
    assert collapse_whitespace("  Designing \t Data\n\nIntensive  ") == "Designing Data Intensive"


def test_collapse_whitespace_of_only_whitespace_is_empty() -> None:
    assert collapse_whitespace(" \t\n ") == ""
