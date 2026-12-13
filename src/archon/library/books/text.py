"""Tidying the plain text of names that come from files: book titles and bookmark titles."""


def collapse_whitespace(text: str) -> str:
    """The text with each run of whitespace turned into one space, and none at either end."""
    words = text.split()
    return " ".join(words)
