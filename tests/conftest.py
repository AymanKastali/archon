import os
from types import MappingProxyType
from typing import TYPE_CHECKING, Protocol

import pytest
from fpdf import FPDF

from archon.settings import get_settings

if TYPE_CHECKING:
    from collections.abc import Iterator, Mapping, Sequence
    from pathlib import Path

SETTINGS_ENVIRONMENT_PREFIXES = ("ARCHON_", "LANGFUSE_")


@pytest.fixture(autouse=True)
def isolated_settings_environment(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> Iterator[None]:
    """Keep the developer's shell variables, `.env` file and cached settings out of every test."""
    monkeypatch.chdir(tmp_path)  # Settings reads .env from the working directory
    for name in list(os.environ):
        if name.startswith(SETTINGS_ENVIRONMENT_PREFIXES):
            monkeypatch.delenv(name)
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()


class PdfMaker(Protocol):
    def __call__(
        self,
        path: Path,
        pages: Sequence[str],
        outline: Sequence[tuple[int, str, int]] = (),
        page_label_styles: Mapping[int, str] = MappingProxyType({}),
    ) -> Path: ...


@pytest.fixture
def make_pdf() -> PdfMaker:
    """Writes a tiny PDF: one text line per page, bookmarks as (level, title, page position) with
    level 1 at the top, and page labels whose style (fpdf2's "r", "D", ...) restarts at 1 on the
    given page positions."""

    def write(
        path: Path,
        pages: Sequence[str],
        outline: Sequence[tuple[int, str, int]] = (),
        page_label_styles: Mapping[int, str] = MappingProxyType({}),
    ) -> Path:
        pdf = FPDF()
        pdf.set_font("helvetica", size=12)
        for position, text in enumerate(pages, start=1):
            if position in page_label_styles:
                pdf.add_page(label_style=page_label_styles[position], label_start=1)
            else:
                pdf.add_page()
            for level, title, page in outline:
                if page == position:
                    pdf.start_section(title, level=level - 1)
            pdf.cell(text=text)
        pdf.output(str(path))
        return path

    return write
