import hashlib
import logging
import math
import os
from dataclasses import replace
from types import MappingProxyType
from typing import TYPE_CHECKING, Protocol

import pytest
import structlog
from fpdf import FPDF

from archon.logs import OUTSIDE_LOGGERS_WITH_OWN_HANDLERS
from archon.settings import get_settings

if TYPE_CHECKING:
    from collections.abc import Iterator, Mapping, Sequence
    from pathlib import Path

    from archon.library.store import Candidate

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


@pytest.fixture(autouse=True)
def default_logging() -> Iterator[None]:
    """Undo what `configure_logging` (or a test) did to structlog and the standard library's
    loggers, so every test starts from the defaults. `configure_logging` replaces the root
    handlers, pytest's own included, so a test that calls it reads output with `capsys`, not
    `caplog`."""
    yield
    structlog.reset_defaults()
    root_logger = logging.getLogger()
    root_logger.handlers.clear()
    root_logger.setLevel(logging.WARNING)
    logging.getLogger("archon").setLevel(logging.NOTSET)
    for name in OUTSIDE_LOGGERS_WITH_OWN_HANDLERS:
        outside_logger = logging.getLogger(name)
        outside_logger.handlers.clear()
        outside_logger.propagate = True
    logging.captureWarnings(capture=False)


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


class FakeEmbedder:
    """Stands in for `TextEmbedder` so tests never load bge-m3: each text gets a fixed, normalized
    vector derived from its SHA-256 (never `hash()`, which changes between processes), and a
    question gets the same vector as a chunk with the same text."""

    dimension = 8

    def embed_chunks(self, contextualized_texts: Sequence[str]) -> list[list[float]]:
        return [self._vector_for(text) for text in contextualized_texts]

    def embed_question(self, question: str) -> list[float]:
        return self._vector_for(question)

    def _vector_for(self, text: str) -> list[float]:
        digest = hashlib.sha256(text.encode()).digest()
        centered = [byte - 127.5 for byte in digest[: self.dimension]]
        length = math.hypot(*centered)
        return [component / length for component in centered]


@pytest.fixture
def fake_embedder() -> FakeEmbedder:
    return FakeEmbedder()


class FakeReranker:
    """Stands in for `Reranker` so tests never load the cross-encoder: it reverses the candidates,
    keeps `keep` of them and scores them best first, so its order differs from search's."""

    def rerank(self, question: str, candidates: Sequence[Candidate], keep: int) -> list[Candidate]:
        del question  # the fake's order does not depend on it
        kept = list(reversed(candidates))[:keep]
        return [
            replace(candidate, score=1.0 - position / len(kept))
            for position, candidate in enumerate(kept)
        ]


@pytest.fixture
def fake_reranker() -> FakeReranker:
    return FakeReranker()
