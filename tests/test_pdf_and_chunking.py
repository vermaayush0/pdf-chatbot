import pytest

from app.services.chunking_service import ChunkingService
from app.services.pdf_service import extract_pages
from app.utils.exceptions import EmptyPDFError, InvalidFileError
from tests.conftest import BLANK, MANUAL


def test_extract_pages_keeps_page_numbers(tmp_path):
    f = tmp_path / "m.pdf"
    f.write_bytes(MANUAL)
    result = extract_pages(f, "manual.pdf", "abc")
    assert result.page_count == 3
    assert [d.metadata["page"] for d in result.documents] == [1, 2, 3]
    assert result.documents[0].metadata["source"] == "manual.pdf"
    assert "warranty" in result.documents[0].page_content


def test_blank_pdf_raises_empty(tmp_path):
    f = tmp_path / "b.pdf"
    f.write_bytes(BLANK)
    with pytest.raises(EmptyPDFError):
        extract_pages(f, "b.pdf", "x")


def test_corrupt_pdf_raises_invalid(tmp_path):
    f = tmp_path / "c.pdf"
    f.write_bytes(b"%PDF-1.4 this is not really a pdf")
    with pytest.raises(InvalidFileError):
        extract_pages(f, "c.pdf", "x")


def test_chunking_preserves_metadata_and_overlap_check(tmp_path):
    f = tmp_path / "m.pdf"
    f.write_bytes(MANUAL)
    pages = extract_pages(f, "manual.pdf", "abc").documents
    pages[0].page_content = "Sentence about warranty. " * 60
    chunks = ChunkingService(200, 40).split(pages)
    assert len(chunks) > 3
    assert all(c.metadata["source"] == "manual.pdf" and "page" in c.metadata for c in chunks)
    with pytest.raises(ValueError):
        ChunkingService(100, 100)
