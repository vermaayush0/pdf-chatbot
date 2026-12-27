"""PDF text extraction (one LangChain Document per page) with per-page status."""
import re
from dataclasses import dataclass, field
from pathlib import Path

from langchain_core.documents import Document
from pypdf import PdfReader
from pypdf.errors import DependencyError

from app.utils.exceptions import (
    AppError,
    EmptyPDFError,
    InvalidFileError,
    PasswordProtectedError,
    ScannedPDFError,
)
from app.utils.logger import get_logger

log = get_logger(__name__)


@dataclass
class ExtractedPDF:
    page_count: int
    documents: list[Document]  # one per page that has text; metadata page is 1-based
    empty_pages: list[int] = field(default_factory=list)  # pages with no extractable text

    @property
    def pages_with_text(self) -> int:
        return len(self.documents)

    @property
    def text_characters(self) -> int:
        return sum(len(d.page_content) for d in self.documents)

    @property
    def text_status(self) -> str:
        return "complete" if not self.empty_pages else "partial"

    @property
    def warning(self) -> str | None:
        if not self.empty_pages:
            return None
        shown = ", ".join(str(n) for n in self.empty_pages[:10])
        more = len(self.empty_pages) - 10
        if more > 0:
            shown += f" and {more} more"
        noun = "page" if len(self.empty_pages) == 1 else "pages"
        return (
            f"No text could be extracted from {noun} {shown} (possibly scanned images). "
            "Those pages can't be searched."
        )


def _clean(text: str) -> str:
    text = text.replace("\x00", "")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def _has_image(page) -> bool:
    """Cheap check for embedded images (does not decode them)."""
    try:
        resources = page.get("/Resources")
        xobjects = resources.get_object().get("/XObject") if resources else None
        if not xobjects:
            return False
        return any(o.get_object().get("/Subtype") == "/Image" for o in xobjects.get_object().values())
    except Exception:
        return False


def extract_pages(path: Path, filename: str, doc_id: str) -> ExtractedPDF:
    """Extract text from every page.

    Raises:
        PasswordProtectedError / InvalidFileError: encrypted or unreadable (corrupted) file.
        ScannedPDFError: pages exist but are images only (no text layer).
        EmptyPDFError: no pages, or only blank pages.
    A PDF with text on some pages and none on others succeeds with text_status "partial".
    """
    docs: list[Document] = []
    empty: list[int] = []
    has_images = False
    try:
        reader = PdfReader(str(path))
        if reader.is_encrypted and not reader.decrypt(""):
            raise PasswordProtectedError(
                "This PDF is password-protected. Remove the password and upload it again."
            )
        total = len(reader.pages)
        for number, page in enumerate(reader.pages, start=1):
            try:
                text = _clean(page.extract_text() or "")
            except Exception as exc:  # one bad page should not kill the upload
                log.warning("Could not extract page %d of %s: %s", number, doc_id, type(exc).__name__)
                text = ""
            if text:
                docs.append(
                    Document(
                        page_content=text,
                        metadata={"doc_id": doc_id, "source": filename, "page": number},
                    )
                )
            else:
                empty.append(number)
        if total and not docs:
            has_images = any(_has_image(reader.pages[n - 1]) for n in empty)
    except AppError:
        raise
    except DependencyError as exc:
        log.warning("Unsupported encryption in %s: %s", doc_id, type(exc).__name__)
        raise InvalidFileError("This PDF uses encryption that can't be processed.") from exc
    except Exception as exc:
        log.warning("Could not read %s: %s", doc_id, type(exc).__name__)
        raise InvalidFileError("The PDF could not be read. It may be corrupted.") from exc

    if total == 0:
        raise EmptyPDFError("This PDF has no pages.")
    if not docs:
        if has_images:
            raise ScannedPDFError(
                "This PDF looks scanned: its pages are images with no text layer. "
                "OCR isn't supported, so run it through an OCR tool and upload the result."
            )
        raise EmptyPDFError("This PDF has no readable text; its pages are blank.")
    return ExtractedPDF(page_count=total, documents=docs, empty_pages=empty)
