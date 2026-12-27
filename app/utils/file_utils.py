"""File helpers: safe names, PDF validation, size-limited streaming save."""
import hashlib
import os
import unicodedata
from pathlib import Path
from typing import BinaryIO

from app.utils.exceptions import FileTooLargeError, InvalidFileError, UnsupportedMediaTypeError

_CHUNK = 1024 * 1024
# Clients differ in what they send for PDFs; the %PDF- magic bytes remain the authoritative check.
_PDF_CONTENT_TYPES = {"application/pdf", "application/x-pdf", "application/octet-stream", "binary/octet-stream"}


def validate_content_type(content_type: str | None) -> None:
    """Reject a declared content type that is clearly not a PDF (missing is allowed)."""
    declared = (content_type or "").split(";")[0].strip().lower()
    if declared and declared not in _PDF_CONTENT_TYPES:
        raise UnsupportedMediaTypeError(f"Unsupported file type '{declared}'. Upload a PDF.")


def safe_filename(name: str | None) -> str:
    """Strip any path and unsafe characters; always end in .pdf."""
    base = Path((name or "").replace("\\", "/")).name
    # Keep letters, digits and combining marks (category M), which Hindi and many scripts need.
    base = "".join(
        c if c.isalnum() or c in "_.- ()\u200c\u200d" or unicodedata.category(c)[0] == "M" else "_"
        for c in base
    ).strip(" .")
    if not base.lower().endswith(".pdf"):
        raise InvalidFileError("Only PDF files are supported.")
    return base[:-4][:146] + base[-4:]  # shorten the name, keep the extension


def save_upload(source: BinaryIO, dest: Path, max_bytes: int) -> str:
    """Stream `source` to `dest`, enforce size limit and PDF magic bytes.

    Returns the SHA-256 hex digest of the content. Removes the partial file on failure.
    """
    digest = hashlib.sha256()
    size = 0
    first = True
    try:
        # O_EXCL: never overwrite or follow a pre-existing path; 0600: owner-only permissions.
        flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_BINARY", 0)
        with os.fdopen(os.open(dest, flags, 0o600), "wb") as out:
            while chunk := source.read(_CHUNK):
                if first:
                    if not chunk.lstrip().startswith(b"%PDF-"):
                        raise InvalidFileError("File is not a valid PDF.")
                    first = False
                size += len(chunk)
                if size > max_bytes:
                    raise FileTooLargeError(
                        f"File exceeds the {max_bytes // (1024 * 1024)} MB limit."
                    )
                digest.update(chunk)
                out.write(chunk)
        if size == 0:
            raise InvalidFileError("The uploaded file is empty.")
    except Exception:
        dest.unlink(missing_ok=True)
        raise
    return digest.hexdigest()
