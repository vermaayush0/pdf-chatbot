"""Document lifecycle within a workspace: save -> extract -> chunk -> embed -> index."""
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import BinaryIO

from app.schemas import DocumentInfo
from app.services.pdf_service import extract_pages
from app.services.processing_service import ProcessingPipeline
from app.services.workspace_service import Workspace
from app.utils.exceptions import (
    DocumentNotFoundError,
    DuplicateDocumentError,
    IndexUnavailableError,
    QuotaError,
    StorageFullError,
)
from app.utils.file_utils import safe_filename, save_upload, validate_content_type
from app.utils.logger import get_logger

log = get_logger(__name__)


def _size_of(root: Path | None) -> int:
    if root is None:
        return 0
    total = 0
    for path in root.rglob("*"):
        try:
            if path.is_file():
                total += path.stat().st_size
        except OSError:  # removed while we were counting
            pass
    return total


class DocumentService:
    """Stateless: every call operates on the caller's own Workspace."""

    def __init__(
        self,
        max_upload_bytes: int,
        pipeline: ProcessingPipeline,
        max_documents: int = 0,
        max_storage_bytes: int = 0,
        index_root: Path | None = None,
    ):
        self._max_bytes = max_upload_bytes
        self._pipeline = pipeline
        self._max_documents = max_documents  # per session, 0 = unlimited
        self._max_storage = max_storage_bytes  # all sessions, 0 = unlimited
        self._index_root = index_root

    def ingest(
        self, ws: Workspace, stream: BinaryIO, filename: str | None, content_type: str | None = None
    ) -> DocumentInfo:
        with ws.lock:  # otherwise two uploads of one file both pass the duplicate check
            return self._ingest(ws, stream, filename, content_type)

    def _ingest(
        self, ws: Workspace, stream: BinaryIO, filename: str | None, content_type: str | None
    ) -> DocumentInfo:
        name = safe_filename(filename)
        validate_content_type(content_type)
        # Don't build a new index beside documents whose old index is gone: they'd look searchable.
        if len(ws.registry) and not ws.store.has_index():
            raise IndexUnavailableError(
                "The search index for your documents is missing. "
                "Remove your documents and upload them again."
            )
        if self._max_documents and len(ws.registry) >= self._max_documents:
            raise QuotaError(
                f"You can keep up to {self._max_documents} documents. Remove one to add another."
            )
        ws.upload_dir.mkdir(parents=True, exist_ok=True)
        tmp = ws.upload_dir / f"{uuid.uuid4().hex}.part"
        digest = save_upload(stream, tmp, self._max_bytes)
        doc_id = digest[:16]

        existing = ws.registry.get(doc_id)
        if existing:
            tmp.unlink(missing_ok=True)
            raise DuplicateDocumentError(f"This file is already uploaded as '{existing.filename}'.")

        if self._max_storage and _size_of(ws.upload_dir.parent) + _size_of(self._index_root) > self._max_storage:
            tmp.unlink(missing_ok=True)
            raise StorageFullError("The server's document storage is full. Please try again later.")

        final = ws.upload_dir / f"{doc_id}.pdf"
        tmp.replace(final)
        try:
            extracted = extract_pages(final, name, doc_id)
            processed = self._pipeline.process(extracted.documents)
            ws.store.add_chunks(doc_id, processed.chunks, processed.vectors)
            info = DocumentInfo(
                id=doc_id,
                filename=name,
                pages=extracted.page_count,
                chunks=len(processed.chunks),
                size_bytes=final.stat().st_size,
                uploaded_at=datetime.now(timezone.utc).isoformat(),
                text_status=extracted.text_status,
                pages_with_text=extracted.pages_with_text,
                pages_without_text=extracted.empty_pages,
                text_characters=extracted.text_characters,
                warning=extracted.warning,
            )
            try:
                ws.registry.add(info)
            except Exception:  # don't leave searchable chunks for a document that isn't listed
                ws.registry.discard(doc_id)
                ws.store.delete_document(doc_id, info.chunks)
                raise
        except Exception:
            final.unlink(missing_ok=True)
            raise

        log.info("Indexed document %s: %d pages, %d chunks", doc_id, info.pages, info.chunks)
        return info

    def list(self, ws: Workspace) -> list[DocumentInfo]:
        return ws.registry.list()

    def delete(self, ws: Workspace, doc_id: str) -> DocumentInfo:
        with ws.lock:
            info = ws.registry.get(doc_id)
            if info is None:
                raise DocumentNotFoundError("Document not found.")
            ws.store.delete_document(doc_id, info.chunks)
            ws.registry.remove(doc_id)
            (ws.upload_dir / f"{doc_id}.pdf").unlink(missing_ok=True)
        log.info("Deleted document %s", doc_id)
        return info
