from fastapi import APIRouter, Depends, File, UploadFile, status

from app.container import Container
from app.dependencies import get_container, get_workspace
from app.routes.responses import errors
from app.schemas import DocumentInfo
from app.services.workspace_service import Workspace

router = APIRouter(tags=["documents"])


@router.post(
    "/upload",
    response_model=DocumentInfo,
    status_code=status.HTTP_201_CREATED,
    summary="Upload and process a PDF",
    responses=errors(400, 409, 413, 415, 422, 500, 503),
)
def upload_pdf(
    file: UploadFile = File(..., description="The PDF to upload (multipart form field `file`)."),
    c: Container = Depends(get_container),
    ws: Workspace = Depends(get_workspace),
) -> DocumentInfo:
    """Validate the PDF, extract text from every page, split it into chunks, embed them and index
    them in your private workspace.

    The response reports the filename, page count and extraction status: `text_status` is
    `complete` when every page had text and `partial` otherwise (see `pages_without_text` and
    `warning`). Scanned, blank, corrupted and password-protected PDFs are rejected with a clear error.
    """
    return c.documents.ingest(ws, file.file, file.filename, file.content_type)
