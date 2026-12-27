from fastapi import APIRouter, Depends, Path

from app.container import Container
from app.dependencies import get_container, get_workspace
from app.routes.responses import errors
from app.schemas import DocumentDeleted, DocumentList
from app.services.workspace_service import Workspace

router = APIRouter(tags=["documents"])


@router.get(
    "/documents",
    response_model=DocumentList,
    summary="List uploaded documents",
    responses=errors(400, 500),
)
def list_documents(
    c: Container = Depends(get_container), ws: Workspace = Depends(get_workspace)
) -> DocumentList:
    """The documents in your workspace, oldest first. Other sessions' documents are never listed."""
    return DocumentList(documents=c.documents.list(ws))


@router.delete(
    "/documents/{document_id}",
    response_model=DocumentDeleted,
    summary="Delete a document and its index data",
    responses=errors(400, 404, 422, 500),
)
def delete_document(
    document_id: str = Path(pattern=r"^[0-9a-f]{16}$", description="The `id` returned by `/upload`."),
    c: Container = Depends(get_container),
    ws: Workspace = Depends(get_workspace),
) -> DocumentDeleted:
    """Remove the document's vectors from your search index and delete the stored file."""
    info = c.documents.delete(ws, document_id)
    return DocumentDeleted(id=info.id, filename=info.filename, chunks_removed=info.chunks)
