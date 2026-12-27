from fastapi import APIRouter, Depends

from app.container import Container
from app.dependencies import get_container, get_session_id
from app.routes.responses import errors
from app.schemas import SessionDeleted

router = APIRouter(tags=["session"])


@router.delete(
    "/session",
    response_model=SessionDeleted,
    summary="Delete everything stored for this session",
    responses=errors(400, 500),
)
def delete_session(
    session_id: str = Depends(get_session_id), c: Container = Depends(get_container)
) -> SessionDeleted:
    """Permanently delete your documents, search index, uploaded files and conversation."""
    c.rag.clear_session(session_id)
    c.workspaces.delete(session_id)
    return SessionDeleted(session_id=session_id)
