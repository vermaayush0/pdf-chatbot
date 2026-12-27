"""FastAPI dependencies: the service container and the caller's own workspace."""
from typing import Iterator

from fastapi import Depends, Request
from fastapi.security import APIKeyHeader

from app.container import Container
from app.services.workspace_service import Workspace, is_valid_session_id
from app.utils.exceptions import InvalidSessionError

# Declared as an API-key header so Swagger UI shows an "Authorize" button for it.
session_header = APIKeyHeader(
    name="X-Session-ID",
    scheme_name="SessionID",
    auto_error=False,  # we raise our own consistent error below
    description=(
        "Your private workspace key: a random 32-64 character string (letters, digits, `-`, `_`). "
        "Anyone with it can use that workspace, so keep it secret. "
        "Generate one with `crypto.randomUUID()` or `python -c \"import uuid; print(uuid.uuid4())\"`."
    ),
)


def get_container(request: Request) -> Container:
    return request.app.state.container


def get_session_id(x_session_id: str | None = Depends(session_header)) -> str:
    """The caller's session id from the X-Session-ID header."""
    if not is_valid_session_id(x_session_id):
        raise InvalidSessionError("A valid X-Session-ID header is required (32-64 characters: letters, digits, - or _).")
    return x_session_id


def get_workspace(
    session_id: str = Depends(get_session_id), c: Container = Depends(get_container)
) -> Iterator[Workspace]:
    """The caller's workspace: their own index, documents and files, never anyone else's."""
    with c.workspaces.use(session_id) as ws:
        yield ws
