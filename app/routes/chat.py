from fastapi import APIRouter, Depends, Path

from app.container import Container
from app.dependencies import get_container, get_session_id, get_workspace
from app.routes.responses import errors
from app.schemas import (
    ChatCleared,
    ChatRequest,
    ChatResponse,
    HistoryMessage,
    HistoryResponse,
    Source,
)
from app.services.workspace_service import Workspace
from app.utils.exceptions import SessionMismatchError

router = APIRouter(tags=["chat"])


@router.post(
    "/chat",
    response_model=ChatResponse,
    summary="Ask a question about your PDFs",
    responses=errors(400, 409, 422, 429, 500, 502, 503, 504),
)
def chat(
    body: ChatRequest,
    c: Container = Depends(get_container),
    ws: Workspace = Depends(get_workspace),
) -> ChatResponse:
    """Answer using only your uploaded documents and your conversation so far.

    Each answer lists the source files and pages it used. If the documents don't contain the
    answer, `found` is `false` and `sources` is empty.
    """
    return c.rag.ask(ws, body.question)


@router.get(
    "/chat/history",
    response_model=HistoryResponse,
    summary="Get the remembered conversation",
    responses=errors(400, 500),
)
def chat_history(
    session_id: str = Depends(get_session_id), c: Container = Depends(get_container)
) -> HistoryResponse:
    """The most recent turns the bot remembers for your session, oldest first."""
    messages: list[HistoryMessage] = []
    for turn in c.memory.get_turns(session_id):
        messages.append(HistoryMessage(role="user", content=turn.question))
        messages.append(
            HistoryMessage(
                role="assistant", content=turn.answer, sources=[Source(**s) for s in turn.sources]
            )
        )
    return HistoryResponse(messages=messages)


@router.delete(
    "/chat/{session_id}",
    response_model=ChatCleared,
    summary="Clear chat history",
    responses=errors(400, 403, 500),
)
def clear_chat(
    session_id: str = Path(description="Must equal your `X-Session-ID`; you can only clear your own history."),
    caller: str = Depends(get_session_id),
    c: Container = Depends(get_container),
) -> ChatCleared:
    """Forget the conversation for this session. Your documents are kept."""
    if session_id != caller:
        raise SessionMismatchError("You can only clear your own session's history.")
    return ChatCleared(session_id=caller, turns_removed=c.rag.clear_session(caller))
