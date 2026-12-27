import tempfile
from pathlib import Path

from fastapi import APIRouter, Depends
from fastapi.responses import JSONResponse

from app import __version__
from app.container import Container
from app.dependencies import get_container
from app.schemas import HealthResponse

router = APIRouter(tags=["health"])


def _writable(directory: Path) -> bool:
    try:
        with tempfile.TemporaryFile(dir=directory):
            return True
    except OSError:
        return False


@router.get("/health", response_model=HealthResponse, summary="Health check")
def health(c: Container = Depends(get_container)) -> HealthResponse:
    """Liveness and configuration check. Needs no session header and never touches user data."""
    storage_ok = _writable(c.settings.upload_dir) and _writable(c.settings.vectorstore_dir)
    configured = c.llm.configured
    return HealthResponse(
        status="ok" if configured and storage_ok else "degraded",
        version=__version__,
        storage_writable=storage_ok,
        llm_configured=configured,
        llm_model=c.llm.model_name,
        embedding_model=c.embeddings.model_name,
        embeddings_loaded=c.embeddings.loaded,
    )


@router.get("/health/live", summary="Liveness: the process is running", include_in_schema=False)
def live() -> dict:
    return {"status": "ok"}


@router.get("/health/ready", summary="Readiness: able to serve uploads and questions", include_in_schema=False)
def ready(c: Container = Depends(get_container)) -> JSONResponse:
    """200 when storage is writable, the Gemini key is set and the embedding model has loaded; else 503.

    This doesn't call Gemini, so it can't tell whether the key is accepted.
    """
    checks = {
        "storage": _writable(c.settings.upload_dir) and _writable(c.settings.vectorstore_dir),
        "llm_key": c.llm.configured,
        "embeddings": c.embeddings.loaded,
    }
    ok = all(checks.values())
    return JSONResponse(
        {"status": "ready" if ok else "not_ready", "checks": checks}, status_code=200 if ok else 503
    )
