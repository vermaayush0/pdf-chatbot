"""FastAPI application factory."""
import threading
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from starlette.exceptions import HTTPException as StarletteHTTPException

from app import __version__
from app.config import Settings, get_settings
from app.container import Container, build_container
from app.routes import chat, documents, health, session, upload
from app.security import RateLimiter, add_security_headers, client_ip
from app.utils.exceptions import AppError
from app.utils.logger import get_logger, setup_logging

log = get_logger(__name__)

_MULTIPART_OVERHEAD = 1024 * 1024  # form boundaries/headers on top of the file itself
_MAX_JSON_BYTES = 64 * 1024

_DESCRIPTION = """
Upload PDFs and ask questions about them. Answers come only from your documents and list the
source file and pages.

**Try it here:** click **Authorize**, enter a random 32-64 character string (letters, digits, `-`, `_`)
as your `X-Session-ID`, then use the endpoints. Each session id is a private workspace: your
documents, search index and conversation are never visible to other sessions.

**Errors** always look like `{"error": {"code": "...", "message": "..."}}`; validation errors also
include `details`.
"""

_TAGS = [
    {"name": "documents", "description": "Upload, list and delete your PDFs."},
    {"name": "chat", "description": "Ask questions and manage the conversation."},
    {"name": "session", "description": "Delete everything stored for your session."},
    {"name": "health", "description": "Service status."},
]

_HTTP_CODES = {404: "not_found", 405: "method_not_allowed"}


def _error(
    status: int,
    code: str,
    message: str,
    details: list[dict] | None = None,
    headers: dict[str, str] | None = None,
) -> JSONResponse:
    body: dict = {"code": code, "message": message}
    if details:
        body["details"] = details
    return JSONResponse(status_code=status, content={"error": body}, headers=headers)


def create_app(settings: Settings | None = None, container: Container | None = None) -> FastAPI:
    settings = settings or get_settings()
    setup_logging(settings.log_level)
    container = container or build_container(settings)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        # Load the embedding model in the background so the first upload is fast.
        if not container.embeddings.loaded:
            threading.Thread(target=container.embeddings.warmup, daemon=True).start()
        if not container.llm.configured:
            log.warning("GEMINI_API_KEY is not set; chat will return a configuration error.")
        yield

    app = FastAPI(
        title="PDF Chatbot API",
        version=__version__,
        description=_DESCRIPTION,
        openapi_tags=_TAGS,
        docs_url="/docs" if settings.docs_enabled else None,
        redoc_url="/redoc" if settings.docs_enabled else None,
        openapi_url="/openapi.json" if settings.docs_enabled else None,
        lifespan=lifespan,
    )
    app.state.container = container

    limiter = RateLimiter()

    def reject(request: Request) -> JSONResponse | None:
        """Cheap checks made before the request body is read."""
        if request.method != "POST":
            return None
        length = request.headers.get("content-length", "")
        if not length.isdigit():  # without it, an endless body would be spooled to disk
            return _error(411, "length_required", "The Content-Length header is required.")
        path = request.url.path
        if path == "/upload":
            if int(length) > settings.max_upload_bytes + _MULTIPART_OVERHEAD:
                return _error(413, "file_too_large", f"File exceeds the {settings.max_upload_mb} MB limit.")
            limit = settings.rate_limit_upload_per_minute
        else:
            if int(length) > _MAX_JSON_BYTES:
                return _error(413, "request_too_large", "The request body is too large.")
            limit = settings.rate_limit_chat_per_minute
        if path in ("/upload", "/chat"):
            ip = client_ip(request, settings.trusted_proxy_hops)
            wait = limiter.retry_after(
                [(f"{path}:{ip}", limit), ("all", settings.rate_limit_global_per_minute)]
            )
            if wait:
                return _error(
                    429, "rate_limited", f"Too many requests. Try again in {wait} seconds.",
                    headers={"Retry-After": str(wait)},
                )
        return None

    @app.middleware("http")
    async def guard(request: Request, call_next):
        # Errors are caught here, inside the CORS middleware, so other origins can read them.
        try:
            response = reject(request) or await call_next(request)
        except Exception:
            log.exception("Unhandled error")
            response = _error(500, "internal_error", "Something went wrong on the server.")
        add_security_headers(request, response, settings.is_production)
        return response

    app.add_middleware(  # added after the guard so CORS headers also cover its error response
        CORSMiddleware,
        allow_origins=settings.cors_origin_list,
        allow_credentials=False,  # we use a header key, not cookies
        allow_methods=["GET", "POST", "DELETE", "OPTIONS"],
        allow_headers=["*"],  # includes X-Session-ID
        expose_headers=["Retry-After"],  # lets browser code read the rate-limit hint
        max_age=600,
    )

    # ---- error handling: every failure uses {"error": {"code", "message", ["details"]}} ----
    @app.exception_handler(AppError)
    async def handle_app_error(_: Request, exc: AppError):
        return _error(exc.status_code, exc.code, exc.message, headers=exc.headers)

    @app.exception_handler(RequestValidationError)
    async def handle_validation(_: Request, exc: RequestValidationError):
        details = []
        for err in exc.errors():
            if err.get("type") == "json_invalid":
                details.append({"field": "body", "message": "Request body is not valid JSON."})
            else:
                field = ".".join(str(part) for part in err.get("loc", ()))
                details.append({"field": field or "request", "message": err.get("msg", "Invalid value.")})
        first = details[0] if details else {"field": "request", "message": "Invalid request."}
        return _error(
            422, "validation_error", f"Invalid request: {first['field']}: {first['message']}", details
        )

    @app.exception_handler(StarletteHTTPException)
    async def handle_http_error(_: Request, exc: StarletteHTTPException):
        code = _HTTP_CODES.get(exc.status_code, f"http_{exc.status_code}")
        message = {404: "Resource not found.", 405: "Method not allowed for this endpoint."}.get(
            exc.status_code, str(exc.detail)
        )
        return _error(exc.status_code, code, message, headers=dict(exc.headers or {}))

    @app.exception_handler(Exception)
    async def handle_unexpected(_: Request, exc: Exception):
        log.exception("Unhandled error")
        return _error(500, "internal_error", "Something went wrong on the server.")

    # ---- routes (registered before the static frontend so they take precedence) ----
    for module in (health, upload, documents, chat, session):
        app.include_router(module.router)

    if settings.frontend_dir.exists():
        app.mount("/", StaticFiles(directory=settings.frontend_dir, html=True), name="frontend")
    return app


app = create_app()
