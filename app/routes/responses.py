"""Shared OpenAPI error documentation for routes."""
from app.schemas import ErrorResponse

_DESCRIPTIONS = {
    400: "Bad request: missing/invalid `X-Session-ID`, or an unusable file",
    403: "Forbidden: the path refers to a different session than your header",
    404: "Not found",
    409: "Conflict (duplicate document or embedding-model mismatch)",
    413: "File too large",
    415: "Unsupported file type",
    422: "Validation error: the request is malformed or a value is invalid",
    429: "Rate limited by the language model provider (see `Retry-After`)",
    500: "Unexpected server error",
    502: "The language model provider returned an error",
    503: "Service not configured or search index unavailable",
    504: "The language model provider timed out",
}


def errors(*codes: int) -> dict:
    return {c: {"model": ErrorResponse, "description": _DESCRIPTIONS[c]} for c in codes}
