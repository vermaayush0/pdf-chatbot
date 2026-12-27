"""Typed application errors. Each carries the HTTP status it maps to."""


class AppError(Exception):
    status_code = 500
    code = "internal_error"

    headers: dict[str, str] | None = None  # extra HTTP response headers, e.g. Retry-After

    def __init__(self, message: str):
        super().__init__(message)
        self.message = message


class InvalidFileError(AppError):
    status_code = 400
    code = "invalid_file"


class UnsupportedMediaTypeError(AppError):
    status_code = 415
    code = "unsupported_media_type"


class PasswordProtectedError(InvalidFileError):
    code = "password_protected"


class FileTooLargeError(AppError):
    status_code = 413
    code = "file_too_large"


class EmptyPDFError(AppError):
    status_code = 422
    code = "no_extractable_text"


class ScannedPDFError(EmptyPDFError):
    """Pages are images with no text layer (needs OCR)."""

    code = "scanned_pdf"


class DuplicateDocumentError(AppError):
    status_code = 409
    code = "duplicate_document"


class DocumentNotFoundError(AppError):
    status_code = 404
    code = "document_not_found"


class EmbeddingError(AppError):
    status_code = 500
    code = "embedding_failed"


class IndexMismatchError(AppError):
    status_code = 409
    code = "index_mismatch"


class QuotaError(AppError):
    status_code = 403
    code = "quota_exceeded"


class StorageFullError(AppError):
    status_code = 507
    code = "storage_full"


class InvalidSessionError(AppError):
    status_code = 400
    code = "invalid_session"


class IndexUnavailableError(AppError):
    status_code = 503
    code = "index_unavailable"


class RetrievalError(AppError):
    status_code = 500
    code = "retrieval_failed"


class SessionMismatchError(AppError):
    status_code = 403
    code = "session_mismatch"


class ConfigurationError(AppError):
    status_code = 503
    code = "not_configured"


class LLMError(AppError):
    status_code = 502
    code = "llm_error"


class RateLimitedError(AppError):
    status_code = 429
    code = "rate_limited"

    def __init__(self, message: str, retry_after: int | None = None):
        super().__init__(message)
        self.retry_after = retry_after
        if retry_after:
            self.headers = {"Retry-After": str(retry_after)}


class LLMTimeoutError(AppError):
    status_code = 504
    code = "llm_timeout"
