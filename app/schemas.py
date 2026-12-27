"""Pydantic request/response models."""
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class DocumentInfo(BaseModel):
    id: str
    filename: str
    pages: int
    chunks: int
    size_bytes: int
    uploaded_at: str
    # Extraction status (defaults keep older saved records loadable)
    text_status: Literal["complete", "partial"] = "complete"
    pages_with_text: int | None = None
    pages_without_text: list[int] = Field(default_factory=list)
    text_characters: int | None = None
    warning: str | None = None


class DocumentList(BaseModel):
    documents: list[DocumentInfo]


class ChatRequest(BaseModel):
    model_config = ConfigDict(
        str_strip_whitespace=True,  # "   " is rejected as empty
        json_schema_extra={"examples": [{"question": "What is the warranty period?"}]},
    )

    question: str = Field(min_length=1, max_length=2000, description="Question about the uploaded PDFs.")


class Source(BaseModel):
    filename: str
    pages: list[int]


class ChatResponse(BaseModel):
    model_config = ConfigDict(
        json_schema_extra={
            "examples": [
                {
                    "answer": "The warranty period is 24 months from the date of purchase.",
                    "sources": [{"filename": "manual.pdf", "pages": [1, 4]}],
                    "found": True,
                }
            ]
        }
    )

    answer: str
    sources: list[Source]
    found: bool = True  # False when the answer is not supported by the uploaded documents


class HistoryMessage(BaseModel):
    role: Literal["user", "assistant"]
    content: str
    sources: list[Source] = Field(default_factory=list)


class HistoryResponse(BaseModel):
    messages: list[HistoryMessage]


class DocumentDeleted(BaseModel):
    deleted: bool = True
    id: str
    filename: str
    chunks_removed: int


class ChatCleared(BaseModel):
    cleared: bool = True
    session_id: str
    turns_removed: int


class SessionDeleted(BaseModel):
    deleted: bool = True
    session_id: str


class ErrorDetail(BaseModel):
    field: str
    message: str


class ErrorBody(BaseModel):
    code: str = Field(description="Stable machine-readable error code, e.g. `invalid_file`.")
    message: str = Field(description="Human-readable explanation.")
    details: list[ErrorDetail] | None = Field(default=None, description="Per-field problems (validation errors).")


class ErrorResponse(BaseModel):
    """Every error from this API has this shape."""

    error: ErrorBody


class HealthResponse(BaseModel):
    status: Literal["ok", "degraded"] = Field(description="`degraded` if the Gemini key is missing or storage is not writable.")
    version: str
    storage_writable: bool
    llm_configured: bool
    llm_model: str
    embedding_model: str
    embeddings_loaded: bool
