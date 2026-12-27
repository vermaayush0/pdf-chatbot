"""Application settings, loaded from environment variables / .env file."""
from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field, SecretStr, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

BASE_DIR = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=BASE_DIR / ".env", env_file_encoding="utf-8", extra="ignore",
        hide_input_in_errors=True,  # a bad setting must not print secrets into the logs
    )

    environment: Literal["development", "production"] = "development"
    enable_docs: bool | None = None  # default: on in development, off in production

    # --- LLM (Google Gemini) ---
    gemini_api_key: SecretStr = SecretStr("")  # never shown in logs or repr
    gemini_model: str = "gemini-3.8-flash"
    llm_temperature: float | None = Field(default=None, ge=0, le=2)  # unset: model default
    llm_timeout_seconds: int = 60

    # --- Embeddings ---
    # "local" runs a HuggingFace model on CPU (needs about 1 GB of RAM).
    # "gemini" calls Google's API, so the app fits on small free servers.
    embedding_provider: Literal["local", "gemini"] = "local"
    gemini_embedding_model: str = "gemini-embedding-001"
    max_chunks_per_document: int = Field(default=0, ge=0)  # 0 = no limit
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    embedding_batch_size: int = Field(default=64, ge=1, le=1024)

    # --- Chunking / retrieval ---
    chunk_size: int = Field(default=1000, gt=100)
    chunk_overlap: int = Field(default=200, ge=0)
    retrieval_k: int = Field(default=4, ge=1, le=20)

    # --- Memory ---
    memory_max_turns: int = Field(default=6, ge=0)  # user+assistant pairs kept
    memory_max_chars: int = Field(default=6000, ge=200)  # history size budget (~4 chars per token)
    memory_max_sessions: int = Field(default=500, ge=1)
    max_cached_workspaces: int = Field(default=64, ge=1)  # idle sessions kept in RAM

    # --- Uploads ---
    max_upload_mb: int = Field(default=20, ge=1)

    # --- Paths ---
    upload_dir: Path = BASE_DIR / "uploads"
    vectorstore_dir: Path = BASE_DIR / "vectorstore"
    frontend_dir: Path = BASE_DIR / "frontend"

    # --- Server ---
    # Comma-separated. Unset: "*" in development, same-origin only in production.
    cors_origins: str | None = None

    # --- Abuse protection (0 = off) ---
    rate_limit_chat_per_minute: int = Field(default=0, ge=0)  # per client IP
    rate_limit_upload_per_minute: int = Field(default=0, ge=0)  # per client IP
    rate_limit_global_per_minute: int = Field(default=0, ge=0)  # chat + uploads, everyone
    trusted_proxy_hops: int = Field(default=0, ge=0, le=5)  # proxies adding X-Forwarded-For
    max_documents_per_session: int = Field(default=0, ge=0)
    max_storage_mb: int = Field(default=0, ge=0)  # all sessions together
    log_level: str = "INFO"

    @property
    def max_upload_bytes(self) -> int:
        return self.max_upload_mb * 1024 * 1024

    @property
    def cors_origin_list(self) -> list[str]:
        if self.cors_origins is None:
            return [] if self.is_production else ["*"]
        return [o.strip().rstrip("/") for o in self.cors_origins.split(",") if o.strip()]

    @property
    def is_production(self) -> bool:
        return self.environment == "production"

    @property
    def docs_enabled(self) -> bool:
        return not self.is_production if self.enable_docs is None else self.enable_docs

    @model_validator(mode="after")
    def _check_production_cors(self):
        if self.is_production and any("*" in o for o in self.cors_origin_list):
            raise ValueError("CORS_ORIGINS can't contain '*' in production; list your frontend's origin.")
        return self


@lru_cache
def get_settings() -> Settings:
    return Settings()
