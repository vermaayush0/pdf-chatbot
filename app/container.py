"""Dependency container: builds services once and wires them together."""
from dataclasses import dataclass

from langchain_core.embeddings import Embeddings
from langchain_core.language_models import BaseChatModel

from app.config import Settings
from app.services.chunking_service import ChunkingService
from app.services.document_service import DocumentService
from app.services.embedding_service import EmbeddingService
from app.services.gemini_embeddings import GeminiEmbeddings
from app.services.llm_service import LLMService
from app.services.memory_service import MemoryService
from app.services.processing_service import ProcessingPipeline
from app.services.rag_service import RAGService
from app.services.workspace_service import WorkspaceManager
from app.utils.exceptions import ConfigurationError


@dataclass
class Container:
    settings: Settings
    embeddings: EmbeddingService
    llm: LLMService
    memory: MemoryService
    workspaces: WorkspaceManager
    documents: DocumentService
    rag: RAGService


def build_container(
    settings: Settings,
    embeddings: Embeddings | None = None,
    llm: BaseChatModel | None = None,
) -> Container:
    settings.upload_dir.mkdir(parents=True, exist_ok=True)
    settings.vectorstore_dir.mkdir(parents=True, exist_ok=True)

    hosted = settings.embedding_provider == "gemini"

    def gemini_embeddings() -> Embeddings:
        key = settings.gemini_api_key.get_secret_value().strip()
        if not key:
            raise ConfigurationError("GEMINI_API_KEY is not set. Add it and restart the server.")
        return GeminiEmbeddings(settings.gemini_embedding_model, key, settings.llm_timeout_seconds)

    embedding_service = EmbeddingService(
        settings.gemini_embedding_model if hosted else settings.embedding_model,
        embeddings,
        settings.embedding_batch_size,
        gemini_embeddings if hosted else None,
    )
    llm_service = LLMService(settings, llm)
    memory = MemoryService(
        settings.memory_max_turns, settings.memory_max_sessions, settings.memory_max_chars
    )
    chunker = ChunkingService(settings.chunk_size, settings.chunk_overlap)
    pipeline = ProcessingPipeline(chunker, embedding_service, settings.max_chunks_per_document)
    workspaces = WorkspaceManager(
        settings.vectorstore_dir, settings.upload_dir, embedding_service, settings.max_cached_workspaces
    )
    documents = DocumentService(
        settings.max_upload_bytes,
        pipeline,
        settings.max_documents_per_session,
        settings.max_storage_mb * 1024 * 1024,
        settings.vectorstore_dir,
    )
    rag = RAGService(llm_service, memory, settings.retrieval_k)
    return Container(
        settings, embedding_service, llm_service, memory, workspaces, documents, rag
    )
