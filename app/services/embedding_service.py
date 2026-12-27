"""Lazy, thread-safe wrapper around the embedding model (local HuggingFace or Gemini)."""
import threading
from collections.abc import Callable

from langchain_core.embeddings import Embeddings

from app.utils.exceptions import AppError, ConfigurationError, EmbeddingError
from app.utils.logger import get_logger

log = get_logger(__name__)


class EmbeddingService:
    def __init__(
        self,
        model_name: str,
        embeddings: Embeddings | None = None,
        batch_size: int = 64,
        factory: Callable[[], Embeddings] | None = None,
    ):
        self.model_name = model_name
        self._factory = factory  # builds a hosted embedder instead of the local model
        self._batch_size = batch_size
        self._embeddings = embeddings  # injectable for tests
        self._lock = threading.Lock()

    @property
    def loaded(self) -> bool:
        return self._embeddings is not None

    def get(self) -> Embeddings:
        if self._embeddings is None:
            with self._lock:
                if self._embeddings is None:
                    self._embeddings = self._load()
        return self._embeddings

    def _load(self) -> Embeddings:
        if self._factory:
            return self._factory()
        log.info("Loading embedding model %s (first run downloads it)...", self.model_name)
        try:
            from langchain_huggingface import HuggingFaceEmbeddings

            model = HuggingFaceEmbeddings(
                model_name=self.model_name,
                model_kwargs={"device": "cpu"},
                encode_kwargs={"normalize_embeddings": True},
            )
        except Exception as exc:
            log.exception("Embedding model failed to load")
            raise ConfigurationError(
                f"Could not load embedding model '{self.model_name}'. "
                "Check your internet connection and that sentence-transformers is installed."
            ) from exc
        log.info("Embedding model ready.")
        return model

    def embed_documents(self, texts: list[str], batch_size: int | None = None) -> list[list[float]]:
        """Embed every text, in batches to bound memory. Returns one vector per input, in order.

        Raises EmbeddingError if the model fails or returns the wrong number/size of vectors.
        """
        if not texts:
            return []
        model = self.get()
        size = batch_size or self._batch_size
        vectors: list[list[float]] = []
        for start in range(0, len(texts), size):
            batch = texts[start : start + size]
            try:
                out = model.embed_documents(batch)
            except AppError:
                raise
            except Exception as exc:
                log.exception("Embedding batch starting at %d failed", start)
                raise EmbeddingError("Generating embeddings failed. Please try again.") from exc
            if len(out) != len(batch):
                raise EmbeddingError(
                    f"Embedding model returned {len(out)} vectors for {len(batch)} texts."
                )
            vectors.extend(out)
        if len({len(v) for v in vectors}) != 1:
            raise EmbeddingError("Embedding model returned vectors of inconsistent size.")
        log.info("Embedded %d chunks (%d dims)", len(vectors), len(vectors[0]))
        return vectors

    def embed_query(self, text: str) -> list[float]:
        """Embed one search query."""
        model = self.get()
        try:
            vector = model.embed_query(text)
        except AppError:
            raise
        except Exception as exc:
            log.exception("Embedding the query failed")
            raise EmbeddingError("Embedding your question failed. Please try again.") from exc
        if not vector:
            raise EmbeddingError("The embedding model returned an empty vector for the question.")
        return vector

    def warmup(self) -> None:
        try:
            self.get()
        except ConfigurationError:
            pass  # already logged; surfaced again on first real use
