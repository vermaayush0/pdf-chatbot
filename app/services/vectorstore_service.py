"""FAISS vector store for ONE workspace: add, similarity search, delete, save and load."""
import os
import shutil
import tempfile
import threading
from pathlib import Path

from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document

from app.services.embedding_service import EmbeddingService
from app.utils.exceptions import AppError, IndexMismatchError, IndexUnavailableError, RetrievalError
from app.utils.logger import get_logger

log = get_logger(__name__)

_INDEX_NAME = "index"
_UNAVAILABLE = (
    "The search index for your documents is missing or unreadable. "
    "Remove your documents and upload them again."
)


def _mismatch(index_dim: int, model_dim: int) -> IndexMismatchError:
    return IndexMismatchError(
        f"The saved index uses {index_dim}-dimensional vectors but the embedding model produced "
        f"{model_dim}. If you changed EMBEDDING_MODEL, delete the vectorstore/ folder and "
        "re-upload your PDFs."
    )


class VectorStoreService:
    """Each workspace (session) owns one instance backed by its own directory."""

    def __init__(self, directory: Path, embeddings: EmbeddingService):
        self._dir = directory
        self._emb = embeddings
        self._lock = threading.RLock()
        self._store: FAISS | None = None
        self._loaded = False

    # -- persistence -----------------------------------------------------
    def _index_files(self) -> list[Path]:
        return [self._dir / f"{_INDEX_NAME}.faiss", self._dir / f"{_INDEX_NAME}.pkl"]

    def _ensure_loaded(self) -> None:
        """Load the index from disk once. Raises IndexUnavailableError if it is damaged."""
        if self._loaded:
            return
        files = self._index_files()
        if all(f.exists() for f in files):
            try:
                # The pickle is our own locally written docstore, so loading it is safe.
                self._store = FAISS.load_local(
                    str(self._dir),
                    self._emb.get(),
                    index_name=_INDEX_NAME,
                    allow_dangerous_deserialization=True,
                )
                # The two files are replaced one after the other, so a crash can leave them out of step.
                if self._store.index.ntotal != len(self._store.index_to_docstore_id):
                    self._store = None
                    raise ValueError("index.faiss and index.pkl do not match")
                log.info("Loaded FAISS index from %s", self._dir)
            except AppError:
                raise
            except Exception as exc:
                log.exception("Failed to load FAISS index from %s", self._dir)
                raise IndexUnavailableError(_UNAVAILABLE) from exc
        elif any(f.exists() for f in files):  # one of the two files is gone
            log.error("Incomplete FAISS index in %s", self._dir)
            raise IndexUnavailableError(_UNAVAILABLE)
        self._loaded = True

    def _persist(self) -> None:
        """Write to a temp folder, then move each file into place so a crash can't leave half a file."""
        assert self._store is not None
        self._dir.mkdir(parents=True, exist_ok=True)
        tmp = Path(tempfile.mkdtemp(dir=self._dir, prefix=".tmp-"))
        try:
            self._store.save_local(str(tmp), index_name=_INDEX_NAME)
            for f in tmp.iterdir():
                os.replace(f, self._dir / f.name)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    def _persist_or_reload(self) -> None:
        """Save; if that fails, discard the in-memory change so memory and disk stay in step."""
        try:
            self._persist()
        except Exception:
            self._store, self._loaded = None, False
            raise

    def reset(self) -> None:
        with self._lock:
            self._store, self._loaded = None, False

    def _drop_files(self) -> None:
        for f in self._index_files():
            f.unlink(missing_ok=True)

    # -- operations ------------------------------------------------------
    def has_index(self) -> bool:
        """True if an index exists. Raises IndexUnavailableError if it exists but is damaged."""
        with self._lock:
            self._ensure_loaded()
            return self._store is not None

    def add_chunks(
        self, doc_id: str, chunks: list[Document], vectors: list[list[float]] | None = None
    ) -> int:
        """Index chunks (metadata included). Uses `vectors` if given, else embeds the chunks.

        Returns the number of chunks added; an empty list is a no-op.
        """
        if not chunks:
            return 0
        if vectors is None:
            vectors = self._emb.embed_documents([c.page_content for c in chunks])
        if len(vectors) != len(chunks):
            raise ValueError("Need exactly one embedding vector per chunk.")
        ids = [f"{doc_id}:{i}" for i in range(len(chunks))]
        pairs = list(zip((c.page_content for c in chunks), vectors))
        metadatas = [c.metadata for c in chunks]
        with self._lock:
            self._ensure_loaded()
            if self._store is None:
                self._store = FAISS.from_embeddings(pairs, self._emb.get(), metadatas=metadatas, ids=ids)
            else:
                if self._store.index.d != len(vectors[0]):
                    raise _mismatch(self._store.index.d, len(vectors[0]))
                # Leftovers from an interrupted upload would otherwise corrupt the index: FAISS
                # adds the vectors before LangChain notices the duplicate ids.
                stale = set(ids) & set(self._store.index_to_docstore_id.values())
                if stale:
                    self._store.delete(list(stale))
                self._store.add_embeddings(pairs, metadatas=metadatas, ids=ids)
            self._persist_or_reload()
        return len(chunks)

    def delete_document(self, doc_id: str, chunk_count: int) -> None:
        ids = [f"{doc_id}:{i}" for i in range(chunk_count)]
        with self._lock:
            try:
                self._ensure_loaded()
            except IndexUnavailableError:
                # Damaged index: discard it so the user can clean up and start over.
                self._drop_files()
                self._store, self._loaded = None, True
                return
            if self._store is None:
                return
            try:
                self._store.delete(ids)
            except ValueError as exc:
                log.warning("Some chunks of %s were already missing: %s", doc_id, exc)
            if not self._store.index_to_docstore_id:
                self._store = None
                self._drop_files()
            else:
                self._persist_or_reload()

    def search(self, query: str, k: int) -> list[tuple[Document, float]]:
        """Semantic search. Returns up to k (chunk, L2 distance) pairs, best first.

        Returns [] if nothing is indexed. Raises IndexUnavailableError, IndexMismatchError,
        EmbeddingError or RetrievalError on failure.
        """
        with self._lock:
            self._ensure_loaded()
            if self._store is None:
                return []
        vector = self._emb.embed_query(query)  # outside the lock: embedding can be slow
        with self._lock:
            if self._store is None:  # deleted while we were embedding
                return []
            if self._store.index.d != len(vector):
                raise _mismatch(self._store.index.d, len(vector))
            try:
                return self._store.similarity_search_with_score_by_vector(vector, k=k)
            except Exception as exc:
                log.exception("FAISS search failed")
                raise RetrievalError("Searching your documents failed. Please try again.") from exc

    def chunk_total(self) -> int:
        with self._lock:
            self._ensure_loaded()
            return len(self._store.index_to_docstore_id) if self._store else 0
