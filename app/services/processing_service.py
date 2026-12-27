"""Document processing pipeline: page text -> chunks -> embeddings.

Pure orchestration of the chunking and embedding services; no file or index I/O, so it is easy to
test and reuse (for example for re-indexing).
"""
from dataclasses import dataclass

from langchain_core.documents import Document

from app.services.chunking_service import ChunkingService
from app.services.embedding_service import EmbeddingService
from app.utils.exceptions import EmptyPDFError, FileTooLargeError
from app.utils.logger import get_logger

log = get_logger(__name__)


@dataclass
class ProcessedDocument:
    chunks: list[Document]  # metadata: source (filename), page, doc_id, chunk
    vectors: list[list[float]]  # vectors[i] is the embedding of chunks[i]

    @property
    def dimension(self) -> int:
        return len(self.vectors[0])


class ProcessingPipeline:
    def __init__(self, chunker: ChunkingService, embedder: EmbeddingService, max_chunks: int = 0):
        self._max_chunks = max_chunks
        self._chunker = chunker
        self._embedder = embedder

    def process(self, pages: list[Document]) -> ProcessedDocument:
        """Split the pages and embed every chunk.

        Raises EmptyPDFError if there is no usable text to index.
        """
        if not pages:
            raise EmptyPDFError("There is no text to process.")
        chunks = self._chunker.split(pages)
        if not chunks:
            raise EmptyPDFError("No searchable text was found; the PDF only contains symbols or whitespace.")
        if self._max_chunks and len(chunks) > self._max_chunks:
            raise FileTooLargeError(
                f"This PDF has too much text for this server ({len(chunks)} passages; "
                f"the limit is {self._max_chunks}). Upload a shorter PDF."
            )
        vectors = self._embedder.embed_documents([c.page_content for c in chunks])
        log.info("Processed %d pages into %d embedded chunks", len(pages), len(chunks))
        return ProcessedDocument(chunks=chunks, vectors=vectors)
