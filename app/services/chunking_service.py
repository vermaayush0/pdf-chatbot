"""Split page documents into overlapping chunks, preserving metadata."""
import re

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

_HAS_CONTENT = re.compile(r"\w")  # at least one letter or digit


class ChunkingService:
    def __init__(self, chunk_size: int = 1000, chunk_overlap: int = 200):
        if chunk_overlap >= chunk_size:
            raise ValueError("CHUNK_OVERLAP must be smaller than CHUNK_SIZE.")
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self._splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            separators=["\n\n", "\n", ". ", " ", ""],
            keep_separator="end",  # keep the period with its sentence, not the next chunk
        )

    def split(self, pages: list[Document]) -> list[Document]:
        """Split page documents into chunks.

        Each chunk inherits its page's metadata (`source` filename, `page` number, `doc_id`) and gets
        a sequential `chunk` index. Empty input returns []. Chunks with no letters or digits
        (stray punctuation) are dropped because they carry no searchable meaning.
        """
        if not pages:
            return []
        chunks = [
            c for c in self._splitter.split_documents(pages) if _HAS_CONTENT.search(c.page_content)
        ]
        for index, chunk in enumerate(chunks):
            chunk.metadata["chunk"] = index
        return chunks
