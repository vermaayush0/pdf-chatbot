"""Document processing pipeline: chunking (1000/200), embeddings, metadata and empty inputs."""
import pytest
from langchain_core.documents import Document

from app.config import Settings
from app.services.chunking_service import ChunkingService
from app.services.embedding_service import EmbeddingService
from app.services.processing_service import ProcessingPipeline
from app.services.vectorstore_service import VectorStoreService
from app.utils.exceptions import EmbeddingError, EmptyPDFError, IndexMismatchError
from tests.conftest import MANUAL, SESSION_A, FakeEmbeddings


def _page(n, text, name="report.pdf"):
    return Document(page_content=text, metadata={"doc_id": "d1", "source": name, "page": n})


def _long_text(prefix, sentences=60):
    return " ".join(f"{prefix} sentence {i:03d} covers the warranty terms of product {i}." for i in range(sentences))


class CountingEmbeddings(FakeEmbeddings):
    def __init__(self):
        self.batches = []

    def embed_documents(self, texts):
        self.batches.append(len(texts))
        return super().embed_documents(texts)


def test_defaults_are_1000_and_200_with_minilm():
    s = Settings(_env_file=None)
    assert (s.chunk_size, s.chunk_overlap) == (1000, 200)
    assert s.embedding_model == "sentence-transformers/all-MiniLM-L6-v2"


def test_chunk_size_overlap_and_clean_boundaries():
    chunks = ChunkingService(1000, 200).split([_page(1, _long_text("alpha"))])
    assert len(chunks) > 3
    assert all(len(c.page_content) <= 1000 for c in chunks)
    assert not any(c.page_content.startswith((". ", ", ")) for c in chunks)  # no stray separators
    for prev, nxt in zip(chunks, chunks[1:]):
        last_sentence_tail = prev.page_content.rsplit(" sentence ", 1)[-1][:3]  # e.g. "014"
        assert last_sentence_tail in nxt.page_content[:400]  # consecutive chunks overlap
        assert len(prev.page_content) - len(nxt.page_content) < 1000  # sanity
    assert [c.metadata["chunk"] for c in chunks] == list(range(len(chunks)))


def test_metadata_filename_and_page_are_accurate():
    pages = [_page(n, _long_text(f"page{n}", 25), "a.pdf") for n in (1, 2, 5)]
    chunks = ChunkingService(500, 100).split(pages)
    by_page = {p.metadata["page"]: p.page_content for p in pages}
    for c in chunks:
        assert c.metadata["source"] == "a.pdf" and c.metadata["doc_id"] == "d1"
        assert c.page_content in by_page[c.metadata["page"]]  # chunk text really comes from that page
    assert {c.metadata["page"] for c in chunks} == {1, 2, 5}


def test_pipeline_embeds_every_chunk_in_batches():
    emb = CountingEmbeddings()
    pipe = ProcessingPipeline(ChunkingService(300, 60), EmbeddingService("fake", emb, batch_size=4))
    result = pipe.process([_page(1, _long_text("x", 20)), _page(2, _long_text("y", 20))])
    assert len(result.vectors) == len(result.chunks) > 8
    assert sum(emb.batches) == len(result.chunks) and max(emb.batches) <= 4 and len(emb.batches) > 2
    assert result.dimension == FakeEmbeddings.dim


@pytest.mark.parametrize("pages", [[], [_page(1, "")], [_page(1, "   \n  ")], [_page(1, ". . . - - - ...")]])
def test_pipeline_rejects_empty_or_symbol_only_documents(pages):
    pipe = ProcessingPipeline(ChunkingService(1000, 200), EmbeddingService("fake", FakeEmbeddings()))
    with pytest.raises(EmptyPDFError):
        pipe.process(pages)


def test_chunker_handles_empty_input():
    assert ChunkingService(1000, 200).split([]) == []


def test_embedding_failures_become_embedding_error():
    class Broken(FakeEmbeddings):
        def embed_documents(self, texts):
            raise RuntimeError("out of memory")

    class WrongCount(FakeEmbeddings):
        def embed_documents(self, texts):
            return super().embed_documents(texts)[:-1]

    for model in (Broken(), WrongCount()):
        with pytest.raises(EmbeddingError):
            EmbeddingService("fake", model).embed_documents(["one", "two", "three"])
    assert EmbeddingService("fake", FakeEmbeddings()).embed_documents([]) == []


def test_store_keeps_metadata_with_precomputed_vectors_and_survives_reload(tmp_path):
    emb = EmbeddingService("fake", FakeEmbeddings())
    pipe = ProcessingPipeline(ChunkingService(300, 60), emb)
    pages = [_page(1, _long_text("apples", 15), "fruit.pdf"), _page(2, _long_text("granite", 15), "fruit.pdf")]
    result = pipe.process(pages)
    VectorStoreService(tmp_path, emb).add_chunks("d1", result.chunks, result.vectors)

    reloaded = VectorStoreService(tmp_path, emb)  # fresh instance reads index from disk
    doc, _ = reloaded.search("granite sentence", 1)[0]
    assert (doc.metadata["source"], doc.metadata["page"]) == ("fruit.pdf", 2)
    assert reloaded.chunk_total() == len(result.chunks)


def test_store_empty_input_and_model_dimension_mismatch(tmp_path):
    emb = EmbeddingService("fake", FakeEmbeddings())
    store = VectorStoreService(tmp_path, emb)
    assert store.add_chunks("d1", []) == 0 and not list(tmp_path.iterdir())  # no-op, no crash

    store.add_chunks("d1", [_page(1, "hello world")])
    with pytest.raises(IndexMismatchError, match="EMBEDDING_MODEL"):
        store.add_chunks("d2", [_page(1, "other text")], [[0.1] * 8])
    with pytest.raises(ValueError):
        store.add_chunks("d3", [_page(1, "x y"), _page(2, "z w")], [[0.1] * 256])


def test_huggingface_embeddings_are_configured_with_minilm(monkeypatch):
    import langchain_huggingface

    seen = {}

    class Recorder:
        def __init__(self, **kwargs):
            seen.update(kwargs)

    monkeypatch.setattr(langchain_huggingface, "HuggingFaceEmbeddings", Recorder)
    EmbeddingService(Settings(_env_file=None).embedding_model).get()
    assert seen["model_name"] == "sentence-transformers/all-MiniLM-L6-v2"
    assert seen["encode_kwargs"] == {"normalize_embeddings": True}
    assert seen["model_kwargs"] == {"device": "cpu"}


def test_end_to_end_upload_indexes_chunks_with_pages(client, container):
    from tests.test_upload import _pdf

    long = lambda w: "text:" + (w + " ") * 3  # noqa: E731
    r = client.post("/upload", files={"file": ("big.pdf", _pdf([long("alpha"), long("granite"), long("zebra")]), "application/pdf")})
    assert r.status_code == 201 and r.json()["chunks"] == 3
    with container.workspaces.use(SESSION_A) as ws:
        doc, _ = ws.store.search("granite", 1)[0]
    assert (doc.metadata["source"], doc.metadata["page"]) == ("big.pdf", 2)


def test_symbol_only_pdf_returns_clean_422(client):
    from tests.test_upload import _pdf

    r = client.post("/upload", files={"file": ("sym.pdf", _pdf(["text:. . . - - -"]), "application/pdf")})
    assert r.status_code == 422 and r.json()["error"]["code"] == "no_extractable_text"
    assert client.get("/documents").json()["documents"] == []
