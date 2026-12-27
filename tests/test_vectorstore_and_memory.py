from langchain_core.documents import Document

from app.services.embedding_service import EmbeddingService
from app.services.memory_service import MemoryService
from app.services.vectorstore_service import VectorStoreService
from tests.conftest import FakeEmbeddings


def _docs(doc_id, name, texts):
    return [
        Document(page_content=t, metadata={"doc_id": doc_id, "source": name, "page": i + 1})
        for i, t in enumerate(texts)
    ]


def _store(tmp_path):
    return VectorStoreService(tmp_path, EmbeddingService("fake", FakeEmbeddings()))


def test_search_add_persist_delete(tmp_path):
    s = _store(tmp_path)
    s.add_chunks("aaa", _docs("aaa", "manual.pdf", ["warranty lasts 24 months", "cleaning the jug"]))
    s.add_chunks("bbb", _docs("bbb", "recipes.pdf", ["tomato soup with basil"]))

    top, _ = s.search("warranty period", 1)[0]
    assert (top.metadata["source"], top.metadata["page"]) == ("manual.pdf", 1)

    # persisted index reloads in a fresh service
    s2 = _store(tmp_path)
    assert s2.chunk_total() == 3
    assert s2.search("tomato soup", 1)[0][0].metadata["source"] == "recipes.pdf"

    s2.delete_document("aaa", 2)
    assert s2.chunk_total() == 1
    assert all(d.metadata["source"] == "recipes.pdf" for d, _ in s2.search("warranty", 3))

    s2.delete_document("bbb", 1)
    assert s2.search("anything", 3) == []
    assert not list(tmp_path.glob("index.*"))  # files removed when index is empty


def test_memory_bounds_and_lru():
    m = MemoryService(max_turns=2, max_sessions=2)
    for i in range(5):
        m.add_turn("s1", f"q{i}", f"a{i}")
    hist = m.get("s1")
    assert len(hist) == 4 and hist[0].content == "q3"  # only last 2 turns kept
    m.add_turn("s2", "q", "a")
    m.get("s1")  # s1 now most recent
    m.add_turn("s3", "q", "a")  # evicts s2
    assert m.get("s2") == [] and m.get("s1") != []
    m.clear("s1")
    assert m.get("s1") == []
