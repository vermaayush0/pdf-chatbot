"""Regression tests for bugs found in review."""
import threading
import time

import pytest

from app.services.rag_service import NOT_FOUND, _split_used
from app.utils.file_utils import safe_filename
from tests.conftest import MANUAL, RECIPES, SESSION_A, FakeEmbeddings


def _upload(client, data=MANUAL, name="manual.pdf"):
    return client.post("/upload", files={"file": (name, data, "application/pdf")})


def _index(container):
    with container.workspaces.use(SESSION_A) as ws:
        ws.store.has_index()
        return ws.store._store


def test_same_file_uploaded_twice_at_once(client, container, settings, monkeypatch):
    real = FakeEmbeddings.embed_documents

    def slow(self, texts):
        time.sleep(0.3)
        return real(self, texts)

    monkeypatch.setattr(FakeEmbeddings, "embed_documents", slow)
    codes = []
    threads = [threading.Thread(target=lambda: codes.append(_upload(client).status_code)) for _ in range(2)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert sorted(codes) == [201, 409]
    store = _index(container)
    assert store.index.ntotal == len(store.index_to_docstore_id)
    assert list((settings.upload_dir / SESSION_A).glob("*.pdf"))


def test_mismatched_index_files_are_reported(client, container, settings):
    _upload(client)
    pkl = settings.vectorstore_dir / SESSION_A / "index.pkl"
    old = pkl.read_bytes()
    _upload(client, RECIPES, "recipes.pdf")
    pkl.write_bytes(old)
    container.workspaces._cache.clear()

    response = client.post("/chat", json={"question": "tomato soup"})
    assert response.json()["error"]["code"] == "index_unavailable"


def test_failed_save_leaves_nothing_behind(client, container, monkeypatch):
    _upload(client)

    def disk_full(self):
        raise OSError("disk full")

    monkeypatch.setattr("app.services.vectorstore_service.VectorStoreService._persist", disk_full)
    assert _upload(client, RECIPES, "recipes.pdf").status_code == 500
    monkeypatch.undo()
    assert _index(container).index.ntotal == 3
    assert _upload(client, RECIPES, "recipes.pdf").status_code == 201


def test_delete_session_then_upload_again(client):
    _upload(client)
    assert client.delete("/session").status_code == 200
    assert client.get("/documents").json() == {"documents": []}
    assert _upload(client).status_code == 201


def test_server_errors_keep_cors_headers(client, container, monkeypatch):
    monkeypatch.setattr(container.rag, "ask", lambda *a: 1 / 0)
    response = client.post("/chat", json={"question": "q"}, headers={"Origin": "http://localhost:5500"})
    assert response.status_code == 500
    assert response.headers["access-control-allow-origin"] == "*"


def test_chat_cleared_while_answering_stays_cleared(client, container, stub_llm, monkeypatch):
    _upload(client)
    real = type(stub_llm)._generate

    def clear_first(self, *args, **kwargs):
        container.memory.clear(SESSION_A)
        return real(self, *args, **kwargs)

    monkeypatch.setattr(type(stub_llm), "_generate", clear_first)
    assert client.post("/chat", json={"question": "warranty period?"}).status_code == 200
    assert client.get("/chat/history").json() == {"messages": []}


@pytest.mark.parametrize(
    "reply",
    ["A.\nUSED: 1, 3", "A.\n**USED:** 1, 3", "A.\nUSED: [1], [3]", "A.\nUSED: 1 and 3.",
     "A.\nUsed passages: 1, 3", "A. USED: 1, 3"],
)
def test_citation_line_variants(reply):
    assert _split_used(reply) == ("A.", [1, 3])


def test_ordinary_text_is_not_mistaken_for_citations():
    for text in ["The space used: 4", "Fuel used: 5 litres.", NOT_FOUND]:
        assert _split_used(text) == (text, None)


def test_filenames_keep_unicode_and_extension():
    assert safe_filename("किताब.pdf") == "किताब.pdf"
    assert safe_filename("a" * 200 + ".pdf") == "a" * 146 + ".pdf"
