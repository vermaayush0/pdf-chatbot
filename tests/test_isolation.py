"""Per-session isolation, FAISS persistence, top-k retrieval, and index/retrieval failures."""
import pytest
from fastapi.testclient import TestClient

from app.config import Settings
from app.container import build_container
from app.main import create_app
from app.services.embedding_service import EmbeddingService
from app.services.workspace_service import WorkspaceManager
from tests.conftest import MANUAL, RECIPES, SESSION_A, SESSION_B, FakeEmbeddings, StubChat
from tests.test_upload import _pdf

WARRANTY_Q = {"question": "How long is the warranty period?"}


def make_client(settings, container, sid):
    return TestClient(create_app(settings, container), raise_server_exceptions=False, headers={"X-Session-ID": sid})


def upload(c, name, data):
    return c.post("/upload", files={"file": (name, data, "application/pdf")})


@pytest.fixture
def alice(client):  # session A (the default test client)
    return client


@pytest.fixture
def bob(settings, container):
    return make_client(settings, container, SESSION_B)


def restart(settings, sid=SESSION_A):
    """Simulate a server restart: new container, cold caches, same disk."""
    llm = StubChat()
    container = build_container(settings, embeddings=FakeEmbeddings(), llm=llm)
    return make_client(settings, container, sid), container, llm


# ---------- requirement 6: no mixing between sessions ----------
def test_sessions_cannot_see_or_delete_each_others_documents(alice, bob):
    a_doc = upload(alice, "alice_manual.pdf", MANUAL).json()
    b_doc = upload(bob, "bob_recipes.pdf", RECIPES).json()
    assert [d["filename"] for d in alice.get("/documents").json()["documents"]] == ["alice_manual.pdf"]
    assert [d["filename"] for d in bob.get("/documents").json()["documents"]] == ["bob_recipes.pdf"]
    assert bob.delete(f"/documents/{a_doc['id']}").status_code == 404  # not Bob's document
    assert alice.delete(f"/documents/{b_doc['id']}").status_code == 404
    assert len(alice.get("/documents").json()["documents"]) == 1


def test_retrieval_and_answers_never_cross_sessions(alice, bob, container):
    upload(alice, "alice_manual.pdf", MANUAL)
    upload(bob, "bob_recipes.pdf", RECIPES)

    a = alice.post("/chat", json=WARRANTY_Q).json()
    assert a["sources"] == [{"filename": "alice_manual.pdf", "pages": [1]}]

    b = bob.post("/chat", json=WARRANTY_Q).json()  # same question, Bob has no warranty doc
    assert b["sources"] == [] and "not found" in b["answer"]

    with container.workspaces.use(SESSION_B) as ws:  # even a raw search can't reach Alice's chunks
        sources = {d.metadata["source"] for d, _ in ws.store.search("warranty period blender", 4)}
    assert sources == {"bob_recipes.pdf"}


def test_same_file_in_two_sessions_is_independent(alice, bob):
    assert upload(alice, "m.pdf", MANUAL).status_code == 201
    assert upload(bob, "m.pdf", MANUAL).status_code == 201  # not a duplicate across sessions
    assert upload(alice, "m.pdf", MANUAL).status_code == 409  # but a duplicate within one
    alice_id = alice.get("/documents").json()["documents"][0]["id"]
    alice.delete(f"/documents/{alice_id}")
    assert len(bob.get("/documents").json()["documents"]) == 1  # Bob's copy unaffected
    assert bob.post("/chat", json=WARRANTY_Q).json()["sources"]


def test_conversation_memory_is_per_session(alice, bob, container):
    llm = container.llm.get()
    upload(alice, "m.pdf", MANUAL)
    upload(bob, "r.pdf", RECIPES)
    alice.post("/chat", json=WARRANTY_Q)
    n = len(llm.calls)
    bob.post("/chat", json={"question": "How do I cook tomato soup?"})
    assert len(llm.calls) - n == 1  # no condense step: Bob has no history
    history_msgs = llm.calls[-1][1:-1]
    assert not any("warranty" in str(m.content).lower() for m in history_msgs)  # Alice's turn not leaked


def test_session_header_is_required_and_validated(settings, container):
    anon = TestClient(create_app(settings, container), raise_server_exceptions=False)
    for path in ("/documents",):
        r = anon.get(path)
        assert r.status_code == 400 and r.json()["error"]["code"] == "invalid_session"
    assert anon.post("/chat", json=WARRANTY_Q).status_code == 400
    before = set(settings.vectorstore_dir.iterdir()) | set(settings.upload_dir.iterdir())
    for bad in ("short", "../" * 12, "a" * 65, "has space " * 4, "semi;colon" + "x" * 30):
        r = anon.get("/documents", headers={"X-Session-ID": bad})
        assert r.status_code == 400, bad
    assert set(settings.vectorstore_dir.iterdir()) | set(settings.upload_dir.iterdir()) == before


def test_each_session_has_its_own_index_and_upload_folder(alice, bob, settings):
    upload(alice, "m.pdf", MANUAL)
    upload(bob, "r.pdf", RECIPES)
    for sid in (SESSION_A, SESSION_B):
        assert (settings.vectorstore_dir / sid / "index.faiss").exists()
        assert (settings.vectorstore_dir / sid / "documents.json").exists()
        assert len(list((settings.upload_dir / sid).glob("*.pdf"))) == 1
    assert not list((settings.vectorstore_dir / SESSION_A).glob(".tmp-*"))  # atomic save cleaned up


def test_delete_session_removes_only_that_sessions_data(alice, bob, settings):
    upload(alice, "m.pdf", MANUAL)
    upload(bob, "r.pdf", RECIPES)
    assert alice.delete("/session").status_code == 200
    assert not (settings.vectorstore_dir / SESSION_A).exists() and not (settings.upload_dir / SESSION_A).exists()
    assert alice.get("/documents").json()["documents"] == []
    assert len(bob.get("/documents").json()["documents"]) == 1


def test_workspace_cache_is_bounded_but_never_evicts_in_use(settings):
    mgr = WorkspaceManager(settings.vectorstore_dir, settings.upload_dir, EmbeddingService("fake", FakeEmbeddings()), max_cached=2)
    ids = [f"{c}" * 40 for c in "abcd"]
    with mgr.use(ids[0]) as first:
        for sid in ids[1:]:
            with mgr.use(sid):
                pass
        assert len(mgr._cache) <= 2 and ids[0] in mgr._cache  # busy workspace survived
        with mgr.use(ids[0]) as again:
            assert again is first  # same object while in use
    with mgr.use(ids[3]):
        pass
    assert len(mgr._cache) <= 2


# ---------- requirement 5: save / load ----------
def test_documents_and_index_survive_a_restart(alice, bob, settings):
    upload(alice, "alice_manual.pdf", MANUAL)
    upload(bob, "bob_recipes.pdf", RECIPES)
    a2, _, _ = restart(settings, SESSION_A)
    assert [d["filename"] for d in a2.get("/documents").json()["documents"]] == ["alice_manual.pdf"]
    ans = a2.post("/chat", json=WARRANTY_Q).json()
    assert "24 months" in ans["answer"] and ans["sources"] == [{"filename": "alice_manual.pdf", "pages": [1]}]
    b2, _, _ = restart(settings, SESSION_B)
    assert [d["filename"] for d in b2.get("/documents").json()["documents"]] == ["bob_recipes.pdf"]


# ---------- requirement 3: top 4 ----------
def test_default_k_is_4_and_exactly_4_passages_reach_the_llm(settings):
    assert Settings(_env_file=None).retrieval_k == 4
    s = settings.model_copy(update={"retrieval_k": 4})
    llm = StubChat()
    c = build_container(s, embeddings=FakeEmbeddings(), llm=llm)
    client = make_client(s, c, SESSION_A)
    pages = [f"text:topic{n} alpha beta gamma delta" for n in range(1, 7)]  # 6 pages -> 6 chunks
    assert upload(client, "six.pdf", _pdf(pages)).json()["chunks"] == 6
    client.post("/chat", json={"question": "tell me about topic3"})
    context = llm.calls[-1][0].content
    assert "[4]" in context and "[5]" not in context
    assert "topic3" in context  # the most relevant chunk made the cut


# ---------- requirement 7: missing indexes and retrieval errors ----------
@pytest.mark.parametrize("damage", ["delete_files", "corrupt_faiss", "delete_one_file"])
def test_missing_or_damaged_index_gives_clear_error_and_recovery(alice, settings, damage):
    upload(alice, "m.pdf", MANUAL)
    folder = settings.vectorstore_dir / SESSION_A
    if damage == "delete_files":
        (folder / "index.faiss").unlink(); (folder / "index.pkl").unlink()
    elif damage == "corrupt_faiss":
        (folder / "index.faiss").write_bytes(b"garbage")
    else:
        (folder / "index.pkl").unlink()
    client, _, _ = restart(settings)  # fresh process reads the damaged files

    r = client.post("/chat", json=WARRANTY_Q)
    assert r.status_code == 503 and r.json()["error"]["code"] == "index_unavailable"
    assert "upload them again" in r.json()["error"]["message"]

    doc_id = client.get("/documents").json()["documents"][0]["id"]  # listing still works
    assert client.delete(f"/documents/{doc_id}").status_code == 200  # cleanup works on a bad index
    assert upload(client, "m.pdf", MANUAL).status_code == 201  # re-upload rebuilds the index
    assert "24 months" in client.post("/chat", json=WARRANTY_Q).json()["answer"]


def test_retrieval_failure_returns_500_with_code(alice, container):
    upload(alice, "m.pdf", MANUAL)
    with container.workspaces.use(SESSION_A) as ws:
        ws.store.has_index()

        def boom(*a, **k):
            raise RuntimeError("faiss exploded")

        ws.store._store.similarity_search_with_score_by_vector = boom
    r = alice.post("/chat", json=WARRANTY_Q)
    assert r.status_code == 500 and r.json()["error"]["code"] == "retrieval_failed"
    assert "exploded" not in r.text  # internals are not leaked


def test_changed_embedding_model_is_reported_not_crashed(alice, container, monkeypatch):
    upload(alice, "m.pdf", MANUAL)

    class SmallDim(FakeEmbeddings):
        dim = 8

    monkeypatch.setattr(container.embeddings, "_embeddings", SmallDim())
    r = alice.post("/chat", json=WARRANTY_Q)
    assert r.status_code == 409 and r.json()["error"]["code"] == "index_mismatch"
    assert "EMBEDDING_MODEL" in r.json()["error"]["message"]


def test_query_embedding_failure_is_a_clean_error(alice, container, monkeypatch):
    upload(alice, "m.pdf", MANUAL)

    class Broken(FakeEmbeddings):
        def embed_query(self, text):
            raise RuntimeError("model crashed")

    monkeypatch.setattr(container.embeddings, "_embeddings", Broken())
    r = alice.post("/chat", json=WARRANTY_Q)
    assert r.status_code == 500 and r.json()["error"]["code"] == "embedding_failed"


def test_search_with_nothing_indexed_returns_empty_not_error(tmp_path):
    from app.services.vectorstore_service import VectorStoreService

    s = VectorStoreService(tmp_path / "none", EmbeddingService("fake", FakeEmbeddings()))
    assert s.search("anything", 4) == [] and s.has_index() is False
