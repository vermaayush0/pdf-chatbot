from fastapi.testclient import TestClient

from pydantic import SecretStr

from app.container import build_container
from app.main import create_app
from tests.conftest import MANUAL, RECIPES, BLANK, SESSION_A, FakeEmbeddings

SID = "session-12345"


def upload(client, name="manual.pdf", data=MANUAL, ctype="application/pdf"):
    return client.post("/upload", files={"file": (name, data, ctype)})


def test_health(client):
    body = client.get("/health").json()
    assert body["status"] == "ok" and body["llm_configured"] is True


def test_upload_list_duplicate_delete(client):
    r = upload(client)
    assert r.status_code == 201
    info = r.json()
    assert info["filename"] == "manual.pdf" and info["pages"] == 3 and info["chunks"] >= 3

    assert upload(client, "copy.pdf").status_code == 409  # same content
    assert [d["id"] for d in client.get("/documents").json()["documents"]] == [info["id"]]

    assert client.delete(f"/documents/{info['id']}").status_code == 200
    assert client.get("/documents").json()["documents"] == []
    assert client.delete(f"/documents/{info['id']}").status_code == 404


def test_upload_validation(client):
    assert upload(client, "notes.txt", b"hello").status_code == 400
    assert upload(client, "fake.pdf", b"not a pdf at all").status_code == 400
    assert upload(client, "empty.pdf", b"").status_code == 400
    assert upload(client, "blank.pdf", BLANK).status_code == 422
    big = b"%PDF-1.4\n" + b"0" * (2 * 1024 * 1024)
    assert upload(client, "big.pdf", big).status_code == 413
    err = upload(client, "notes.txt", b"x").json()["error"]
    assert err["code"] == "invalid_file"


def test_chat_returns_grounded_answer_with_sources(client):
    upload(client)
    upload(client, "recipes.pdf", RECIPES)
    r = client.post("/chat", json={"question": "How long is the warranty period?", "session_id": SID})
    assert r.status_code == 200
    body = r.json()
    assert "24 months" in body["answer"] and "USED" not in body["answer"]
    # only the passage the model used is cited, not every retrieved chunk
    assert body["sources"] == [{"filename": "manual.pdf", "pages": [1]}]


def test_sources_fall_back_to_retrieved_chunks_when_model_omits_used_line(client, stub_llm):
    stub_llm.omit_used = True
    upload(client)
    body = client.post("/chat", json={"question": "How long is the warranty?", "session_id": SID}).json()
    assert body["sources"] and body["sources"][0]["filename"] == "manual.pdf"
    assert 1 in body["sources"][0]["pages"]


def test_chat_memory_rewrites_follow_up(client, stub_llm):
    upload(client)
    client.post("/chat", json={"question": "What is the warranty period?", "session_id": SID})
    n_before = len(stub_llm.calls)
    r = client.post("/chat", json={"question": "And how long does it last?", "session_id": SID})
    assert r.status_code == 200
    # follow-up triggers a condense call + an answer call, and history reaches the answer prompt
    assert len(stub_llm.calls) - n_before == 2
    answer_msgs = stub_llm.calls[-1]
    assert any("warranty" in str(m.content).lower() for m in answer_msgs[1:-1])

    assert client.delete(f"/chat/{SESSION_A}").status_code == 200
    n = len(stub_llm.calls)
    client.post("/chat", json={"question": "What is the warranty period?", "session_id": SID})
    assert len(stub_llm.calls) - n == 1  # history cleared: no condense call


def test_chat_not_found_has_no_sources(client):
    upload(client, "recipes.pdf", RECIPES)
    r = client.post("/chat", json={"question": "Who won the 1998 World Cup?", "session_id": SID})
    assert r.status_code == 200
    assert r.json()["sources"] == [] and "not found" in r.json()["answer"]


def test_chat_without_documents_and_validation(client, stub_llm):
    r = client.post("/chat", json={"question": "hello", "session_id": SID})
    assert r.status_code == 200 and "Upload a PDF" in r.json()["answer"]
    assert stub_llm.calls == []  # no LLM call needed
    assert client.post("/chat", json={"question": "", "session_id": SID}).status_code == 422
    assert client.post("/chat", json={"question": "hi"}, headers={"X-Session-ID": "bad id!"}).status_code == 400


def test_chat_without_api_key_returns_503(settings):
    settings = settings.model_copy(update={"gemini_api_key": SecretStr("")})
    c = TestClient(
        create_app(settings, build_container(settings, embeddings=FakeEmbeddings())),
        headers={"X-Session-ID": SESSION_A},
    )
    upload(c)
    r = c.post("/chat", json={"question": "warranty?", "session_id": SID})
    assert r.status_code == 503 and "GEMINI_API_KEY" in r.json()["error"]["message"]
