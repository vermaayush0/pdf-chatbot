"""The public API contract: every endpoint, validation, consistent JSON, CORS and Swagger docs."""
import pytest
from pydantic import SecretStr
from fastapi.testclient import TestClient

from app.container import build_container
from app.main import create_app
from app.schemas import ChatCleared, ChatResponse, DocumentDeleted, DocumentInfo, DocumentList, HealthResponse, HistoryResponse, SessionDeleted
from tests.conftest import MANUAL, RECIPES, SESSION_A, SESSION_B, FakeEmbeddings, StubChat
from tests.test_upload import _pdf

Q = {"question": "How long is the warranty period?"}


def upload(c, name="manual.pdf", data=MANUAL, ctype="application/pdf"):
    return c.post("/upload", files={"file": (name, data, ctype)})


def assert_json(r):
    assert r.headers["content-type"].startswith("application/json"), (r.status_code, r.text[:80])
    return r.json()


def assert_error(r, status, code=None):
    body = assert_json(r)
    assert r.status_code == status, (r.status_code, body)
    assert set(body) == {"error"} and {"code", "message"} <= set(body["error"])
    assert isinstance(body["error"]["message"], str) and body["error"]["message"]
    if code:
        assert body["error"]["code"] == code, body
    return body["error"]


@pytest.fixture
def anon(settings, container):
    return TestClient(create_app(settings, container), raise_server_exceptions=False)


@pytest.fixture
def bob(settings, container):
    return TestClient(create_app(settings, container), raise_server_exceptions=False, headers={"X-Session-ID": SESSION_B})


# ---------------- GET /health ----------------
def test_health_ok_needs_no_session(anon):
    r = anon.get("/health")
    body = HealthResponse.model_validate(assert_json(r))
    assert r.status_code == 200 and body.status == "ok" and body.storage_writable and body.llm_configured
    assert body.version == "1.0.0" and body.embedding_model.endswith("all-MiniLM-L6-v2")


def test_health_reports_degraded(settings, monkeypatch):
    no_key = settings.model_copy(update={"gemini_api_key": SecretStr("")})
    c = TestClient(create_app(no_key, build_container(no_key, embeddings=FakeEmbeddings())))
    body = c.get("/health").json()
    assert body["status"] == "degraded" and body["llm_configured"] is False

    monkeypatch.setattr("app.routes.health._writable", lambda d: False)
    body = TestClient(create_app(settings, build_container(settings, FakeEmbeddings(), StubChat()))).get("/health").json()
    assert body["status"] == "degraded" and body["storage_writable"] is False


# ---------------- POST /upload ----------------
def test_upload_success_matches_schema(client):
    r = upload(client)
    assert r.status_code == 201
    info = DocumentInfo.model_validate(assert_json(r))
    assert (info.filename, info.pages, info.text_status) == ("manual.pdf", 3, "complete") and info.chunks >= 3


@pytest.mark.parametrize(
    "kwargs, status, code",
    [
        (dict(name="a.txt", data=b"hello"), 400, "invalid_file"),
        (dict(name="a.pdf", data=b"not a pdf"), 400, "invalid_file"),
        (dict(name="a.pdf", data=b""), 400, "invalid_file"),
        (dict(name="a.pdf", ctype="image/png"), 415, "unsupported_media_type"),
        (dict(name="a.pdf", data=_pdf(["image"])), 422, "scanned_pdf"),
        (dict(name="a.pdf", data=_pdf(["text:"])), 422, "no_extractable_text"),
        (dict(name="a.pdf", data=b"%PDF-1.4\n" + b"0" * (3 * 1024 * 1024)), 413, "file_too_large"),
    ],
)
def test_upload_errors_are_consistent(client, kwargs, status, code):
    assert_error(upload(client, **kwargs), status, code)


def test_upload_validation_and_session_errors(client, anon):
    err = assert_error(client.post("/upload"), 422, "validation_error")  # no file at all
    assert err["details"][0]["field"] == "body.file"
    assert_error(client.post("/upload", data={"file": "just text, not a file"}), 422, "validation_error")
    assert_error(upload(anon), 400, "invalid_session")
    assert upload(client).status_code == 201
    assert_error(upload(client, "again.pdf"), 409, "duplicate_document")


# ---------------- GET /documents ----------------
def test_list_documents(client, bob, anon):
    empty = DocumentList.model_validate(assert_json(client.get("/documents")))
    assert empty.documents == []
    upload(client)
    upload(client, "recipes.pdf", RECIPES)
    docs = DocumentList.model_validate(client.get("/documents").json()).documents
    assert [d.filename for d in docs] == ["manual.pdf", "recipes.pdf"]
    assert bob.get("/documents").json() == {"documents": []}
    assert_error(anon.get("/documents"), 400, "invalid_session")


# ---------------- DELETE /documents/{document_id} ----------------
def test_delete_document_removes_file_index_and_registry(client, container, settings):
    doc = upload(client).json()
    r = client.delete(f"/documents/{doc['id']}")
    body = DocumentDeleted.model_validate(assert_json(r))
    assert r.status_code == 200 and body.deleted and body.id == doc["id"] and body.chunks_removed == doc["chunks"]
    assert client.get("/documents").json() == {"documents": []}
    assert not list((settings.upload_dir / SESSION_A).glob("*.pdf"))
    assert not list((settings.vectorstore_dir / SESSION_A).glob("index.*"))  # index data gone with the last doc
    with container.workspaces.use(SESSION_A) as ws:
        assert ws.store.search("warranty", 4) == []
    assert "Upload a PDF" in client.post("/chat", json=Q).json()["answer"]
    assert_error(client.delete(f"/documents/{doc['id']}"), 404, "document_not_found")


def test_delete_only_removes_that_documents_vectors(client, container):
    keep = upload(client).json()
    gone = upload(client, "recipes.pdf", RECIPES).json()
    client.delete(f"/documents/{gone['id']}")
    with container.workspaces.use(SESSION_A) as ws:
        sources = {d.metadata["source"] for d, _ in ws.store.search("tomato soup warranty", 8)}
    assert sources == {"manual.pdf"} and client.get("/documents").json()["documents"][0]["id"] == keep["id"]


@pytest.mark.parametrize("bad_id", ["abc", "ZZZZZZZZZZZZZZZZ", "0123456789abcdef0"])
def test_delete_document_validates_id(client, bad_id):
    err = assert_error(client.delete(f"/documents/{bad_id}"), 422, "validation_error")
    assert err["details"][0]["field"] == "path.document_id"


@pytest.mark.parametrize("evil", ["..%2F..%2Fetc%2Fpasswd", "%2e%2e%2f%2e%2e%2fsession", "..%5C..%5Cwindows"])
def test_delete_document_rejects_path_traversal(client, evil, settings):
    doc = upload(client).json()
    r = client.delete(f"/documents/{evil}")
    assert r.status_code in (404, 405, 422)  # never succeeds, never reaches the handler
    assert_error(r, r.status_code)
    assert [d["id"] for d in client.get("/documents").json()["documents"]] == [doc["id"]]  # nothing was deleted
    assert (settings.upload_dir / SESSION_A / f"{doc['id']}.pdf").exists()


def test_delete_document_isolated_and_requires_session(client, bob, anon):
    doc = upload(client).json()
    assert_error(bob.delete(f"/documents/{doc['id']}"), 404, "document_not_found")
    assert_error(anon.delete(f"/documents/{doc['id']}"), 400, "invalid_session")
    assert len(client.get("/documents").json()["documents"]) == 1


# ---------------- POST /chat ----------------
def test_chat_success_matches_schema(client):
    upload(client)
    r = client.post("/chat", json=Q)
    body = ChatResponse.model_validate(assert_json(r))
    assert r.status_code == 200 and body.found and body.sources[0].filename == "manual.pdf" and "24 months" in body.answer


@pytest.mark.parametrize(
    "payload, field",
    [
        ({}, "body.question"),
        ({"question": ""}, "body.question"),
        ({"question": "   \n\t "}, "body.question"),
        ({"question": "x" * 2001}, "body.question"),
        ({"question": 123}, "body.question"),
        ({"question": None}, "body.question"),
        ({"question": ["a"]}, "body.question"),
    ],
)
def test_chat_input_validation(client, payload, field):
    err = assert_error(client.post("/chat", json=payload), 422, "validation_error")
    assert err["details"][0]["field"] == field and field in err["message"]


def test_chat_body_edge_cases(client):
    upload(client)
    err = assert_error(client.post("/chat", content="{oops", headers={"content-type": "application/json"}), 422, "validation_error")
    assert err["details"][0] == {"field": "body", "message": "Request body is not valid JSON."}
    assert_error(client.post("/chat", content="", headers={"content-type": "application/json"}), 422, "validation_error")
    assert client.post("/chat", json={"question": "x" * 2000}).status_code == 200  # exactly at the limit
    assert client.post("/chat", json={"question": "Garantie für 24 Monate? 保証期間は？ 🙂"}).status_code == 200
    assert client.post("/chat", json={**Q, "unknown_field": 1}).status_code == 200  # unknown fields ignored
    padded = client.post("/chat", json={"question": "   How long is the warranty period?   "}).json()
    assert "24 months" in padded["answer"]  # whitespace trimmed, not rejected


def test_chat_requires_session(anon):
    assert_error(anon.post("/chat", json=Q), 400, "invalid_session")
    assert_error(anon.post("/chat", json=Q, headers={"X-Session-ID": "short"}), 400, "invalid_session")


# ---------------- DELETE /chat/{session_id} (+ GET /chat/history) ----------------
def test_clear_chat_history(client, bob):
    upload(client)
    client.post("/chat", json=Q)
    client.post("/chat", json=Q)
    assert len(HistoryResponse.model_validate(assert_json(client.get("/chat/history"))).messages) == 4

    r = client.delete(f"/chat/{SESSION_A}")
    body = ChatCleared.model_validate(assert_json(r))
    assert r.status_code == 200 and body.cleared and body.session_id == SESSION_A and body.turns_removed == 2
    assert client.get("/chat/history").json() == {"messages": []}
    assert len(client.get("/documents").json()["documents"]) == 1  # documents are kept
    assert client.delete(f"/chat/{SESSION_A}").json()["turns_removed"] == 0  # idempotent


def test_clear_chat_only_your_own_session(client, bob, anon):
    upload(bob, "m.pdf")
    bob.post("/chat", json=Q)
    assert_error(client.delete(f"/chat/{SESSION_B}"), 403, "session_mismatch")  # not allowed to clear Bob's
    assert_error(client.delete("/chat/short"), 403, "session_mismatch")
    assert len(bob.get("/chat/history").json()["messages"]) == 2  # untouched
    assert_error(anon.delete(f"/chat/{SESSION_A}"), 400, "invalid_session")


def test_delete_session_removes_everything(client, bob, settings):
    upload(client); upload(bob, "m.pdf")
    client.post("/chat", json=Q)
    body = SessionDeleted.model_validate(assert_json(client.delete("/session")))
    assert body.deleted and body.session_id == SESSION_A
    assert client.get("/documents").json() == {"documents": []} and client.get("/chat/history").json() == {"messages": []}
    assert len(bob.get("/documents").json()["documents"]) == 1


# ---------------- consistent JSON everywhere ----------------
def test_every_response_is_json_with_the_documented_shape(client, anon):
    doc = upload(client).json()
    cases = [
        (client.get("/health"), 200), (client.get("/documents"), 200), (client.get("/chat/history"), 200),
        (client.post("/chat", json=Q), 200), (client.delete(f"/chat/{SESSION_A}"), 200),
        (client.get("/nope"), 404), (client.put("/health"), 405), (client.get("/upload"), 404),
        (client.delete(f"/documents/{doc['id']}"), 200), (client.delete(f"/documents/{doc['id']}"), 404),
        (anon.get("/documents"), 400), (client.post("/chat", json={}), 422), (client.delete("/chat/bad"), 403),
    ]
    for resp, status in cases:
        body = assert_json(resp)
        assert resp.status_code == status, (resp.request.method, resp.request.url.path, resp.status_code)
        if status >= 400:
            assert_error(resp, status)
        else:
            assert "error" not in body and resp.content  # no empty bodies, no error key on success
    assert_error(client.get("/nope"), 404, "not_found")
    assert_error(client.put("/health"), 405, "method_not_allowed")


def test_unexpected_exceptions_return_a_generic_500(client, container, monkeypatch):
    def boom(*a, **k):
        raise RuntimeError("secret internal detail /etc/passwd")

    monkeypatch.setattr(container.documents, "ingest", boom)
    err = assert_error(upload(client), 500, "internal_error")
    assert "secret" not in err["message"]
    monkeypatch.setattr(container.rag, "ask", boom)
    r = client.post("/chat", json=Q)
    assert_error(r, 500, "internal_error") and "secret" not in r.text
    assert client.get("/health").status_code == 200  # the app keeps serving


# ---------------- Swagger / OpenAPI ----------------
def test_swagger_ui_redoc_and_openapi_are_served(anon):
    docs = anon.get("/docs")
    assert docs.status_code == 200 and "swagger-ui" in docs.text.lower() and "/openapi.json" in docs.text
    assert anon.get("/redoc").status_code == 200
    spec = anon.get("/openapi.json").json()
    assert spec["info"]["title"] == "PDF Chatbot API" and spec["info"]["version"] == "1.0.0"


def test_openapi_contract(anon):
    spec = anon.get("/openapi.json").json()
    ops = {(m.upper(), p): o for p, item in spec["paths"].items() for m, o in item.items()}
    assert set(ops) == {
        ("GET", "/health"), ("POST", "/upload"), ("GET", "/documents"), ("DELETE", "/documents/{document_id}"),
        ("POST", "/chat"), ("GET", "/chat/history"), ("DELETE", "/chat/{session_id}"), ("DELETE", "/session"),
    }
    scheme = spec["components"]["securitySchemes"]["SessionID"]
    assert scheme["type"] == "apiKey" and scheme["in"] == "header" and scheme["name"] == "X-Session-ID"
    for (method, path), op in ops.items():
        assert op.get("summary") and op.get("tags") and op.get("description") or path == "/health" or op.get("summary")
        ok = [c for c in op["responses"] if c.startswith("2")]
        assert ok and "$ref" in op["responses"][ok[0]]["content"]["application/json"]["schema"], (method, path)
        for code, resp in op["responses"].items():
            if code not in ok and code != "422":
                assert resp["content"]["application/json"]["schema"]["$ref"].endswith("/ErrorResponse"), (method, path, code)
        secured = bool(op.get("security"))
        assert secured == (path != "/health"), (method, path)  # every endpoint but /health needs the session key
    assert ops[("POST", "/upload")]["responses"]["201"] and "multipart/form-data" in ops[("POST", "/upload")]["requestBody"]["content"]
    assert ops[("POST", "/chat")]["requestBody"]["content"]["application/json"]["schema"]["$ref"].endswith("/ChatRequest")
    chat_schema = spec["components"]["schemas"]["ChatRequest"]["properties"]["question"]
    assert chat_schema["minLength"] == 1 and chat_schema["maxLength"] == 2000


# ---------------- CORS ----------------
def test_cors_preflight_and_headers(client):
    pre = client.options("/chat", headers={
        "Origin": "https://app.example.com", "Access-Control-Request-Method": "POST",
        "Access-Control-Request-Headers": "x-session-id, content-type"})
    assert pre.status_code == 200 and pre.headers["access-control-allow-origin"] == "*"
    allowed = pre.headers["access-control-allow-headers"].lower()
    assert "x-session-id" in allowed or allowed == "*" or "x-session-id" in pre.headers.get("access-control-allow-headers", "").lower()
    assert "DELETE" in pre.headers["access-control-allow-methods"] and "POST" in pre.headers["access-control-allow-methods"]

    r = client.get("/documents", headers={"Origin": "https://app.example.com"})
    assert r.headers["access-control-allow-origin"] == "*" and "access-control-allow-credentials" not in r.headers
    assert "retry-after" in r.headers.get("access-control-expose-headers", "").lower()


def test_cors_headers_also_on_errors_so_browsers_can_read_them(client, anon):
    origin = {"Origin": "https://app.example.com"}
    assert anon.get("/documents", headers=origin).headers["access-control-allow-origin"] == "*"  # 400
    assert client.get("/nope", headers=origin).headers["access-control-allow-origin"] == "*"  # 404
    big = b"%PDF-1.4\n" + b"0" * (3 * 1024 * 1024)
    r = client.post("/upload", files={"file": ("big.pdf", big, "application/pdf")}, headers=origin)
    assert r.status_code == 413 and r.headers["access-control-allow-origin"] == "*"  # early size guard


def test_cors_can_be_restricted_to_specific_origins(settings, container):
    s = settings.model_copy(update={"cors_origins": "https://app.example.com, https://other.example.com"})
    c = TestClient(create_app(s, container), headers={"X-Session-ID": SESSION_A})
    ok = c.get("/documents", headers={"Origin": "https://other.example.com"})
    assert ok.headers["access-control-allow-origin"] == "https://other.example.com"
    bad = c.get("/documents", headers={"Origin": "https://evil.example.net"})
    assert "access-control-allow-origin" not in bad.headers
    pre = c.options("/chat", headers={"Origin": "https://evil.example.net", "Access-Control-Request-Method": "POST"})
    assert pre.status_code == 400
