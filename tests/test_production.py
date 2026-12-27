"""Production settings: CORS, docs, limits, headers, health and secret handling."""
import pytest
from fastapi.testclient import TestClient

from app.config import Settings
from app.container import build_container
from app.main import create_app
from app.utils.logger import redact
from tests.conftest import MANUAL, RECIPES, SESSION_A, FakeEmbeddings, StubChat


@pytest.fixture
def make(tmp_path):
    def _make(**overrides):
        values = dict(
            _env_file=None, environment="production", gemini_api_key="AIza_secret_value",
            upload_dir=tmp_path / "u", vectorstore_dir=tmp_path / "v", chunk_size=300, chunk_overlap=50,
        )
        values.update(overrides)
        settings = Settings(**values)
        llm = StubChat() if settings.gemini_api_key.get_secret_value() else None
        container = build_container(settings, embeddings=FakeEmbeddings(), llm=llm)
        return TestClient(create_app(settings, container), headers={"X-Session-ID": SESSION_A})

    return _make


def _upload(client, data=MANUAL, name="manual.pdf"):
    return client.post("/upload", files={"file": (name, data, "application/pdf")})


def test_wildcard_cors_is_refused_without_leaking_the_key():
    with pytest.raises(ValueError) as error:
        Settings(_env_file=None, environment="production", cors_origins="*", gemini_api_key="AIza_secret_value")
    assert "AIza_secret_value" not in str(error.value)


def test_key_is_hidden_in_settings_repr():
    assert "AIza_secret_value" not in repr(Settings(_env_file=None, gemini_api_key="AIza_secret_value"))


def test_cors_allows_only_listed_origins(make):
    client = make(cors_origins="https://app.example.com/")
    good = client.get("/health", headers={"Origin": "https://app.example.com"})
    bad = client.get("/health", headers={"Origin": "https://evil.example.com"})
    assert good.headers["access-control-allow-origin"] == "https://app.example.com"
    assert "access-control-allow-origin" not in bad.headers


def test_docs_off_and_security_headers_on(make):
    client = make()
    assert client.get("/docs").status_code == 404
    assert client.get("/openapi.json").status_code == 404
    response = client.get("/documents")
    assert response.headers["x-frame-options"] == "DENY"
    assert response.headers["cache-control"] == "no-store"
    assert "default-src 'self'" in response.headers["content-security-policy"]


def test_private_files_are_not_served(make):
    client = make()
    _upload(client)
    for path in ("/.env", "/%2e%2e/.env", "/..%2f.env", "/%2e%2e/app/config.py",
                 f"/uploads/{SESSION_A}/x.pdf", "/vectorstore/", "/requirements.txt"):
        assert client.get(path).status_code == 404, path


def test_rate_limit_uses_the_proxy_supplied_address(make):
    client = make(rate_limit_chat_per_minute=2, trusted_proxy_hops=1)

    def ask(forwarded):
        return client.post("/chat", json={"question": "q"}, headers={"X-Forwarded-For": forwarded})

    assert [ask("1.1.1.1").status_code for _ in range(2)] == [200, 200]
    blocked = ask("9.9.9.9, 1.1.1.1")  # a made-up first entry doesn't get round the limit
    assert blocked.status_code == 429 and int(blocked.headers["retry-after"]) > 0
    assert ask("2.2.2.2").status_code == 200


def test_global_limit(make):
    client = make(rate_limit_global_per_minute=1)
    assert client.post("/chat", json={"question": "q"}).status_code == 200
    assert client.post("/chat", json={"question": "q"}).status_code == 429


def test_body_limits(make):
    client = make()
    assert client.post("/chat", content=iter([b"{}"])).status_code == 411
    assert client.post("/chat", content=b"x" * 70_000).status_code == 413


def test_quotas(make):
    client = make(max_documents_per_session=1)
    assert _upload(client).status_code == 201
    assert _upload(client, RECIPES, "r.pdf").json()["error"]["code"] == "quota_exceeded"


def test_storage_limit(make, tmp_path):
    client = make(max_storage_mb=1)
    (tmp_path / "u" / "other").mkdir(parents=True)
    (tmp_path / "u" / "other" / "big.pdf").write_bytes(b"0" * 2_000_000)
    assert _upload(client).status_code == 507


def test_health_endpoints(make):
    client = make()
    assert client.get("/health/live").status_code == 200
    assert client.get("/health/ready").status_code == 200
    unconfigured = make(gemini_api_key="")
    assert unconfigured.get("/health/ready").status_code == 503
    assert unconfigured.get("/health/live").status_code == 200


def test_session_ids_are_removed_from_logs():
    for line in ("DELETE /chat/3f2b8c1e-9a4d-4e2b-8f1a-0c9d7e6b5a43 200",
                 "DELETE /chat/" + "a" * 40, "Loaded from /app/data/vectorstore/" + "b" * 40):
        assert "[redacted]" in redact(line)
    assert redact("Indexed document 9f2c4a1b0d3e5f67") == "Indexed document 9f2c4a1b0d3e5f67"
