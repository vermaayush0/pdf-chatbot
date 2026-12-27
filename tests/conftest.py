"""Shared fixtures: fake embeddings, stub chat model, generated PDFs."""
import hashlib
import io
import re
from typing import Any

import numpy as np
import pytest
from fastapi.testclient import TestClient
from langchain_core.embeddings import Embeddings
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from pydantic import Field
from reportlab.lib.pagesizes import A4
from reportlab.pdfgen import canvas

from app.config import Settings
from app.container import build_container
from app.main import create_app
from app.services.rag_service import NOT_FOUND

SESSION_A = "session-a-" + "x" * 30  # session ids must be 32-64 chars
SESSION_B = "session-b-" + "y" * 30

_STOP = {"the", "is", "a", "of", "to", "and", "in", "how", "what", "from", "for", "at", "never"}


class FakeEmbeddings(Embeddings):
    """Deterministic bag-of-words hashing embeddings (no model download)."""

    dim = 256

    def _vec(self, text: str) -> list[float]:
        v = np.zeros(self.dim, dtype="float32")
        for tok in re.findall(r"[a-z0-9]+", text.lower()):
            if tok not in _STOP:
                v[int(hashlib.md5(tok.encode()).hexdigest(), 16) % self.dim] += 1.0
        n = np.linalg.norm(v)
        return (v / n if n else v).tolist()

    def embed_documents(self, texts):
        return [self._vec(t) for t in texts]

    def embed_query(self, text):
        return self._vec(text)


class StubChat(BaseChatModel):
    """Chat model that records calls and answers via a simple rule."""

    calls: list = Field(default_factory=list)
    follow_up_rewrite: str = "What is the warranty period of the Zephyr X200?"
    omit_used: bool = False

    @property
    def _llm_type(self) -> str:
        return "stub"

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        self.calls.append(messages)
        system = messages[0].content
        if "standalone question" in system:
            text = self.follow_up_rewrite
        elif "24 months" in system:
            blocks = re.findall(r"\[(\d+)\] [^\n]*\n(.*?)(?=\n\n\[\d+\] |\Z)", system, re.S)
            used = [n for n, body in blocks if "24 months" in body]
            text = "The warranty is 24 months from the date of purchase."
            if used and not self.omit_used:
                text += "\nUSED: " + ", ".join(used)
        else:
            text = NOT_FOUND
        return ChatResult(generations=[ChatGeneration(message=AIMessage(content=text))])


def make_pdf(pages: list[str]) -> bytes:
    buf = io.BytesIO()
    c = canvas.Canvas(buf, pagesize=A4)
    for text in pages:
        y = 800
        for line in text.split("\n"):
            c.drawString(50, y, line)
            y -= 18
        c.showPage()
    c.save()
    return buf.getvalue()


MANUAL = make_pdf(
    [
        "The warranty period for the Zephyr X200 blender is 24 months\nfrom the date of purchase.",
        "Cleaning: rinse the jug with warm water.\nDo not place the motor base in the dishwasher.",
        "Customer support is open Monday to Friday, 9am to 5pm.",
    ]
)
RECIPES = make_pdf(["Tomato soup needs ripe tomatoes, basil and olive oil.\nSimmer for 20 minutes."])
BLANK = make_pdf(["", ""])


@pytest.fixture
def settings(tmp_path):
    return Settings(
        _env_file=None,
        gemini_api_key="test-key",
        upload_dir=tmp_path / "uploads",
        vectorstore_dir=tmp_path / "vs",
        max_upload_mb=1,
        chunk_size=300,
        chunk_overlap=50,
        retrieval_k=3,
    )


@pytest.fixture
def stub_llm():
    return StubChat()


@pytest.fixture
def container(settings, stub_llm):
    return build_container(settings, embeddings=FakeEmbeddings(), llm=stub_llm)


@pytest.fixture
def client(settings, container):
    return TestClient(
        create_app(settings, container),
        raise_server_exceptions=False,
        headers={"X-Session-ID": SESSION_A},
    )
