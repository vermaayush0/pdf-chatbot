"""Gemini embeddings: no local model, so the server needs far less memory."""
import math

from langchain_core.embeddings import Embeddings

_DIMENSIONS = 768
_BATCH = 20  # small requests stay under the free tier's per-minute token limit


def _unit(vector: list[float]) -> list[float]:
    # Shortened Gemini vectors aren't unit length, and FAISS compares by distance.
    norm = math.sqrt(sum(x * x for x in vector)) or 1.0
    return [x / norm for x in vector]


class GeminiEmbeddings(Embeddings):
    def __init__(self, model: str, api_key: str, timeout: int):
        from langchain_google_genai import GoogleGenerativeAIEmbeddings

        self._client = GoogleGenerativeAIEmbeddings(
            model=model,
            api_key=api_key,
            output_dimensionality=_DIMENSIONS,
            request_options={"timeout": timeout},
        )
        self._model = model

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return self._call(lambda: [_unit(v) for v in self._client.embed_documents(texts, batch_size=_BATCH)])

    def embed_query(self, text: str) -> list[float]:
        return self._call(lambda: _unit(self._client.embed_query(text)))

    def _call(self, request):
        from app.services.rag_service import translate_llm_error  # avoids an import cycle

        try:
            return request()
        except Exception as exc:
            # LangChain wraps the SDK error; the original carries the HTTP status.
            raise translate_llm_error(exc.__cause__ or exc.__context__ or exc, self._model) from exc
