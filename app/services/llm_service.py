"""Gemini chat model, built lazily so the app can start without an API key."""
import threading

from langchain_core.language_models import BaseChatModel

from app.config import Settings
from app.utils.exceptions import ConfigurationError


class LLMService:
    def __init__(self, settings: Settings, llm: BaseChatModel | None = None):
        self._settings = settings
        self._llm = llm  # injectable for tests
        self._lock = threading.Lock()

    @property
    def model_name(self) -> str:
        return self._settings.gemini_model

    @property
    def configured(self) -> bool:
        return self._llm is not None or bool(self._settings.gemini_api_key.get_secret_value().strip())

    def get(self) -> BaseChatModel:
        if self._llm is None:
            with self._lock:
                if self._llm is None:
                    if not self._settings.gemini_api_key.get_secret_value().strip():
                        raise ConfigurationError(
                            "GEMINI_API_KEY is not set. Add it to your .env file and restart the server."
                        )
                    from langchain_google_genai import ChatGoogleGenerativeAI

                    options = {
                        "model": self._settings.gemini_model,
                        "api_key": self._settings.gemini_api_key.get_secret_value().strip(),
                        "timeout": self._settings.llm_timeout_seconds,
                        "max_retries": 3,  # total attempts
                    }
                    # Gemini 3 works best at its default temperature, so only send one if asked to.
                    if self._settings.llm_temperature is not None:
                        options["temperature"] = self._settings.llm_temperature
                    self._llm = ChatGoogleGenerativeAI(**options)
        return self._llm
