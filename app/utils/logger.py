"""Logging setup. Session ids work like passwords, so they are removed from every log line."""
import logging
import re

# UUIDs anywhere (the frontend's session ids), and whatever follows /chat/ in a request path.
_SECRET = re.compile(
    r"[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}"
    r"|(?<=/chat/)[A-Za-z0-9_-]{32,64}"
    r"|(?<=vectorstore/)[A-Za-z0-9_-]{32,64}|(?<=uploads/)[A-Za-z0-9_-]{32,64}"
)


def redact(text: str) -> str:
    return _SECRET.sub("[redacted]", text)


class _RedactingFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        return redact(super().format(record))


class _RedactArgs(logging.Filter):
    """For uvicorn's access log, which has its own formatter."""

    def filter(self, record: logging.LogRecord) -> bool:
        if isinstance(record.args, tuple):
            record.args = tuple(redact(a) if isinstance(a, str) else a for a in record.args)
        return True


def setup_logging(level: str = "INFO") -> None:
    logging.basicConfig(level=getattr(logging, level.upper(), logging.INFO))
    formatter = _RedactingFormatter("%(asctime)s %(levelname)-7s %(name)s: %(message)s")
    for name in ("", "uvicorn", "uvicorn.error"):
        for handler in logging.getLogger(name).handlers:
            handler.setFormatter(formatter)
    access = logging.getLogger("uvicorn.access")
    if not any(isinstance(f, _RedactArgs) for f in access.filters):
        access.addFilter(_RedactArgs())


def get_logger(name: str) -> logging.Logger:
    return logging.getLogger(name)
