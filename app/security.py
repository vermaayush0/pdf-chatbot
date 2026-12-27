"""Request limits and response headers for a publicly reachable server."""
import threading
import time
from collections import OrderedDict, deque

from fastapi import Request
from fastapi.responses import Response

_WINDOW = 60.0
_MAX_KEYS = 10_000
CSP = (
    "default-src 'self'; img-src 'self' data:; object-src 'none'; base-uri 'none'; "
    "frame-ancestors 'none'; form-action 'self'"
)


class RateLimiter:
    """Sliding one-minute window, in memory (the app runs as a single process)."""

    def __init__(self) -> None:
        self._hits: OrderedDict[str, deque[float]] = OrderedDict()
        self._lock = threading.Lock()

    def retry_after(self, limits: list[tuple[str, int]]) -> int:
        """Count one request against every (key, limit). Returns 0 if allowed, else seconds to wait.

        A rejected request is not counted, so one noisy client can't use up the shared limit.
        """
        now = time.monotonic()
        with self._lock:
            queues = []
            for key, limit in limits:
                if not limit:
                    continue
                hits = self._hits.setdefault(key, deque())
                self._hits.move_to_end(key)
                while hits and now - hits[0] >= _WINDOW:
                    hits.popleft()
                if len(hits) >= limit:
                    return int(_WINDOW - (now - hits[0])) + 1
                queues.append(hits)
            for hits in queues:
                hits.append(now)
            while len(self._hits) > _MAX_KEYS:
                self._hits.popitem(last=False)
        return 0


def client_ip(request: Request, trusted_hops: int) -> str:
    """The caller's address. Only the entries added by our own proxies can be trusted."""
    if trusted_hops:
        parts = [p.strip() for p in request.headers.get("x-forwarded-for", "").split(",") if p.strip()]
        if len(parts) >= trusted_hops:
            return parts[-trusted_hops]
    return request.client.host if request.client else "unknown"


def add_security_headers(request: Request, response: Response, production: bool) -> None:
    headers = response.headers
    headers["X-Content-Type-Options"] = "nosniff"
    headers["X-Frame-Options"] = "DENY"
    headers["Referrer-Policy"] = "no-referrer"
    if not request.url.path.startswith(("/docs", "/redoc")):  # Swagger UI loads from a CDN
        headers["Content-Security-Policy"] = CSP
    if "x-session-id" in request.headers:
        headers["Cache-Control"] = "no-store"  # private answers and document lists
    if production:
        headers["Strict-Transport-Security"] = "max-age=31536000"
