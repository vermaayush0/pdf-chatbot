"""Small JSON-backed record of uploaded documents."""
import json
import threading
from pathlib import Path

from app.schemas import DocumentInfo
from app.utils.logger import get_logger

log = get_logger(__name__)


class DocumentRegistry:
    def __init__(self, path: Path):
        self._path = path
        self._lock = threading.Lock()
        self._items: dict[str, DocumentInfo] = {}
        self._load()

    def _load(self) -> None:
        if not self._path.exists():
            return
        try:
            raw = json.loads(self._path.read_text(encoding="utf-8"))
            self._items = {k: DocumentInfo(**v) for k, v in raw.items()}
        except Exception:
            log.exception("Could not read %s; starting with an empty registry", self._path)

    def _save(self) -> None:
        self._path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self._path.with_suffix(".tmp")
        data = {k: v.model_dump() for k, v in self._items.items()}
        tmp.write_text(json.dumps(data, indent=2), encoding="utf-8")
        tmp.replace(self._path)

    def discard(self, doc_id: str) -> None:
        """Forget a record in memory only (used when saving it failed)."""
        with self._lock:
            self._items.pop(doc_id, None)

    def reset(self) -> None:
        with self._lock:
            self._items = {}

    def add(self, info: DocumentInfo) -> None:
        with self._lock:
            self._items[info.id] = info
            self._save()

    def get(self, doc_id: str) -> DocumentInfo | None:
        return self._items.get(doc_id)

    def remove(self, doc_id: str) -> None:
        with self._lock:
            self._items.pop(doc_id, None)
            self._save()

    def list(self) -> list[DocumentInfo]:
        return sorted(self._items.values(), key=lambda d: d.uploaded_at)

    def __len__(self) -> int:
        return len(self._items)
