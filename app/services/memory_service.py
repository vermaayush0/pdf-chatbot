"""In-memory conversation history, one bounded history per session.

Bounds (all configurable): number of turns, total characters (a cheap proxy for tokens, roughly 4
characters per token), and number of sessions kept (least recently used are dropped).
"""
import threading
from collections import OrderedDict
from dataclasses import dataclass, field

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage

_ELLIPSIS = "…"


@dataclass(frozen=True)
class Turn:
    """One question/answer exchange. `sources` is kept so the UI can restore the chat."""

    question: str
    answer: str
    sources: list[dict] = field(default_factory=list)

    @property
    def size(self) -> int:
        return len(self.question) + len(self.answer)


class MemoryService:
    def __init__(self, max_turns: int, max_sessions: int, max_chars: int = 6000):
        self._max_turns = max_turns
        self._max_sessions = max_sessions
        self._max_chars = max_chars
        self._sessions: OrderedDict[str, list[Turn]] = OrderedDict()
        self._cleared: dict[str, int] = {}  # how often each session was cleared
        self._lock = threading.Lock()

    def get_turns(self, session_id: str) -> list[Turn]:
        with self._lock:
            turns = self._sessions.get(session_id)
            if turns is None:
                return []
            self._sessions.move_to_end(session_id)
            return list(turns)

    def get(self, session_id: str) -> list[BaseMessage]:
        """The session's history as LangChain messages, oldest first, ready for a prompt."""
        messages: list[BaseMessage] = []
        for turn in self.get_turns(session_id):
            messages += [HumanMessage(content=turn.question), AIMessage(content=turn.answer)]
        return messages

    def generation(self, session_id: str) -> int:
        with self._lock:
            return self._cleared.get(session_id, 0)

    def add_turn(
        self,
        session_id: str,
        question: str,
        answer: str,
        sources: list[dict] | None = None,
        generation: int | None = None,
    ) -> None:
        if self._max_turns == 0:  # memory disabled
            return
        with self._lock:
            if generation is not None and generation != self._cleared.get(session_id, 0):
                return  # the chat was cleared while this answer was being generated
            turns = self._sessions.get(session_id, []) + [Turn(question, answer, sources or [])]
            self._sessions[session_id] = self._trim(turns)
            self._sessions.move_to_end(session_id)
            while len(self._sessions) > self._max_sessions:
                self._sessions.popitem(last=False)  # evict least recently used session

    def clear(self, session_id: str) -> int:
        """Forget a session's history. Returns the number of turns removed."""
        with self._lock:
            self._cleared[session_id] = self._cleared.get(session_id, 0) + 1
            return len(self._sessions.pop(session_id, []))

    def _trim(self, turns: list[Turn]) -> list[Turn]:
        """Keep the newest turns within both the turn limit and the character budget."""
        turns = turns[-self._max_turns :]
        while len(turns) > 1 and sum(t.size for t in turns) > self._max_chars:
            turns = turns[1:]  # drop the oldest whole turn
        last = turns[-1]
        if last.size > self._max_chars:  # a single huge turn: shorten it rather than lose it
            q_keep = min(len(last.question), self._max_chars // 2)
            a_keep = self._max_chars - q_keep
            q = last.question if len(last.question) <= q_keep else last.question[:q_keep] + _ELLIPSIS
            a = last.answer if len(last.answer) <= a_keep else last.answer[:a_keep] + _ELLIPSIS
            turns[-1] = Turn(q, a, last.sources)
        return turns
