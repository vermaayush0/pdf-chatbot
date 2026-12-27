"""Conversation memory: per-session history, follow-ups, size limits, isolation, clearing."""
from concurrent.futures import ThreadPoolExecutor

import pytest
from fastapi.testclient import TestClient

from app.container import build_container
from app.main import create_app
from app.services.memory_service import MemoryService
from tests.conftest import MANUAL, SESSION_A, SESSION_B, FakeEmbeddings
from tests.test_rag import ScriptedChat, is_condense

Q = "How long is the warranty period?"


def ask(client, text=Q):
    return client.post("/chat", json={"question": text})


def make(settings, handler=None, **overrides):
    handler = handler or (lambda m: "Short wise answer.\nUSED: 1")
    s = settings.model_copy(update=overrides)
    llm = ScriptedChat(handler=handler)
    container = build_container(s, embeddings=FakeEmbeddings(), llm=llm)
    app = create_app(s, container)
    a = TestClient(app, raise_server_exceptions=False, headers={"X-Session-ID": SESSION_A})
    b = TestClient(app, raise_server_exceptions=False, headers={"X-Session-ID": SESSION_B})
    for c in (a, b):
        assert c.post("/upload", files={"file": ("manual.pdf", MANUAL, "application/pdf")}).status_code == 201
    return a, b, llm, container


# ---------- unit: limits ----------
def test_turn_limit_keeps_newest_turns_in_order():
    m = MemoryService(max_turns=3, max_sessions=5)
    for i in range(6):
        m.add_turn("s", f"q{i}", f"a{i}")
    assert [t.question for t in m.get_turns("s")] == ["q3", "q4", "q5"]
    assert [x.content for x in m.get("s")] == ["q3", "a3", "q4", "a4", "q5", "a5"]


def test_character_budget_drops_oldest_whole_turns():
    m = MemoryService(max_turns=50, max_sessions=5, max_chars=100)
    for i in range(5):
        m.add_turn("s", f"question{i}", "x" * 30)  # 39 chars per turn -> only 2 fit in 100
    turns = m.get_turns("s")
    assert [t.question for t in turns] == ["question3", "question4"]
    assert sum(t.size for t in turns) <= 100


def test_one_oversized_turn_is_shortened_not_lost():
    m = MemoryService(max_turns=5, max_sessions=5, max_chars=300)
    m.add_turn("s", "What is covered?", "y" * 5000)
    (turn,) = m.get_turns("s")
    assert turn.question == "What is covered?" and turn.answer.endswith("…")
    assert turn.size <= 300 + 1  # budget (+ the ellipsis character)
    m.add_turn("s2", "q" * 1000, "a" * 1000)  # oversized question too
    t2 = m.get_turns("s2")[0]
    assert t2.size <= 300 + 2 and t2.question.endswith("…") and t2.answer


def test_memory_can_be_disabled():
    m = MemoryService(max_turns=0, max_sessions=5)
    m.add_turn("s", "q", "a")
    assert m.get("s") == [] and m.get_turns("s") == []


def test_sessions_are_independent_and_lru_bounded():
    m = MemoryService(max_turns=5, max_sessions=2)
    m.add_turn("a", "qa", "aa")
    m.add_turn("b", "qb", "ab")
    m.clear("a")
    assert m.get("a") == [] and [x.content for x in m.get("b")] == ["qb", "ab"]
    m.add_turn("c", "qc", "ac")
    m.add_turn("d", "qd", "ad")  # 'b' is now least recently used and is evicted
    assert m.get("b") == [] and m.get("d") != []


def test_concurrent_sessions_never_mix():
    m = MemoryService(max_turns=10, max_sessions=100, max_chars=100_000)

    def work(i):
        for n in range(40):
            m.add_turn(f"session-{i}", f"user{i}-q{n}", f"user{i}-a{n}")

    with ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(work, range(8)))
    for i in range(8):
        history = m.get(f"session-{i}")
        assert len(history) == 20  # 10 turns * 2 messages
        assert all(msg.content.startswith(f"user{i}-") for msg in history)


# ---------- API: follow-ups, limits, isolation, clearing ----------
def test_follow_up_is_rewritten_using_the_previous_turn(settings):
    seen = []

    def handler(messages):
        seen.append(messages)
        if is_condense(messages):
            return "What is the warranty period of the Zephyr X200?"
        return "It is 24 months.\nUSED: 1"

    a, _, llm, _ = make(settings, handler)
    ask(a)
    r = ask(a, "And how long does it last?")
    assert r.status_code == 200 and r.json()["found"] is True
    condense = next(m for m in seen if is_condense(m))
    assert [m.type for m in condense] == ["system", "human", "ai", "human"]
    assert condense[1].content == Q and condense[-1].content == "And how long does it last?"
    assert [m.type for m in seen[-1]] == ["system", "human", "ai", "human"]  # answer call sees history too


def test_history_sent_to_the_llm_is_capped_by_turns(settings):
    a, _, llm, _ = make(settings, memory_max_turns=2)
    for i in range(5):
        ask(a, f"{Q} (variation {i})")
    answer_call = [c for c in llm.calls if not is_condense(c)][-1]
    assert len(answer_call) == 1 + 2 * 2 + 1  # system + 2 remembered turns + current question
    assert "variation 2" in answer_call[1].content and "variation 3" in answer_call[3].content
    assert "variation 0" not in str([m.content for m in answer_call[1:]])


def test_history_sent_to_the_llm_is_capped_by_size(settings):
    long_answer = "Details. " * 25 + "\nUSED: 1"  # ~225 chars per answer
    a, _, llm, _ = make(settings, lambda m: "Q?" if is_condense(m) else long_answer, memory_max_chars=400)
    for _ in range(4):
        ask(a)
    answer_call = [c for c in llm.calls if not is_condense(c)][-1]
    history = answer_call[1:-1]
    assert 2 <= len(history) <= 2 and sum(len(m.content) for m in history) <= 400  # only the latest turn survives


def test_conversations_do_not_mix_between_sessions(settings):
    a, b, llm, _ = make(settings, lambda m: "Reply.\nUSED: 1")
    ask(a, "alpha-only-secret warranty question")
    n = len(llm.calls)
    ask(b, "How do I clean it?")
    b_calls = llm.calls[n:]
    assert len(b_calls) == 1  # no history -> no rewrite step
    assert "alpha-only-secret" not in str([m.content for m in b_calls[0]])
    assert len(a.get("/chat/history").json()["messages"]) == 2
    assert len(b.get("/chat/history").json()["messages"]) == 2
    assert "alpha-only-secret" not in b.get("/chat/history").text


def test_history_endpoint_returns_turns_with_sources(settings):
    a, _, _, _ = make(settings, lambda m: "It is 24 months.\nUSED: 1")
    ask(a)
    msgs = a.get("/chat/history").json()["messages"]
    assert [m["role"] for m in msgs] == ["user", "assistant"]
    assert msgs[0]["content"] == Q and msgs[1]["content"] == "It is 24 months."
    assert msgs[1]["sources"] and msgs[1]["sources"][0]["filename"] == "manual.pdf"
    assert a.get("/chat/history", headers={"X-Session-ID": "x" * 40}).json() == {"messages": []}


def test_clear_endpoint_forgets_conversation_but_keeps_documents(settings):
    a, b, llm, _ = make(settings, lambda m: "Q?" if is_condense(m) else "Ok 24 months.\nUSED: 1")
    ask(a); ask(b)
    assert a.delete(f"/chat/{SESSION_A}").status_code == 200
    assert a.get("/chat/history").json()["messages"] == []
    assert len(b.get("/chat/history").json()["messages"]) == 2  # other session untouched
    assert len(a.get("/documents").json()["documents"]) == 1  # documents kept
    n = len(llm.calls)
    ask(a)
    assert len(llm.calls) - n == 1  # a fresh conversation: no rewrite step
    assert a.delete(f"/chat/{SESSION_A}").status_code == 200 and a.delete(f"/chat/{SESSION_A}").status_code == 200  # idempotent


def test_delete_session_also_clears_history_and_failed_asks_are_not_remembered(settings):
    state = {"fail": False}

    def handler(m):
        if state["fail"]:
            raise RuntimeError("boom")
        return "Fine.\nUSED: 1"

    a, _, _, _ = make(settings, handler)
    ask(a)
    state["fail"] = True
    assert ask(a).status_code == 500
    assert len(a.get("/chat/history").json()["messages"]) == 2  # failed turn not stored
    assert a.delete("/session").status_code == 200
    assert a.get("/chat/history").json()["messages"] == []


def test_history_requires_a_valid_session(settings):
    a, _, _, _ = make(settings)
    r = a.get("/chat/history", headers={"X-Session-ID": "short"})
    assert r.status_code == 400 and r.json()["error"]["code"] == "invalid_session"


def test_defaults_are_sensible():
    from app.config import Settings

    s = Settings(_env_file=None)
    assert (s.memory_max_turns, s.memory_max_chars) == (6, 6000)
