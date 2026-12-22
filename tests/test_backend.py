"""FastAPI backend tests: health, tools, Point & Ask, and SSE chat with mocked llama-server."""
from __future__ import annotations

import json
from pathlib import Path

from fastapi.testclient import TestClient

from quasar.backend.app import SYSTEM_PROMPT, create_app, format_context_passages


class _MockLLM:
    model = "quasar-2b-mock"

    def __init__(self):
        self.seen_messages: list[list[dict]] = []

    async def is_reachable(self) -> bool:
        return True

    async def complete_with_tools(self, messages, *, use_tools=True, temperature=0.2, max_tokens=512):
        self.seen_messages.append(messages)
        last_role = messages[-1]["role"]
        user_text = next((m["content"] for m in reversed(messages) if m["role"] == "user"), "")
        if use_tools and last_role == "user" and "M42" in user_text:
            return {"content": "", "tool_calls": [{"id": "c1", "name": "catalog", "arguments": {"name": "M42"}}]}
        return {"content": "M42 (NGC1976) is the Orion Nebula in Orion at magnitude 4.0.", "tool_calls": []}

    async def stream_chat(self, messages, *, temperature=0.3, max_tokens=700):
        self.seen_messages.append(messages)
        for chunk in ["M42 ", "(NGC1976) ", "is in ", "Orion ", "at magnitude 4.0."]:
            yield chunk


def test_backend_health_tools_and_identify(tmp_path: Path):
    app = create_app(rag_dir=tmp_path / "empty_rag", llm_client=_MockLLM(), chat_db_path=tmp_path / "chats.db")
    client = TestClient(app)

    h = client.get("/api/health")
    assert h.status_code == 200
    assert h.json()["llm_reachable"] is True

    calc = client.post("/api/tools/scope_calc", json={"aperture_mm": 200, "focal_length_mm": 1200, "eyepiece_mm": 25})
    assert calc.status_code == 200
    assert calc.json()["magnification"] == 48.0

    ident = client.post(
        "/api/identify",
        json={"alt_deg": 45.0, "az_deg": 180.0, "lat": 18.5204, "lon": 73.8567, "datetime": "2026-12-09T17:00:00Z", "radius_deg": 45.0},
    )
    assert ident.status_code == 200
    assert "identification" in ident.json()
    assert ident.json()["explanation"]


def test_backend_sse_chat_with_tool_execution_and_claims(tmp_path: Path):
    app = create_app(rag_dir=tmp_path / "empty_rag", llm_client=_MockLLM(), chat_db_path=tmp_path / "chats.db")
    client = TestClient(app)

    with client.stream(
        "POST",
        "/api/chat",
        json={"messages": [{"role": "user", "content": "Tell me about M42"}], "use_rag": False, "use_tools": True},
    ) as resp:
        assert resp.status_code == 200
        body = resp.read().decode("utf-8")

    assert "event: tool_result" in body
    assert "NGC1976" in body
    assert "event: done" in body
    # Parse final done payload
    done_line = [line for line in body.splitlines() if line.startswith("data: ")][-1]
    done = json.loads(done_line[6:])
    assert len(done["tool_calls"]) == 1
    assert done["claims"] and done["claims"][0]["badge"] == "verified"


def test_format_context_passages_matches_sft_prompt(tmp_path: Path):
    ctx = format_context_passages([
        {"source": "astroqa", "title": "Orion Nebula", "text": "M42 is visible to the naked eye."},
        {"source": "bright_stars", "chunk_id": "bs-1", "text": "Rigel is blue-white."},
    ])
    assert "\n\n# Context\n[1] (astroqa: Orion Nebula) M42 is visible to the naked eye." in ctx
    assert "[2] (bright_stars: bs-1) Rigel is blue-white." in ctx

    llm = _MockLLM()
    app = create_app(rag_dir=tmp_path / "empty_rag", llm_client=llm, chat_db_path=tmp_path / "chats.db")

    class _FakeRetriever:  # real Retriever results always carry the dense cosine as "score"
        def retrieve(self, q, k=4):
            return [{"source": "wikipedia", "title": "Mars", "text": "Mars appears red due to iron oxide.", "score": 0.85}]

    app.state.retriever = _FakeRetriever()
    client = TestClient(app)
    with client.stream(
        "POST",
        "/api/chat",
        json={"messages": [{"role": "user", "content": "Why is Mars red?"}], "use_rag": True, "use_tools": False},
    ) as resp:
        assert resp.status_code == 200
        resp.read()

    sys_msg = llm.seen_messages[0][0]["content"]
    assert sys_msg.startswith(SYSTEM_PROMPT)
    assert "# Context\n[1] (wikipedia: Mars) Mars appears red due to iron oxide." in sys_msg


def test_backend_chat_history_crud_and_sse_persistence(tmp_path: Path):
    app = create_app(rag_dir=tmp_path / "empty_rag", llm_client=_MockLLM(), chat_db_path=tmp_path / "chats.db")
    client = TestClient(app)

    assert client.get("/api/chats").json()["chats"] == []

    # Turn 1 with chat_id="new" persists conversation + evidence metadata
    with client.stream(
        "POST",
        "/api/chat",
        json={
            "messages": [{"role": "user", "content": "Tell me about M42 Orion Nebula"}],
            "use_rag": False,
            "use_tools": True,
            "chat_id": "new",
        },
    ) as resp:
        assert resp.status_code == 200
        body = resp.read().decode("utf-8")

    done_line = [line for line in body.splitlines() if line.startswith("data: ")][-1]
    done = json.loads(done_line[6:])
    chat_id = done["chat_id"]
    assert chat_id
    assert done["title"] == "Tell me about M42 Orion Nebula"

    # Turn 2 appends while preserving Turn 1 toolCalls/claims
    with client.stream(
        "POST",
        "/api/chat",
        json={
            "messages": [
                {"role": "user", "content": "Tell me about M42 Orion Nebula"},
                {"role": "assistant", "content": done["answer"]},
                {"role": "user", "content": "Is it bright?"},
            ],
            "use_rag": False,
            "use_tools": False,
            "chat_id": chat_id,
        },
    ) as resp2:
        assert resp2.status_code == 200
        resp2.read()

    detail = client.get(f"/api/chats/{chat_id}").json()
    assert len(detail["messages"]) == 4
    assert detail["messages"][1]["toolCalls"]
    assert detail["messages"][1]["claims"]

    # Search, rename, pin, direct create, and delete
    other = client.post(
        "/api/chats",
        json={"title": "Saturn rings", "messages": [{"role": "user", "content": "Why does Saturn have rings?"}]},
    ).json()
    assert client.get("/api/chats", params={"q": "Saturn"}).json()["chats"][0]["id"] == other["id"]

    patched = client.patch(f"/api/chats/{chat_id}", json={"title": "Orion M42 Notes", "pinned": True}).json()
    assert patched["title"] == "Orion M42 Notes"
    assert patched["pinned"] is True

    listed = client.get("/api/chats").json()["chats"]
    assert [c["id"] for c in listed] == [chat_id, other["id"]]

    assert client.delete(f"/api/chats/{chat_id}").json() == {"deleted": True, "id": chat_id}
    assert client.get(f"/api/chats/{chat_id}").status_code == 404


def test_backend_deduplicates_repeated_tool_calls_and_preserves_tool_ids(tmp_path: Path):
    class _LoopingToolLLM:
        model = "quasar-2b-loop"

        def __init__(self):
            self.seen_calls_history = []

        async def is_reachable(self) -> bool:
            return True

        async def complete_with_tools(self, messages, *, use_tools=True, temperature=0.2, max_tokens=512):
            self.seen_calls_history.append(messages)
            return {
                "content": "",
                "tool_calls": [{"id": "call_dup", "name": "catalog", "arguments": {"name": "Gliese 667Cc"}}],
                "raw_message": {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {
                            "id": "call_dup",
                            "type": "function",
                            "function": {"name": "catalog", "arguments": '{"name": "Gliese 667Cc"}'},
                        }
                    ],
                },
            }

        async def stream_chat(self, messages, *, temperature=0.3, max_tokens=700):
            self.seen_calls_history.append(messages)
            yield "Proxima Centauri b is the closest known exoplanet."

    llm = _LoopingToolLLM()
    app = create_app(rag_dir=tmp_path / "empty_rag", llm_client=llm, chat_db_path=tmp_path / "chats.db")
    client = TestClient(app)

    with client.stream(
        "POST",
        "/api/chat",
        json={"messages": [{"role": "user", "content": "what is the closest exoplanet"}], "use_rag": False, "use_tools": True},
    ) as resp:
        assert resp.status_code == 200
        body = resp.read().decode("utf-8")

    done_line = [line for line in body.splitlines() if line.startswith("data: ")][-1]
    done = json.loads(done_line[6:])
    assert len(done["tool_calls"]) == 1
    assert "Proxima Centauri b" in done["answer"]
    final_msgs = llm.seen_calls_history[-1]
    asst_turn = next(m for m in final_msgs if m["role"] == "assistant")
    tool_turn = next(m for m in final_msgs if m["role"] == "tool")
    assert asst_turn["tool_calls"][0]["id"] == "call_dup"
    assert tool_turn["tool_call_id"] == "call_dup"


def test_backend_session_scoping_isolates_chat_history(tmp_path: Path):
    app = create_app(rag_dir=tmp_path / "empty_rag", llm_client=_MockLLM(), chat_db_path=tmp_path / "chats.db")
    client = TestClient(app)

    alice = client.post(
        "/api/chats",
        headers={"X-Session-ID": "alice-browser"},
        json={"title": "Alice Sky", "messages": [{"role": "user", "content": "Orion"}]},
    ).json()
    bob = client.post(
        "/api/chats",
        headers={"X-Session-ID": "bob-browser"},
        json={"title": "Bob Sky", "messages": [{"role": "user", "content": "Saturn"}]},
    ).json()

    assert [c["id"] for c in client.get("/api/chats", headers={"X-Session-ID": "alice-browser"}).json()["chats"]] == [
        alice["id"]
    ]
    assert [c["id"] for c in client.get("/api/chats", headers={"X-Session-ID": "bob-browser"}).json()["chats"]] == [
        bob["id"]
    ]
    assert client.get(f"/api/chats/{alice['id']}", headers={"X-Session-ID": "bob-browser"}).status_code == 404
    assert client.delete(f"/api/chats/{alice['id']}", headers={"X-Session-ID": "bob-browser"}).status_code == 404


def test_chat_search_ignores_metadata_and_finds_old_rows(tmp_path: Path):
    from quasar.backend.chat_store import ChatStore

    store = ChatStore(tmp_path / "search.db")
    target = store.save_chat(
        title="Early sky log",
        messages=[
            {"role": "user", "content": "Where is Andromeda tonight?"},
            {
                "role": "assistant",
                "content": "M31 is high in the northeast.",
                "claims": [{"text": "M31 is high", "badge": "verified", "grounded": True}],
                "sources": [{"chunk_id": "nasa-secret-token", "source": "nasa", "text": "x"}],
            },
        ],
    )
    for i in range(5):
        store.save_chat(title=f"Noise {i}", messages=[{"role": "user", "content": f"Mars note {i}"}])

    # Metadata keys/values ("verified", "nasa-secret-token") must not match user/assistant content search.
    assert store.list_chats(query="verified") == []
    assert store.list_chats(query="nasa-secret-token") == []
    # Older matching chat is still found even when limit is smaller than total rows.
    hits = store.list_chats(query="andromeda", limit=2)
    assert [h["id"] for h in hits] == [target["id"]]
    # SQL LIKE wildcards are escaped cleanly.
    assert store.list_chats(query="%") == []


def test_identify_applies_rag_relevance_gate(tmp_path: Path):
    app = create_app(rag_dir=tmp_path / "empty_rag", llm_client=_MockLLM(), chat_db_path=tmp_path / "chats.db")

    class _WeakRetriever:
        n_chunks = 1
        mode = "hybrid"

        def retrieve(self, q, k=2):
            return [{"source": "orbit", "title": "Unrelated", "text": "Baking bread", "score": 0.42, "bm25_score": 1.2}]

    app.state.retriever = _WeakRetriever()
    client = TestClient(app)
    resp = client.post(
        "/api/identify",
        json={"alt_deg": 45.0, "az_deg": 180.0, "lat": 18.5204, "lon": 73.8567, "datetime": "2026-12-09T17:00:00Z", "radius_deg": 45.0},
    )
    assert resp.status_code == 200
    assert resp.json()["sources"] == []


def test_cors_does_not_allow_wildcard_with_credentials(tmp_path: Path):
    app = create_app(rag_dir=tmp_path / "empty_rag", llm_client=_MockLLM(), chat_db_path=tmp_path / "chats.db")
    client = TestClient(app)
    ok = client.options(
        "/api/health",
        headers={"Origin": "http://127.0.0.1:8000", "Access-Control-Request-Method": "GET"},
    )
    assert ok.headers.get("access-control-allow-origin") == "http://127.0.0.1:8000"
    blocked = client.options(
        "/api/health",
        headers={"Origin": "https://evil.example", "Access-Control-Request-Method": "GET"},
    )
    assert "access-control-allow-origin" not in blocked.headers


def test_backend_stream_turn_streams_tokens_without_buffering(tmp_path: Path):
    class _StreamingTurnLLM:
        model = "quasar-2b-stream"

        async def is_reachable(self) -> bool:
            return True

        async def stream_turn(self, messages, *, use_tools=True, tool_choice="auto", temperature=0.25, max_tokens=700):
            for tok in ["Mars ", "is ", "red."]:
                yield {"type": "token", "text": tok}

    app = create_app(rag_dir=tmp_path / "empty_rag", llm_client=_StreamingTurnLLM(), chat_db_path=tmp_path / "chats.db")
    client = TestClient(app)

    with client.stream(
        "POST",
        "/api/chat",
        json={"messages": [{"role": "user", "content": "Why is Mars red?"}], "use_rag": False, "use_tools": True},
    ) as resp:
        assert resp.status_code == 200
        body = resp.read().decode("utf-8")

    token_events = [line for line in body.splitlines() if line == "event: token"]
    assert len(token_events) == 3
    done_line = [line for line in body.splitlines() if line.startswith("data: ")][-1]
    assert json.loads(done_line[6:])["answer"] == "Mars is red."


def test_small_talk_and_weak_matches_send_no_context(tmp_path: Path):
    """'Hi' used to pull in papers about HI (neutral hydrogen); the model then answered about hydrogen."""
    from quasar.rag.gate import is_small_talk, relevant_passages

    for msg in ["Hi", "hi!", "Hello there", "hey", "Thanks a lot", "thank you", "Good morning", "who are you?", "ok"]:
        assert is_small_talk(msg), msg
    for msg in ["Hi, what is a nebula?", "How hot is the Sun?", "Tell me about M42.", "Which planets can I see tonight?"]:
        assert not is_small_talk(msg), msg
    assert relevant_passages([{"score": 0.65}, {"score": 0.62}], min_score=0.70) == []
    assert len(relevant_passages([{"score": 0.71}, {"score": 0.6}], min_score=0.70)) == 2

    llm = _MockLLM()
    app = create_app(rag_dir=tmp_path / "empty_rag", llm_client=llm, chat_db_path=tmp_path / "chats.db")
    calls: list[str] = []

    class _FakeRetriever:
        def retrieve(self, q, k=4):
            calls.append(q)
            score = 0.66 if "bread" in q else 0.85
            return [{"source": "arxiv", "title": "HI survey", "text": "Neutral hydrogen HI gas.", "score": score}]

    app.state.retriever = _FakeRetriever()
    client = TestClient(app)

    def system_for(text: str) -> str:
        with client.stream("POST", "/api/chat", json={"messages": [{"role": "user", "content": text}],
                                                       "use_rag": True, "use_tools": False}) as resp:
            assert resp.status_code == 200
            resp.read()
        return llm.seen_messages[-1][0]["content"]

    assert "# Context" not in system_for("Hi")
    assert calls == []                                    # small talk: no retrieval at all
    assert "# Context" not in system_for("How do I bake bread?")   # retrieved, but below the gate
    assert "# Context" in system_for("What is HI gas?")            # relevant: passages sent


def test_model_switch_routes_to_the_chosen_llm_and_uses_the_training_prompt(tmp_path: Path):
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "training"))
    import sft_checks

    big, mini = _MockLLM(), _MockLLM()
    big.model, mini.model = "quasar-2b", "quasar-mini-0.8b"
    app = create_app(rag_dir=tmp_path / "empty_rag", llm_clients={"2b": big, "0.8b": mini},
                     chat_db_path=tmp_path / "chats.db")
    client = TestClient(app)

    health = client.get("/api/health").json()
    assert [m["id"] for m in health["models"]] == ["2b", "0.8b"]
    assert health["default_model"] == "2b"

    def ask(model, **extra):
        body = {"messages": [{"role": "user", "content": "Why is Mars red?"}], "use_rag": False, "use_tools": False,
                "model": model, **extra}
        with client.stream("POST", "/api/chat", json=body) as resp:
            return resp.read().decode()

    ask("0.8b", local_time="2026-12-11T21:00:00+05:30", location={"lat": 19.076, "lon": 72.8777, "name": "Mumbai, IN"})
    assert mini.seen_messages and not big.seen_messages
    sys_msg = mini.seen_messages[-1][0]["content"]
    parsed = sft_checks.parse_system_message(sys_msg)  # exactly the training format
    assert parsed["now"] == "2026-12-11T21:00:00+05:30"
    assert parsed["location"] == ("Mumbai IN", 19.08, 72.88)

    ask(None)
    assert big.seen_messages  # no model given -> default (2B)
    assert "Unknown model" in ask("70b")


def test_tavily_web_search_triggers_merges_and_guards(tmp_path: Path):
    import asyncio
    from unittest.mock import patch

    from quasar.rag.web import TavilyClient, classify_confidence, is_abstention

    assert is_abstention("I'm not sure. The information I have here doesn't cover that.")
    assert is_abstention("I'm not sure. The catalog doesn't have reliable information about that.")
    assert not is_abstention("Mars looks red because of iron oxide on its surface.")

    assert classify_confidence("nasa.gov", "NASA Artemis II", 0.7) == "high"
    assert classify_confidence("facebook.com", "Moon and Saturn post", 0.95) == "low"
    assert classify_confidence("sachitheseer.com", "Star alignment", 0.9) == "low"
    assert classify_confidence("tldrdailynews.com", "December skywatch", 0.65) == "medium"

    class _FakeResp:
        def raise_for_status(self):
            return None

        def json(self):
            return {
                "answer": "On December 17, 2026, the Moon passes near Saturn in the evening sky.",
                "results": [
                    {
                        "title": "Moon & Saturn FB Post",
                        "url": "https://www.facebook.com/groups/astro/123",
                        "content": "Saw a post about Moon and Saturn alignment!",
                        "score": 0.99,
                    },
                    {
                        "title": "December 2026 Sky Guide",
                        "url": "https://www.timeanddate.com/astronomy/december-2026",
                        "content": "Saturn and the waxing Moon appear close together after sunset.",
                        "score": 0.91,
                    },
                    {
                        "title": "Skywatching Roundup",
                        "url": "https://tldrdailynews.com/sky",
                        "content": "Several evening highlights appear mid-December.",
                        "score": 0.72,
                    },
                ],
            }

    class _FakeAsyncClient:
        def __init__(self, **kw):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return False

        async def post(self, url, json=None):
            assert "exclude_domains" not in json
            assert json["search_depth"] == "basic"
            assert json["include_answer"] == "basic"
            return _FakeResp()

    with patch("quasar.rag.web.httpx.AsyncClient", _FakeAsyncClient):
        hits = asyncio.run(TavilyClient(api_key="tvly-test").search("star alignment astronomy December 17, 2026", max_results=3))
    assert [h["confidence"] for h in hits] == ["high", "medium", "low"]
    assert [h["domain"] for h in hits] == ["timeanddate.com", "tldrdailynews.com", "facebook.com"]
    assert "Moon passes near Saturn" in hits[0]["text"]
    assert TavilyClient(api_key="").is_configured is False

    class _FakeWeb:
        is_configured = True

        def __init__(self):
            self.queries: list[str] = []

        async def search(self, query: str, *, max_results: int = 3):
            self.queries.append(query)
            return [
                {
                    "chunk_id": "tavily:0",
                    "source": "web",
                    "domain": "nasa.gov",
                    "title": "Artemis II Update",
                    "url": "https://www.nasa.gov/artemis-ii",
                    "text": "Artemis II is scheduled for crewed lunar flyby.",
                    "score": 0.91,
                    "confidence": "high",
                    "retrieval": "tavily",
                },
                {
                    "chunk_id": "tavily:1",
                    "source": "web",
                    "domain": "facebook.com",
                    "title": "Space Fans Post",
                    "url": "https://facebook.com/post/1",
                    "text": "Excited for Artemis II lunar flyby.",
                    "score": 0.85,
                    "confidence": "low",
                    "retrieval": "tavily",
                },
            ]

    class _AbstainThenWebLLM(_MockLLM):
        async def complete_with_tools(self, messages, *, use_tools=True, temperature=0.2, max_tokens=512):
            self.seen_messages.append(messages)
            sys_c = messages[0]["content"]
            if "(web: Artemis II Update)" in sys_c:
                return {"content": "Artemis II is scheduled for a crewed lunar flyby [1].", "tool_calls": []}
            return {"content": "I'm not sure. The information I have here doesn't cover that.", "tool_calls": []}

        async def stream_chat(self, messages, *, temperature=0.3, max_tokens=700):
            self.seen_messages.append(messages)
            sys_c = messages[0]["content"]
            if "(web: Artemis II Update)" in sys_c:
                yield "Artemis II is scheduled for a crewed lunar flyby [1]."
            else:
                yield "I'm not sure. The information I have here doesn't cover that."

    class _FakeRetriever:
        n_chunks = 3
        mode = "hybrid"

        def retrieve(self, q, k=3):
            return [{"source": "orbit", "title": "Unrelated", "text": "Weak match.", "score": 0.55}]

    web = _FakeWeb()
    llm = _AbstainThenWebLLM()
    app = create_app(rag_dir=tmp_path / "empty_rag", llm_client=llm, web_client=web, chat_db_path=tmp_path / "chats.db")
    app.state.retriever = _FakeRetriever()
    client = TestClient(app)

    assert client.get("/api/health").json()["web_available"] is True

    def send(text: str, *, use_web: bool = False):
        with client.stream(
            "POST",
            "/api/chat",
            json={"messages": [{"role": "user", "content": text}], "use_rag": not use_web, "use_tools": not use_web, "use_web": use_web},
        ) as resp:
            assert resp.status_code == 200
            return resp.read().decode("utf-8")

    # 1. Normal turn stays offline even on out-of-corpus query -> abstains and offers web search
    body_offline = send("What is the latest Artemis II launch update?", use_web=False)
    assert web.queries == []
    done_offline = json.loads([line for line in body_offline.splitlines() if line.startswith("data: ")][-1][6:])
    assert done_offline["offer_web_search"] is True

    # 2. Small talk never offers web search
    body_hi = send("Hi", use_web=False)
    done_hi = json.loads([line for line in body_hi.splitlines() if line.startswith("data: ")][-1][6:])
    assert done_hi["offer_web_search"] is False

    # 3. User clicks "Want to look on the internet for your answer?" (use_web=True) -> calls Tavily, preserves low-conf source
    body_web = send("What is the latest Artemis II launch update?", use_web=True)
    assert len(web.queries) == 1
    assert "event: status" in body_web and "Searching live web..." in body_web
    done_web = json.loads([line for line in body_web.splitlines() if line.startswith("data: ")][-1][6:])
    assert done_web["offer_web_search"] is False
    assert [s["confidence"] for s in done_web["sources"]] == ["high", "low"]
    assert done_web["claims"] and done_web["claims"][0]["badge"] == "verified"

    # 4. Prior abstention turns in history are stripped before calling the LLM so they don't anchor web/RAG answers
    prior_seen = len(llm.seen_messages)
    with client.stream(
        "POST",
        "/api/chat",
        json={
            "messages": [
                {"role": "user", "content": "What is M999?"},
                {"role": "assistant", "content": "I'm not sure. The catalog doesn't have reliable information about that, so I can't answer it reliably."},
                {"role": "user", "content": "Tell me about Orion"},
                {"role": "assistant", "content": "Orion is a prominent winter constellation."},
                {"role": "user", "content": "What is the latest Artemis II launch update?"},
                {"role": "assistant", "content": "I'm not sure. The catalog doesn't have reliable information about that, so I can't answer it reliably."},
                {"role": "user", "content": "What is the latest Artemis II launch update?"},
            ],
            "use_rag": False,
            "use_tools": False,
            "use_web": True,
        },
    ) as resp:
        assert resp.status_code == 200
        resp.read()
    sent_to_llm = llm.seen_messages[prior_seen]
    assert [m["content"] for m in sent_to_llm[1:]] == [
        "Tell me about Orion",
        "Orion is a prominent winter constellation.",
        "What is the latest Artemis II launch update?",
    ]

