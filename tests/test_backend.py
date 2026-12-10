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
    app = create_app(rag_dir=tmp_path / "empty_rag", llm_client=_MockLLM())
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
    app = create_app(rag_dir=tmp_path / "empty_rag", llm_client=_MockLLM())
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
    app = create_app(rag_dir=tmp_path / "empty_rag", llm_client=llm)

    class _FakeRetriever:
        def retrieve(self, q, k=4):
            return [{"source": "wikipedia", "title": "Mars", "text": "Mars appears red due to iron oxide."}]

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
