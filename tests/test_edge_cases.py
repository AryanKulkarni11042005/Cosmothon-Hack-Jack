"""Regression tests for unusual prompt triggers and edge-case bugs."""
from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient

from quasar.backend.app import create_app
from quasar.backend.dates import (
    fix_sky_datetime,
    is_sky_now_query,
    resolve_day,
    target_sky_datetime,
)
from quasar.backend.llm_client import LLMClient
from quasar.eval.metrics import (
    extract_bool,
    extract_choice_letters,
    verify_claims_against_evidence,
)
from quasar.rag.gate import is_small_talk
from quasar.tools.identify import identify
from quasar.tools.scope_calc import scope_calc


def test_metrics_strip_think_tags_and_normalize_numbers():
    assert extract_choice_letters("<think>\n\n</think>\n\nB", set("ABCD")) == "B"
    assert extract_bool("<think>\n\n</think>\n\nFalse, Mars has two moons.") is False

    evidence = [json.dumps({"magnification": 48.0, "focal_ratio": 6.0})]
    claims = verify_claims_against_evidence("Your telescope gives 48x magnification at f/6 [1].", evidence)
    assert len(claims) == 1
    assert claims[0]["grounded"] is True
    assert claims[0]["badge"] == "verified"


def test_dates_resolve_tomorrow_and_fix_sky_now():
    now = datetime(2026, 12, 11, 20, 0, tzinfo=timezone(timedelta(hours=5, minutes=30)))
    day, phrase = resolve_day("What planets are visible tomorrow night from Pune?", now.date())
    assert day == (now + timedelta(days=1)).date()
    assert phrase == "tomorrow"

    fixed, note = fix_sky_datetime(
        {"lat": 18.52, "lon": 73.86, "datetime": "2026-12-11T21:00:00+05:30"},
        "What planets can I see tomorrow night?",
        now,
    )
    assert fixed["datetime"] == "2026-12-12T21:00:00+05:30"
    assert note is not None


def test_tools_reject_non_finite_and_invalid_bounds():
    nan_res = scope_calc(float("nan"), 1000)
    assert "error" in nan_res
    json.dumps(nan_res, allow_nan=False)

    inf_res = scope_calc(200, float("inf"))
    assert "error" in inf_res

    bad_sensor = scope_calc(200, 1000, sensor_focal_mm=-50)
    assert "error" in bad_sensor

    bad_rad = identify(alt_deg=45, az_deg=180, lat=18.52, lon=73.86, radius_deg=-5)
    assert "error" in bad_rad


def test_small_talk_gate_handles_punctuation_and_combined_greetings():
    assert is_small_talk("Ok, thank you!") is True
    assert is_small_talk("Hey, how are you?") is True
    assert is_small_talk("...") is True
    assert is_small_talk("Hi! What planets are visible tonight?") is False
    assert is_small_talk("Thanks, tell me about Saturn's rings") is False


@pytest.mark.anyio
async def test_stream_turn_preserves_lt_signs_and_strips_split_think_tags():
    chunks = [
        'data: {"choices":[{"delta":{"content":"<"}}]}\n\n',
        'data: {"choices":[{"delta":{"content":"think>\\n\\n</think>\\n\\nStars with mag <"}}]}\n\n',
        'data: {"choices":[{"delta":{"content":" 3.5 are bright."}}]}\n\n',
        "data: [DONE]\n\n",
    ]

    class _FakeResp:
        is_success = True

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return False

        async def aiter_lines(self):
            for c in chunks:
                for line in c.splitlines():
                    yield line

    class _FakeClient:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return False

        def stream(self, *args, **kwargs):
            return _FakeResp()

    client = LLMClient(base_url="http://127.0.0.1:9999/v1")
    with patch("quasar.backend.llm_client.httpx.AsyncClient", return_value=_FakeClient()):
        tokens = [
            ev["text"]
            async for ev in client.stream_turn([{"role": "user", "content": "test"}], use_tools=False)
            if ev["type"] == "token"
        ]
    assert "".join(tokens) == "Stars with mag < 3.5 are bright."


def test_backend_history_keeps_evidence_when_system_message_included(tmp_path: Path):
    class _EchoLLM:
        model = "mock"

        async def is_reachable(self) -> bool:
            return True

        async def stream_turn(self, messages, **kwargs):
            yield {"type": "token", "text": "Saturn has prominent icy rings."}

    app = create_app(rag_dir=tmp_path / "empty_rag", llm_client=_EchoLLM(), chat_db_path=tmp_path / "chats.db")
    c = TestClient(app)

    r1 = c.post("/api/chat", json={"messages": [{"role": "user", "content": "Tell me about Saturn"}], "chat_id": "new"})
    assert r1.status_code == 200
    chat_id = None
    for line in r1.text.splitlines():
        if line.startswith("data: ") and '"chat_id"' in line:
            chat_id = json.loads(line[6:])["chat_id"]
    assert chat_id

    c.patch(
        f"/api/chats/{chat_id}",
        json={
            "messages": [
                {"role": "user", "content": "Tell me about Saturn"},
                {"role": "assistant", "content": "Saturn has rings.", "claims": [{"text": "Saturn has rings.", "badge": "verified", "grounded": True}]},
            ]
        },
    )

    r2 = c.post(
        "/api/chat",
        json={
            "chat_id": chat_id,
            "messages": [
                {"role": "system", "content": "ignored client system"},
                {"role": "user", "content": "Tell me about Saturn"},
                {"role": "assistant", "content": "Saturn has rings."},
                {"role": "user", "content": "What else?"},
            ],
        },
    )
    assert r2.status_code == 200
    saved = c.get(f"/api/chats/{chat_id}").json()
    assert saved["messages"][1]["claims"][0]["badge"] == "verified"


def test_live_sky_date_query_drops_stale_rag_and_runs_sky_now(tmp_path: Path):
    now = datetime(2026, 12, 16, 18, 35, tzinfo=timezone(timedelta(hours=5, minutes=30)))
    assert is_sky_now_query("what planets are visible tomorrow?", now.date()) is True
    assert is_sky_now_query("Which stars are up tonight?", now.date()) is True
    assert is_sky_now_query("what will be tomorrow's star alignment?", now.date()) is False
    assert is_sky_now_query("Why is Mars red?", now.date()) is False
    assert is_sky_now_query("What was the January 20 planetary alignment in 2025?", now.date()) is False
    assert is_sky_now_query("Any aurora forecast tonight?", now.date()) is False
    assert target_sky_datetime("what planets are visible tomorrow?", now) == "2026-12-17T21:00:00+05:30"

    class _StaleNewsRetriever:
        n_chunks = 1
        mode = "hybrid"

        def retrieve(self, q, k=3):
            return [{
                "source": "orbit",
                "title": "Planetary Alignment",
                "text": "Tomorrow, January 20, Mercury, Venus, Mars, Jupiter, and Saturn will line up.",
                "score": 0.86,
            }]

    class _MissedProbeLLM:
        model = "quasar-2b-mock"

        def __init__(self):
            self.seen_final_msgs = []

        async def is_reachable(self) -> bool:
            return True

        async def probe_tool(self, messages, *, temperature=0.2):
            return None  # simulates 2B failing to emit <tool_call> on unusual phrasing

        async def stream_turn(self, messages, *, use_tools=True, send_schemas=True, temperature=0.25, max_tokens=700):
            self.seen_final_msgs.append(messages)
            yield {"type": "token", "text": "Tomorrow evening from Pune, Saturn and Jupiter are visible."}

        async def complete_with_tools(self, messages, *, use_tools=True, temperature=0.2, max_tokens=512):
            self.seen_final_msgs.append(messages)
            return {"content": "On December 17, 2026, no major alignment is active [1].", "tool_calls": []}

    class _FakeWeb:
        is_configured = True

        def __init__(self):
            self.queries: list[str] = []

        async def search(self, query: str, *, max_results: int = 3):
            self.queries.append(query)
            return [{
                "chunk_id": "tavily:0",
                "source": "web",
                "domain": "timeanddate.com",
                "title": "December 2026 Night Sky",
                "url": "https://www.timeanddate.com/astronomy/night/",
                "text": "On December 17, 2026, Jupiter and Saturn appear in the evening sky.",
                "score": 0.92,
                "retrieval": "tavily",
            }]

    llm = _MissedProbeLLM()
    web = _FakeWeb()
    app = create_app(rag_dir=tmp_path / "empty_rag", llm_client=llm, web_client=web, chat_db_path=tmp_path / "chats.db")
    app.state.retriever = _StaleNewsRetriever()
    c = TestClient(app)

    # 1. Sky visibility question ("what planets are visible tomorrow?") -> drops stale RAG, runs sky_now
    with c.stream(
        "POST",
        "/api/chat",
        json={
            "messages": [{"role": "user", "content": "what planets are visible tomorrow?"}],
            "location": {"lat": 18.5204, "lon": 73.8567, "name": "Pune"},
            "local_time": "2026-12-16T18:35:00+05:30",
            "use_rag": True,
            "use_tools": True,
            "use_web": False,
        },
    ) as resp:
        assert resp.status_code == 200
        body = resp.read().decode("utf-8")

    done_line = [line for line in body.splitlines() if line.startswith("data: ")][-1]
    done = json.loads(done_line[6:])
    assert done["sources"] == []  # stale Jan 20 passage dropped
    assert web.queries == []
    assert len(done["tool_calls"]) == 1
    assert done["tool_calls"][0]["tool"] == "sky_now"
    assert done["tool_calls"][0]["args"]["datetime"] == "2026-12-17T21:00:00+05:30"
    sys_msg = llm.seen_final_msgs[-1][0]["content"]
    assert "Tomorrow, January 20" not in sys_msg
    assert "(tool: sky_now)" in sys_msg

    # 2. Sky event question with explicit user web click (use_web=True) -> calls Tavily with explicit date & skips stale RAG
    with c.stream(
        "POST",
        "/api/chat",
        json={
            "messages": [{"role": "user", "content": "what will be tomorrow's star alignment?"}],
            "location": {"lat": 18.5204, "lon": 73.8567, "name": "Pune"},
            "local_time": "2026-12-16T18:35:00+05:30",
            "use_rag": False,
            "use_tools": False,
            "use_web": True,
        },
    ) as resp2:
        assert resp2.status_code == 200
        body2 = resp2.read().decode("utf-8")

    done2 = json.loads([line for line in body2.splitlines() if line.startswith("data: ")][-1][6:])
    assert web.queries == ["what will be tomorrow's star alignment? astronomy December 17, 2026"]
    assert [s["source"] for s in done2["sources"]] == ["web"]
    assert "Tomorrow, January 20" not in llm.seen_final_msgs[-1][0]["content"]


