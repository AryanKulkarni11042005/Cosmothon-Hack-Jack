"""FastAPI server for Quasar: SSE chat with RAG + deterministic tools + Point & Ask."""
from __future__ import annotations

import asyncio
import json
import logging
import re
from collections.abc import AsyncIterator
from datetime import datetime
from pathlib import Path
from typing import Any

import httpx
from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from fastapi.staticfiles import StaticFiles

from ..config import (
    ALLOWED_ORIGINS,
    CHAT_MODELS,
    CHATS_DB_PATH,
    DEFAULT_CHAT_MODEL,
    RAG_DIR,
    RAG_K,
    RAG_MIN_SCORE,
    REPO_ROOT,
)
from ..contract import SYSTEM_PROMPT_V1, passage_tuple, system_message
from ..eval.metrics import verify_claims_against_evidence
from ..rag.gate import is_small_talk, relevant_passages
from ..rag.retriever import Retriever
from ..rag.web import TavilyClient, build_web_query, is_abstention
from ..tools import catalog, execute_tool, identify
from .chat_store import ChatStore
from .dates import fix_sky_datetime, is_sky_now_query, resolve_day, target_sky_datetime
from .llm_client import LLMClient
from .schemas import (
    ChatPatchRequest,
    ChatRequest,
    ChatSaveRequest,
    HealthResponse,
    IdentifyRequest,
    ModelStatus,
)

log = logging.getLogger("quasar.backend")
_RAW_TOOL_CALL_RE = re.compile(r"<tool_call>.*?</tool_call>", re.DOTALL)
_RAW_THINK_RE = re.compile(r"<think>.*?</think>\s*", re.DOTALL)

SYSTEM_PROMPT = SYSTEM_PROMPT_V1  # the fixed prompt both models were trained with (quasar/contract.py)


def _local_now(client_time: str | None) -> str:
    """The user's local time as ISO 8601 with UTC offset, as in training ("Current local time: ...").
    The browser sends it; without a valid one, use this machine's local time (never UTC "Z": the model reads
    "tonight at 9 pm" against this line, so a UTC time put sky questions hours off)."""
    if client_time:
        try:
            dt = datetime.fromisoformat(client_time.strip())  # Python 3.11+ accepts a trailing "Z"
            if dt.tzinfo is not None:
                return dt.isoformat(timespec="seconds")
        except ValueError:
            log.warning("Ignoring invalid local_time %r", client_time)
    return datetime.now().astimezone().isoformat(timespec="seconds")


def _location_tuple(loc: Any) -> tuple[str, float, float] | None:
    """(name, lat, lon) for the "User location: <name>, <lat>, <lon>" line; commas would break the line format."""
    if loc is None:
        return None
    name = " ".join(re.sub(r"[,\n]+", " ", getattr(loc, "name", None) or "").split()) or "My location"
    return (name[:60], round(float(loc.lat), 2), round(float(loc.lon), 2))


COMPUTE_TOOLS = {"sky_now", "identify", "scope_calc"}  # tools whose answers passages cannot give
NO_ANSWER_TEXT = "Sorry, I couldn't put an answer together for that. Try asking again, or ask one thing at a time."


def _strip_abstained_turns(messages: list[dict[str, str]]) -> list[dict[str, str]]:
    """Drop earlier (user, abstention) pairs so past 'I'm not sure' replies don't anchor the 2B/0.8B model."""
    if len(messages) <= 1:
        return list(messages)
    cleaned: list[dict[str, str]] = []
    for msg in messages[:-1]:
        if msg.get("role") == "assistant" and is_abstention(msg.get("content") or ""):
            while cleaned and cleaned[-1].get("role") == "user":
                cleaned.pop()
            continue
        cleaned.append(msg)
    cleaned.append(messages[-1])
    return cleaned


def _clean_args(args: Any) -> dict[str, Any]:
    """Drop empty optional arguments: the model sometimes sends datetime="None", which made a second identical
    sky_now call look new to the duplicate check (and the tools treat a missing value as 'now' anyway)."""
    if not isinstance(args, dict):
        return {}
    return {k: v for k, v in args.items() if not (v is None or (isinstance(v, str) and v.strip().lower() in ("", "none", "null")))}


def _final_answer_messages(base: list[dict[str, Any]], sources: list[dict], tool_results: list[dict]) -> list[dict]:
    """System prompt + conversation, with each tool result appended as one more # Context passage (numbered after
    the RAG passages) instead of tool-call turns. No tool history means the model answers instead of calling tools."""
    system = dict(base[0])
    tool_lines = [
        f"[{len(sources) + i}] (tool: {tr['tool']}) {json.dumps(tr['result'], ensure_ascii=False, separators=(',', ':'))}"
        for i, tr in enumerate(tool_results, 1)
    ]
    if tool_lines:  # same "[n] (source: title) text" lines as the contract's context block
        joined = "\n".join(tool_lines)
        system["content"] += ("\n" + joined) if sources else ("\n\n# Context\n" + joined)
    return [system, *base[1:]]


def format_context_passages(sources: list[dict]) -> str:
    if not sources:
        return ""
    lines = []
    for idx, s in enumerate(sources, 1):
        label = f"{s.get('source', 'corpus')}: {s.get('title') or s.get('chunk_id', idx)}"
        lines.append(f"[{idx}] ({label}) {s['text']}")
    return "\n\n# Context\n" + "\n\n".join(lines)


def _session_id(request: Request) -> str:
    return request.headers.get("X-Session-ID", "").strip()[:64] or "default"


def _sse(event: str, data: dict[str, Any]) -> str:
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


def _load_optional_retriever(rag_dir: Path = RAG_DIR) -> Retriever | None:
    if (rag_dir / "index.faiss").exists() and (rag_dir / "chunks.offsets.npy").exists():
        try:
            return Retriever(rag_dir)
        except (OSError, RuntimeError, ValueError, json.JSONDecodeError) as exc:
            log.warning("Failed to load RAG index from %s: %s", rag_dir, exc)
    return None


def _offline_fallback_answer(question: str, sources: list[dict], tool_results: list[dict]) -> str:
    """Deterministic fallback answer when llama-server is not running locally."""
    parts = []
    if tool_results:
        for tr in tool_results:
            parts.append(f"Tool `{tr['tool']}` returned:\n```json\n{json.dumps(tr['result'], indent=2)}\n```")
    if sources:
        top = sources[0]
        excerpt = " ".join(top["text"].split())[:360]
        parts.append(f"From **{top.get('title') or top['source']}** ({top['source']}): {excerpt}...")
    if not parts:
        parts.append(
            "The local `llama-server` LLM is not connected yet and no RAG index is loaded. "
            "Start `llama-server` on QUASAR_LLM_URL or build `data/rag/index.faiss` to enable full answers."
        )
    return "\n\n".join(parts)


def create_app(
    *,
    rag_dir: Path = RAG_DIR,
    llm_client: LLMClient | None = None,
    llm_clients: dict[str, LLMClient] | None = None,
    web_client: TavilyClient | None = None,
    chat_db_path: Path = CHATS_DB_PATH,
) -> FastAPI:
    app = FastAPI(title="Quasar Astronomy API", version="0.1.0")
    allow_all = "*" in ALLOWED_ORIGINS
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"] if allow_all else ALLOWED_ORIGINS,
        allow_credentials=not allow_all,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    app.state.retriever = _load_optional_retriever(rag_dir)
    # One client per chat model (each model runs in its own llama-server). A single llm_client (tests) becomes the
    # default model.
    if llm_clients is not None:
        clients = dict(llm_clients)
    elif llm_client is not None:
        clients = {DEFAULT_CHAT_MODEL: llm_client}
    else:
        clients = {mid: LLMClient(base_url=cfg["url"], model=cfg["model"]) for mid, cfg in CHAT_MODELS.items()}
    app.state.llms = clients
    app.state.default_model = DEFAULT_CHAT_MODEL if DEFAULT_CHAT_MODEL in clients else next(iter(clients))
    app.state.llm = clients[app.state.default_model]
    app.state.web_client = web_client if web_client is not None else TavilyClient()
    app.state.chat_store = ChatStore(chat_db_path)

    @app.get("/api/health", response_model=HealthResponse)
    async def health() -> HealthResponse:
        ret: Retriever | None = app.state.retriever
        ids = list(app.state.llms)
        reach = await asyncio.gather(*(app.state.llms[i].is_reachable() for i in ids))
        models = [
            ModelStatus(
                id=i,
                label=CHAT_MODELS.get(i, {}).get("label", i),
                description=CHAT_MODELS.get(i, {}).get("description", ""),
                reachable=ok,
            )
            for i, ok in zip(ids, reach)
        ]
        default_ok = dict(zip(ids, reach))[app.state.default_model]
        return HealthResponse(
            status="ok",
            model=app.state.llm.model,
            rag_chunks=ret.n_chunks if ret else 0,
            llm_reachable=default_ok,
            web_available=app.state.web_client.is_configured,
            retrieval=getattr(ret, "mode", "dense") if ret else "off",
            default_model=app.state.default_model,
            models=models,
        )

    @app.get("/api/chats")
    async def list_chats(request: Request, q: str | None = None) -> dict[str, Any]:
        sid = _session_id(request)
        items = await asyncio.to_thread(app.state.chat_store.list_chats, query=q, session_id=sid)
        return {"chats": items}

    @app.get("/api/chats/{chat_id}")
    async def get_chat(chat_id: str, request: Request) -> dict[str, Any]:
        sid = _session_id(request)
        chat = await asyncio.to_thread(app.state.chat_store.get_chat, chat_id, session_id=sid)
        if chat is None:
            raise HTTPException(status_code=404, detail="Chat not found")
        return chat

    @app.post("/api/chats")
    async def save_chat(req: ChatSaveRequest, request: Request) -> dict[str, Any]:
        sid = _session_id(request)
        msgs = [m.model_dump() for m in req.messages]
        return await asyncio.to_thread(
            app.state.chat_store.save_chat,
            chat_id=req.id,
            session_id=sid,
            title=req.title,
            messages=msgs,
            pinned=req.pinned,
        )

    @app.patch("/api/chats/{chat_id}")
    async def patch_chat(chat_id: str, req: ChatPatchRequest, request: Request) -> dict[str, Any]:
        sid = _session_id(request)
        msgs = [m.model_dump() for m in req.messages] if req.messages is not None else None
        updated = await asyncio.to_thread(
            app.state.chat_store.update_chat,
            chat_id,
            session_id=sid,
            title=req.title,
            pinned=req.pinned,
            messages=msgs,
        )
        if updated is None:
            raise HTTPException(status_code=404, detail="Chat not found")
        return updated

    @app.delete("/api/chats/{chat_id}")
    async def delete_chat(chat_id: str, request: Request) -> dict[str, Any]:
        sid = _session_id(request)
        deleted = await asyncio.to_thread(app.state.chat_store.delete_chat, chat_id, session_id=sid)
        if not deleted:
            raise HTTPException(status_code=404, detail="Chat not found")
        return {"deleted": True, "id": chat_id}

    @app.post("/api/tools/{tool_name}")
    async def run_tool_direct(tool_name: str, payload: dict[str, Any]) -> dict[str, Any]:
        return await asyncio.to_thread(execute_tool, tool_name, payload)

    @app.post("/api/identify")
    async def point_and_ask(req: IdentifyRequest) -> dict[str, Any]:
        ident = await asyncio.to_thread(
            identify,
            alt_deg=req.alt_deg,
            az_deg=req.az_deg,
            lat=req.lat,
            lon=req.lon,
            datetime=req.datetime,
            radius_deg=req.radius_deg,
        )
        if "error" in ident:
            return {"identification": ident, "explanation": ident["error"], "sources": []}

        best = ident.get("best_match")
        sources: list[dict] = []
        cat_info: dict | None = None
        if best:
            raw_name = best["name"].split(" (")[0]
            cat_info = await asyncio.to_thread(catalog, raw_name)
            ret: Retriever | None = app.state.retriever
            if ret is not None:
                raw_sources = await asyncio.to_thread(ret.retrieve, raw_name, 2)
                sources = relevant_passages(raw_sources)

        if not req.explain or not best:
            msg = (
                f"No bright star, planet, Moon, or Messier object found within {req.radius_deg}° of "
                f"alt {req.alt_deg:.1f}°, az {req.az_deg:.1f}°."
                if not best
                else f"Nearest match: {best['name']} ({best['angular_separation_deg']}° away)."
            )
            return {"identification": ident, "catalog": cat_info, "explanation": msg, "sources": sources}

        explanation = None
        ident_llm = None
        for cand in (app.state.llm, *app.state.llms.values()):
            if await cand.is_reachable():
                ident_llm = cand
                break
        if ident_llm is not None:
            try:
                ctx_text = format_context_passages(sources[:2])
                prompt = (
                    f"The user pointed their phone at alt {req.alt_deg:.1f}°, az {req.az_deg:.1f}° "
                    f"({ident['pointing']['direction']}). Best match:\n{json.dumps(best)}\n"
                    f"Catalog details:\n{json.dumps(cat_info)}\n"
                    "\nGive a warm, beginner-friendly 2-3 sentence explanation of what this object is and what to notice."
                )
                res = await ident_llm.complete_with_tools(
                    [{"role": "system", "content": SYSTEM_PROMPT + ctx_text}, {"role": "user", "content": prompt}],
                    use_tools=False,
                    max_tokens=220,
                )
                explanation = _RAW_THINK_RE.sub("", res["content"] or "").strip() or None
            except httpx.HTTPError:
                explanation = None

        if not explanation:
            mag_str = f"magnitude {best['magnitude']}" if best.get("magnitude") is not None else "naked-eye planet"
            con_str = f" in {best['constellation']}" if best.get("constellation") else ""
            explanation = (
                f"You're pointing near **{best['name']}** ({best['kind']}{con_str}, {mag_str}), "
                f"located {best['angular_separation_deg']}° from your aim at altitude {best['alt_deg']}°, "
                f"azimuth {best['az_deg']}°."
            )

        return {"identification": ident, "catalog": cat_info, "explanation": explanation, "sources": sources}

    @app.post("/api/chat")
    async def chat_stream(req: ChatRequest, request: Request) -> StreamingResponse:
        sid = _session_id(request)

        async def event_gen() -> AsyncIterator[str]:
            ret: Retriever | None = app.state.retriever
            if req.model and req.model not in app.state.llms:
                yield _sse("error", {"message": f"Unknown model {req.model!r}; available: {', '.join(app.state.llms)}"})
                return
            llm: LLMClient = app.state.llms.get(req.model or app.state.default_model, app.state.llm)
            user_query = next((m.content for m in reversed(req.messages) if m.role == "user"), "")
            sources: list[dict] = []
            tool_results: list[dict] = []
            evidence_texts: list[str] = []

            try:
                small_talk = is_small_talk(user_query)
                now_iso = _local_now(req.local_time)
                now_dt = datetime.fromisoformat(now_iso)
                location = _location_tuple(req.location)
                conversation = [{"role": m.role, "content": m.content} for m in req.messages if m.role != "system"]
                llm_conversation = _strip_abstained_turns(conversation)
                llm_ok = await llm.is_reachable()

                explicit_web = bool(req.use_web and app.state.web_client.is_configured and not small_talk and user_query.strip())
                use_tools = req.use_tools and not small_talk and not explicit_web
                retrieved = req.use_rag and ret is not None and bool(user_query.strip()) and not small_talk and not explicit_web
                if retrieved:
                    yield _sse("status", {"stage": "retrieving", "detail": "Searching astronomy corpus..."})
                    hits = await asyncio.to_thread(ret.retrieve, user_query, RAG_K)
                    sources = relevant_passages(hits)  # weak matches would only mislead the model
                    if hits and not sources:
                        log.info("RAG gate: best score %.3f < %.2f, no passages for %r",
                                 max(h["score"] for h in hits), RAG_MIN_SCORE, user_query[:80])

                # Tool or passages? sft_v1 never mixes them, so with passages attached the model skips sky_now for
                # "which planets tonight". Probe the first tokens without passages: if the model starts a computing
                # tool (sky_now / identify / scope_calc), run a tool turn without passages. A catalog call keeps the
                # passages: the 2B also probes catalog for "what is a nebula" or planets, which the passages answer.
                probed_tool: str | None = None
                if llm_ok and use_tools and hasattr(llm, "probe_tool") and sources:
                    probe_msgs = [{"role": "system", "content": system_message(now_iso, location)}, *llm_conversation]
                    try:
                        probed_tool = await llm.probe_tool(probe_msgs)
                        if sources and probed_tool in COMPUTE_TOOLS:
                            log.info("Routing: %s turn, passages dropped for %r", probed_tool, user_query[:80])
                            sources = []
                    except (httpx.HTTPError, RuntimeError, KeyError, ValueError) as exc:
                        log.warning("Routing probe failed (%s): keeping the passages", exc)

                # Guard against stale dated RAG articles (e.g., "Tomorrow, January 20...") hijacking live sky-date
                # queries like "what planets are visible tomorrow?" when the 24-tok probe missed sky_now.
                force_sky_now = use_tools and is_sky_now_query(user_query, now_dt.date())
                if force_sky_now and sources:
                    log.info(
                        "Routing: live sky date detected, dropping %d stale RAG passages for %r",
                        len(sources),
                        user_query[:80],
                    )
                    sources = []

                # Explicit web search via Tavily: runs ONLY when requested (after an abstention prompt).
                if explicit_web:
                    yield _sse("status", {"stage": "web_search", "detail": "Searching live web..."})
                    day_match = resolve_day(user_query, now_dt.date())
                    target_day = day_match[0] if day_match else None
                    web_query = build_web_query(user_query, target_day)
                    sources = await app.state.web_client.search(web_query, max_results=RAG_K)

                if sources or retrieved or explicit_web:
                    evidence_texts.extend(s["text"] for s in sources)
                    yield _sse("sources", {"sources": sources})

                # If the model probe didn't select sky_now on a live sky-date query (and location is known),
                # run sky_now deterministically for the resolved date so the model answers from real Skyfield data.
                pre_ran_sky = False
                if force_sky_now and location is not None and (not llm_ok or (hasattr(llm, "probe_tool") and probed_tool != "sky_now")):
                    sky_args = {
                        "lat": location[1],
                        "lon": location[2],
                        "datetime": target_sky_datetime(user_query, now_dt),
                    }
                    t_res = await asyncio.to_thread(execute_tool, "sky_now", sky_args)
                    rec = {"tool": "sky_now", "args": sky_args, "result": t_res}
                    tool_results.append(rec)
                    evidence_texts.append(json.dumps(t_res, ensure_ascii=False))
                    yield _sse("tool_result", rec)
                    pre_ran_sky = True

                sys_content = system_message(now_iso, location, [passage_tuple(s) for s in sources] or None)
                llm_messages: list[dict[str, Any]] = [{"role": "system", "content": sys_content}, *llm_conversation]
                n_conv = len(llm_messages) - 1  # conversation turns, before any tool rounds are appended

                answer_chunks: list[str] = []

                has_web_sources = any(s.get("retrieval") == "tavily" for s in sources)
                turn_use_tools = use_tools and not has_web_sources
                if llm_ok:
                    if hasattr(llm, "stream_turn"):
                        seen_calls: set[tuple[str, str]] = set()
                        rounds = 0 if pre_ran_sky else (3 if turn_use_tools else 1)
                        yield _sse("status", {"stage": "generating", "detail": "Thinking..."})
                        for _ in range(rounds):
                            round_calls: list[dict[str, Any]] = []
                            async for ev in llm.stream_turn(llm_messages, use_tools=turn_use_tools):
                                if ev["type"] == "token":
                                    answer_chunks.append(ev["text"])
                                    yield _sse("token", {"text": ev["text"]})
                                elif ev["type"] == "tool_calls":
                                    round_calls = ev["calls"]
                            if not round_calls:
                                break

                            fresh_tcs: list[dict[str, Any]] = []
                            for tc in round_calls:
                                tc["arguments"] = _clean_args(tc.get("arguments"))
                                if tc["name"] == "sky_now":
                                    tc["arguments"], date_note = fix_sky_datetime(
                                        tc["arguments"], user_query, datetime.fromisoformat(now_iso)
                                    )
                                    if date_note:
                                        log.info("sky_now %s", date_note)
                                key = (tc["name"], json.dumps(tc["arguments"], sort_keys=True))
                                if key in seen_calls:
                                    continue
                                seen_calls.add(key)
                                fresh_tcs.append(tc)

                            if not fresh_tcs:
                                break

                            raw_tcs = [
                                {
                                    "id": tc.get("id") or f"call_{idx}",
                                    "type": "function",
                                    "function": {
                                        "name": tc["name"],
                                        "arguments": json.dumps(tc.get("arguments") or {}, ensure_ascii=False),
                                    },
                                }
                                for idx, tc in enumerate(fresh_tcs)
                            ]
                            llm_messages.append({
                                "role": "assistant",
                                "content": "",
                                "tool_calls": raw_tcs,
                            })
                            for idx, tc in enumerate(fresh_tcs):
                                t_res = await asyncio.to_thread(execute_tool, tc["name"], tc["arguments"])
                                rec = {"tool": tc["name"], "args": tc["arguments"], "result": t_res}
                                tool_results.append(rec)
                                t_json = json.dumps(t_res, ensure_ascii=False)
                                evidence_texts.append(t_json)
                                yield _sse("tool_result", rec)
                                llm_messages.append({
                                    "role": "tool",
                                    "tool_call_id": raw_tcs[idx]["id"],
                                    "name": tc["name"],
                                    "content": t_json,
                                })

                        if not answer_chunks:
                            yield _sse("status", {"stage": "generating", "detail": "Streaming answer..."})
                            # After several tool rounds the model stays in "tool mode": asked for a final answer
                            # (tool_choice="none", or even with no tool list) it keeps emitting tool calls, so the
                            # answer came back empty. A fresh turn where the tool results are extra # Context
                            # passages (the grounded-QA format it was trained on) answered 12/12 in a replay test.
                            final_msgs = _final_answer_messages(llm_messages[: 1 + n_conv], sources, tool_results)
                            async for ev in llm.stream_turn(final_msgs, use_tools=False, send_schemas=False):
                                if ev["type"] == "token":
                                    answer_chunks.append(ev["text"])
                                    yield _sse("token", {"text": ev["text"]})
                    else:
                        if turn_use_tools and not pre_ran_sky:
                            seen_calls: set[tuple[str, str]] = set()
                            for _ in range(3):
                                yield _sse("status", {"stage": "tool_call", "detail": "Checking if astronomy tools are needed..."})
                                turn = await llm.complete_with_tools(llm_messages, use_tools=True)
                                if not turn["tool_calls"]:
                                    clean_text = _RAW_TOOL_CALL_RE.sub("", turn["content"] or "").strip()
                                    if clean_text:
                                        answer_chunks.append(clean_text)
                                        yield _sse("token", {"text": clean_text})
                                    break

                                fresh_tcs = []
                                for tc in turn["tool_calls"]:
                                    tc["arguments"] = _clean_args(tc.get("arguments"))
                                    if tc["name"] == "sky_now":
                                        tc["arguments"], date_note = fix_sky_datetime(
                                            tc["arguments"], user_query, datetime.fromisoformat(now_iso)
                                        )
                                        if date_note:
                                            log.info("sky_now %s", date_note)
                                    key = (tc["name"], json.dumps(tc["arguments"], sort_keys=True))
                                    if key in seen_calls:
                                        continue
                                    seen_calls.add(key)
                                    fresh_tcs.append(tc)

                                if not fresh_tcs:
                                    break

                                raw_tcs = [
                                    {
                                        "id": tc.get("id") or f"call_{idx}",
                                        "type": "function",
                                        "function": {
                                            "name": tc["name"],
                                            "arguments": json.dumps(tc.get("arguments") or {}, ensure_ascii=False),
                                        },
                                    }
                                    for idx, tc in enumerate(fresh_tcs)
                                ]
                                llm_messages.append({
                                    "role": "assistant",
                                    "content": turn["content"] or "",
                                    "tool_calls": raw_tcs,
                                })
                                for idx, tc in enumerate(fresh_tcs):
                                    t_res = await asyncio.to_thread(execute_tool, tc["name"], tc["arguments"])
                                    rec = {"tool": tc["name"], "args": tc["arguments"], "result": t_res}
                                    tool_results.append(rec)
                                    t_json = json.dumps(t_res, ensure_ascii=False)
                                    evidence_texts.append(t_json)
                                    yield _sse("tool_result", rec)
                                    call_id = (
                                        tc.get("id")
                                        or (raw_tcs[idx].get("id") if idx < len(raw_tcs) else None)
                                        or f"call_{idx}"
                                    )
                                    llm_messages.append({
                                        "role": "tool",
                                        "tool_call_id": call_id,
                                        "name": tc["name"],
                                        "content": t_json,
                                    })

                        if not answer_chunks:
                            yield _sse("status", {"stage": "generating", "detail": "Streaming answer..."})
                            stream_msgs = (
                                _final_answer_messages(llm_messages[: 1 + n_conv], sources, tool_results)
                                if pre_ran_sky
                                else llm_messages
                            )
                            async for tok in llm.stream_chat(stream_msgs):
                                answer_chunks.append(tok)
                                yield _sse("token", {"text": tok})
                else:
                    yield _sse("status", {"stage": "generating", "detail": "Running offline fallback (llama-server offline)..."})
                    fallback = _offline_fallback_answer(user_query, sources, tool_results)
                    for word in fallback.split(" "):
                        chunk = word + " "
                        answer_chunks.append(chunk)
                        yield _sse("token", {"text": chunk})
                        await asyncio.sleep(0.005)

                full_answer = _RAW_THINK_RE.sub("", _RAW_TOOL_CALL_RE.sub("", "".join(answer_chunks))).strip()
                if not full_answer:
                    # Was a fixed "I checked the astronomy catalog..." sentence, shown even when no catalog lookup ran.
                    full_answer = NO_ANSWER_TEXT
                    yield _sse("token", {"text": full_answer})
                claims = verify_claims_against_evidence(full_answer, evidence_texts)
                offer_web_search = bool(
                    not req.use_web
                    and app.state.web_client.is_configured
                    and not small_talk
                    and is_abstention(full_answer)
                )
                done_payload: dict[str, Any] = {
                    "answer": full_answer,
                    "sources": sources,
                    "tool_calls": tool_results,
                    "claims": claims,
                    "offer_web_search": offer_web_search,
                }
                if req.chat_id:
                    target_id = None if req.chat_id == "new" else req.chat_id
                    existing = (
                        await asyncio.to_thread(app.state.chat_store.get_chat, target_id, session_id=sid)
                        if target_id
                        else None
                    )
                    prior_msgs = existing["messages"] if existing else []
                    # Keep rich evidence metadata from earlier turns when available.
                    history_msgs: list[dict[str, Any]] = []
                    non_sys_idx = 0
                    for m in req.messages:
                        if m.role == "system":
                            continue
                        prev = (
                            prior_msgs[non_sys_idx]
                            if non_sys_idx < len(prior_msgs) and prior_msgs[non_sys_idx].get("role") == m.role
                            else {}
                        )
                        non_sys_idx += 1
                        rec_msg: dict[str, Any] = {"role": m.role, "content": m.content}
                        if prev.get("sources"):
                            rec_msg["sources"] = prev["sources"]
                        if prev.get("toolCalls"):
                            rec_msg["toolCalls"] = prev["toolCalls"]
                        if prev.get("claims"):
                            rec_msg["claims"] = prev["claims"]
                        history_msgs.append(rec_msg)
                    history_msgs.append({
                        "role": "assistant",
                        "content": full_answer,
                        "sources": sources,
                        "toolCalls": tool_results,
                        "claims": claims,
                    })
                    saved = await asyncio.to_thread(
                        app.state.chat_store.save_chat,
                        chat_id=target_id,
                        session_id=sid,
                        messages=history_msgs,
                    )
                    done_payload["chat_id"] = saved["id"]
                    done_payload["title"] = saved["title"]
                    done_payload["updated_at"] = saved["updated_at"]
                yield _sse("done", done_payload)
            except Exception as exc:
                log.exception("Chat stream error")
                yield _sse("error", {"message": str(exc)})

        return StreamingResponse(event_gen(), media_type="text/event-stream")

    dist_dir = REPO_ROOT / "frontend" / "dist"
    if dist_dir.exists():
        app.mount("/", StaticFiles(directory=str(dist_dir), html=True), name="frontend")

    return app


app = create_app()
