"""Async OpenAI-compatible client for llama-server (--jinja --reasoning off)."""
from __future__ import annotations

import json
import re
from collections.abc import AsyncIterator
from typing import Any

import httpx

from ..config import LLM_API_KEY, LLM_BASE_URL, MODEL_NAME
from ..contract import TOOLS_V1
from ..tools import parse_xml_tool_calls

# The model sees exactly the tool definitions it was fine-tuned with (contracts/tools_v1.json, checksum-checked).
# quasar.tools.TOOL_SCHEMAS (richer: barlow, radius_deg, planets in catalog...) stays for the direct /api/tools
# endpoints; offering it to the model made it call catalog for planets and invent scope_calc arguments.
CHAT_TOOLS = TOOLS_V1


def _raise_for_status_with_detail(resp: httpx.Response, raw_body: bytes) -> None:
    try:
        payload = json.loads(raw_body)
        err = payload.get("error") if isinstance(payload, dict) else None
        detail = err.get("message") if isinstance(err, dict) else str(payload)
    except (json.JSONDecodeError, TypeError, AttributeError):
        detail = raw_body.decode("utf-8", errors="replace").strip()
    if detail:
        raise RuntimeError(f"llama-server {resp.status_code}: {detail}")
    resp.raise_for_status()


class LLMClient:
    def __init__(self, base_url: str = LLM_BASE_URL, api_key: str = LLM_API_KEY, model: str = MODEL_NAME):
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.model = model

    def _headers(self) -> dict[str, str]:
        return {"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"}

    async def is_reachable(self) -> bool:
        try:
            async with httpx.AsyncClient(timeout=2.5) as client:
                r = await client.get(f"{self.base_url}/models", headers=self._headers())
                return r.status_code < 500
        except httpx.HTTPError:
            return False

    async def complete_with_tools(
        self,
        messages: list[dict[str, Any]],
        *,
        use_tools: bool = True,
        temperature: float = 0.2,
        max_tokens: int = 512,
    ) -> dict[str, Any]:
        """Run a non-streaming turn to inspect tool calls (supports OpenAI JSON and Qwen XML tool calls)."""
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "stream": False,
        }
        if use_tools:
            payload["tools"] = CHAT_TOOLS
            payload["tool_choice"] = "auto"

        async with httpx.AsyncClient(timeout=90.0) as client:
            resp = await client.post(f"{self.base_url}/chat/completions", headers=self._headers(), json=payload)
            if not resp.is_success:
                _raise_for_status_with_detail(resp, resp.content)
            data = resp.json()

        msg = data["choices"][0]["message"]
        content = (msg.get("content") or "").strip()
        calls: list[dict[str, Any]] = []

        for tc in msg.get("tool_calls") or []:
            fn = tc.get("function") or {}
            args = fn.get("arguments") or {}
            if isinstance(args, str):
                try:
                    args = json.loads(args)
                except json.JSONDecodeError:
                    args = {}
            calls.append({"id": tc.get("id"), "name": fn.get("name"), "arguments": args})

        if not calls and "<tool_call>" in content:
            for idx, xc in enumerate(parse_xml_tool_calls(content)):
                calls.append({"id": f"xml_{idx}", "name": xc["name"], "arguments": xc["arguments"]})

        return {"content": content, "tool_calls": calls, "raw_message": msg}

    async def probe_tool(self, messages: list[dict[str, Any]], *, temperature: float = 0.2) -> str | None:
        """Generate the first few tokens with the tools offered. Returns the tool the model starts to call ("" if it
        starts a call whose name is cut off), or None if it starts a plain answer.

        Used to route a turn (idea from aryan-branch's app): in sft_v1, tool-call examples never have a # Context block
        and context examples never call a tool, so with passages attached the model answers from them instead of
        calling sky_now. Probing without passages shows which kind of turn the model wants."""
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": 24,  # enough for optional "<think>\n\n</think>\n\n<tool_call>\n<function=scope_calc>"
            "stream": False,
            "tools": CHAT_TOOLS,
            "tool_choice": "auto",
        }
        async with httpx.AsyncClient(timeout=60.0) as client:
            resp = await client.post(f"{self.base_url}/chat/completions", headers=self._headers(), json=payload)
            if not resp.is_success:
                _raise_for_status_with_detail(resp, resp.content)
            msg = resp.json()["choices"][0]["message"]
        if msg.get("tool_calls"):
            return (msg["tool_calls"][0].get("function") or {}).get("name") or ""
        content = re.sub(r"^\s*<think>.*?</think>\s*", "", msg.get("content") or "", flags=re.DOTALL).lstrip()
        if content.startswith("<tool_call>"):
            m = re.search(r"<function=([\w_]+)", content)
            return m.group(1) if m else ""
        return None

    async def stream_chat(
        self,
        messages: list[dict[str, Any]],
        *,
        temperature: float = 0.3,
        max_tokens: int = 700,
    ) -> AsyncIterator[str]:
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "stream": True,
        }
        if any(m.get("role") == "tool" for m in messages):
            payload["tools"] = CHAT_TOOLS
            payload["tool_choice"] = "none"
        async with (
            httpx.AsyncClient(timeout=120.0) as client,
            client.stream(
                "POST", f"{self.base_url}/chat/completions", headers=self._headers(), json=payload
            ) as resp,
        ):
                if not resp.is_success:
                    _raise_for_status_with_detail(resp, await resp.aread())
                async for line in resp.aiter_lines():
                    if not line.startswith("data: "):
                        continue
                    data_str = line[6:].strip()
                    if data_str == "[DONE]":
                        break
                    chunk = json.loads(data_str)
                    delta = chunk["choices"][0]["delta"].get("content") or ""
                    if delta:
                        yield delta

    async def stream_turn(
        self,
        messages: list[dict[str, Any]],
        *,
        use_tools: bool = True,
        tool_choice: str = "auto",
        temperature: float = 0.25,
        max_tokens: int = 700,
        send_schemas: bool = True,
    ) -> AsyncIterator[dict[str, Any]]:
        """Stream tokens immediately when answering, or yield accumulated tool calls when finished.

        send_schemas=False (with use_tools=False) leaves the tool list out entirely. Qwen3.5-2B ignores
        tool_choice="none" and keeps calling tools when the list is present (0/6 final answers in a test);
        without it, it answers from the tool results (5/6)."""
        has_tool_history = any(m.get("role") == "tool" for m in messages)
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "stream": True,
        }
        if use_tools:
            payload["tools"] = CHAT_TOOLS
            payload["tool_choice"] = tool_choice
        elif has_tool_history and send_schemas:
            payload["tools"] = CHAT_TOOLS
            payload["tool_choice"] = "none"

        tool_calls_by_idx: dict[int, dict[str, Any]] = {}
        content_parts: list[str] = []
        xml_buf = ""
        suppress_tag: str | None = None

        async with (
            httpx.AsyncClient(timeout=120.0) as client,
            client.stream(
                "POST", f"{self.base_url}/chat/completions", headers=self._headers(), json=payload
            ) as resp,
        ):
            if not resp.is_success:
                _raise_for_status_with_detail(resp, await resp.aread())
            async for line in resp.aiter_lines():
                if not line.startswith("data: "):
                    continue
                data_str = line[6:].strip()
                if data_str == "[DONE]":
                    break
                chunk = json.loads(data_str)
                delta = chunk["choices"][0]["delta"]

                for tc_delta in delta.get("tool_calls") or []:
                    idx = int(tc_delta.get("index", 0))
                    entry = tool_calls_by_idx.setdefault(
                        idx, {"id": tc_delta.get("id") or f"call_{idx}", "name": "", "arguments": ""}
                    )
                    if tc_delta.get("id"):
                        entry["id"] = tc_delta["id"]
                    fn = tc_delta.get("function") or {}
                    if fn.get("name"):
                        entry["name"] += fn["name"]
                    if fn.get("arguments"):
                        entry["arguments"] += fn["arguments"]

                text = delta.get("content") or ""
                if not text:
                    continue
                content_parts.append(text)
                xml_buf += text

                while xml_buf:
                    if suppress_tag is not None:
                        close_tag = "</tool_call>" if suppress_tag == "<tool_call>" else "</think>"
                        end_idx = xml_buf.find(close_tag)
                        if end_idx == -1:
                            break
                        xml_buf = xml_buf[end_idx + len(close_tag) :]
                        if suppress_tag == "<think>":
                            xml_buf = xml_buf.lstrip("\r\n")
                        suppress_tag = None
                        continue

                    lt_idx = xml_buf.find("<")
                    if lt_idx == -1:
                        yield {"type": "token", "text": xml_buf}
                        xml_buf = ""
                        break
                    if lt_idx > 0:
                        yield {"type": "token", "text": xml_buf[:lt_idx]}
                        xml_buf = xml_buf[lt_idx:]

                    if xml_buf.startswith("<tool_call>"):
                        suppress_tag = "<tool_call>"
                    elif xml_buf.startswith("<think>"):
                        suppress_tag = "<think>"
                    elif "<tool_call>".startswith(xml_buf) or "<think>".startswith(xml_buf):
                        break
                    else:
                        yield {"type": "token", "text": xml_buf[:1]}
                        xml_buf = xml_buf[1:]

        if xml_buf and suppress_tag is None:
            yield {"type": "token", "text": xml_buf}

        calls: list[dict[str, Any]] = []
        for idx in sorted(tool_calls_by_idx):
            raw = tool_calls_by_idx[idx]
            try:
                args = json.loads(raw["arguments"]) if raw["arguments"] else {}
            except json.JSONDecodeError:
                args = {}
            calls.append({"id": raw["id"], "name": raw["name"], "arguments": args})

        full_text = "".join(content_parts).strip()
        if not calls and "<tool_call>" in full_text:
            for idx, xc in enumerate(parse_xml_tool_calls(full_text)):
                calls.append({"id": f"xml_{idx}", "name": xc["name"], "arguments": xc["arguments"]})

        if calls:
            yield {"type": "tool_calls", "calls": calls, "content": full_text}
