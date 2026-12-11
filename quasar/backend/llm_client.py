"""Async OpenAI-compatible client for llama-server (--jinja --reasoning off)."""
from __future__ import annotations

import json
from collections.abc import AsyncIterator
from typing import Any

import httpx

from ..config import LLM_API_KEY, LLM_BASE_URL, MODEL_NAME
from ..tools import TOOL_SCHEMAS, parse_xml_tool_calls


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
            payload["tools"] = TOOL_SCHEMAS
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
            payload["tools"] = TOOL_SCHEMAS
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
    ) -> AsyncIterator[dict[str, Any]]:
        """Stream tokens immediately when answering, or yield accumulated tool calls when finished."""
        has_tool_history = any(m.get("role") == "tool" for m in messages)
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "stream": True,
        }
        if use_tools:
            payload["tools"] = TOOL_SCHEMAS
            payload["tool_choice"] = tool_choice
        elif has_tool_history:
            payload["tools"] = TOOL_SCHEMAS
            payload["tool_choice"] = "none"

        tool_calls_by_idx: dict[int, dict[str, Any]] = {}
        content_parts: list[str] = []
        xml_buf = ""
        in_xml_tag = False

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
                if in_xml_tag:
                    xml_buf += text
                    if "</tool_call>" in xml_buf:
                        in_xml_tag = False
                    continue

                if "<" in text:
                    idx = text.find("<")
                    before, after = text[:idx], text[idx:]
                    if before:
                        yield {"type": "token", "text": before}
                    if "<tool_call>".startswith(after) or after.startswith("<tool_call>"):
                        xml_buf = after
                        in_xml_tag = True
                        continue
                yield {"type": "token", "text": text}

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
