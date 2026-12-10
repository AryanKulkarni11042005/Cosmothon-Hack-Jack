"""Async OpenAI-compatible client for llama-server (--jinja --reasoning off)."""
from __future__ import annotations

import json
from collections.abc import AsyncIterator
from typing import Any

import httpx

from ..config import LLM_API_KEY, LLM_BASE_URL, MODEL_NAME
from ..tools import TOOL_SCHEMAS, parse_xml_tool_calls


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
            resp.raise_for_status()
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
        payload = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "stream": True,
        }
        async with (
            httpx.AsyncClient(timeout=120.0) as client,
            client.stream(
                "POST", f"{self.base_url}/chat/completions", headers=self._headers(), json=payload
            ) as resp,
        ):
                resp.raise_for_status()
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
