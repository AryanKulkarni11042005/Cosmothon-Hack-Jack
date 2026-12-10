"""Pydantic request and response models matching CONTRACTS.md."""
from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field


class ChatMessage(BaseModel):
    role: Literal["system", "user", "assistant", "tool"]
    content: str
    name: str | None = None


class LocationIn(BaseModel):
    lat: float = Field(..., ge=-90.0, le=90.0)
    lon: float = Field(..., ge=-180.0, le=180.0)


class ChatRequest(BaseModel):
    messages: list[ChatMessage]
    location: LocationIn | None = None
    use_rag: bool = True
    use_tools: bool = True
    chat_id: str | None = None


class StoredChatMessage(BaseModel):
    role: Literal["system", "user", "assistant", "tool"]
    content: str = ""
    name: str | None = None
    sources: list[dict[str, Any]] = Field(default_factory=list)
    toolCalls: list[dict[str, Any]] = Field(default_factory=list)
    claims: list[dict[str, Any]] = Field(default_factory=list)


class ChatSaveRequest(BaseModel):
    id: str | None = None
    title: str | None = None
    pinned: bool | None = None
    messages: list[StoredChatMessage] = Field(default_factory=list)


class ChatPatchRequest(BaseModel):
    title: str | None = None
    pinned: bool | None = None
    messages: list[StoredChatMessage] | None = None


class IdentifyRequest(BaseModel):
    alt_deg: float = Field(..., ge=-90.0, le=90.0)
    az_deg: float
    lat: float = Field(..., ge=-90.0, le=90.0)
    lon: float = Field(..., ge=-180.0, le=180.0)
    datetime: str | None = None
    radius_deg: float = 15.0
    explain: bool = True


class HealthResponse(BaseModel):
    status: str
    model: str
    rag_chunks: int
    llm_reachable: bool
