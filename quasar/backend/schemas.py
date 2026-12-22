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
    # Place name for the "User location: <name>, <lat>, <lon>" line the models were trained on (CONTRACTS.md v1.1)
    name: str | None = Field(default=None, max_length=80)


class ChatRequest(BaseModel):
    messages: list[ChatMessage]
    location: LocationIn | None = None
    use_rag: bool = True
    use_tools: bool = True
    use_web: bool = False
    chat_id: str | None = None
    # Which chat model answers ("2b" or "0.8b", see quasar.config.CHAT_MODELS); None = the default model
    model: str | None = None
    # The user's local time as ISO 8601 with UTC offset (from the browser); None = this server's local time
    local_time: str | None = None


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


class ModelStatus(BaseModel):
    id: str
    label: str
    description: str
    reachable: bool


class HealthResponse(BaseModel):
    status: str
    model: str
    rag_chunks: int
    llm_reachable: bool
    web_available: bool = False
    retrieval: str = "dense"
    default_model: str = "2b"
    models: list[ModelStatus] = Field(default_factory=list)
