"""Pydantic request and response models matching CONTRACTS.md."""
from __future__ import annotations

from typing import Literal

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
