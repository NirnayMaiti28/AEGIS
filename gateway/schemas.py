"""OpenAI-compatible request/response schemas."""
from __future__ import annotations
from typing import Literal, Optional
from pydantic import BaseModel, Field, field_validator

class Message(BaseModel):
    role: Literal["system", "user", "assistant"]
    content: str = Field(min_length=1, max_length=32768)

class ChatCompletionRequest(BaseModel):
    model: str = Field(min_length=1, max_length=128)
    messages: list[Message] = Field(min_length=1, max_length=64)
    temperature: float = Field(default=0.7, ge=0.0, le=2.0)
    max_tokens: int = Field(default=256, ge=1, le=4096)
    stream: bool = False
    priority: int = Field(default=0, ge=0, le=10)
    latency_slo_ms: float = Field(default=2000.0, ge=50.0, le=60000.0)
    request_id: Optional[str] = Field(default=None, max_length=64)

    @field_validator("messages")
    @classmethod
    def has_user_content(cls, v):
        if not any(m.content.strip() for m in v):
            raise ValueError("messages must contain non-empty content")
        return v
