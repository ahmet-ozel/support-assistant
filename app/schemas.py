from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, Field


class AuthUser(BaseModel):
    uid: str
    email: str | None = None
    name: str | None = None


class QuotaStatus(BaseModel):
    daily_limit: int
    daily_used: int
    daily_remaining: int
    trial_session_limit: int
    trial_sessions_used: int
    trial_sessions_remaining: int


class MeResponse(BaseModel):
    uid: str
    email: str | None
    name: str | None
    setup_complete: bool
    quota: QuotaStatus


class UserConfigRequest(BaseModel):
    qdrant_url: str = Field(min_length=1)
    qdrant_api_key: str = Field(min_length=1)
    qdrant_collection: str = Field(min_length=1)
    embedding_model: str = Field(min_length=1)
    postgres_connection_string: str | None = None
    approved_persona_prompt: str = Field(min_length=1)


class UserConfigResponse(BaseModel):
    qdrant_url: str | None = None
    qdrant_collection: str | None = None
    embedding_model: str | None = None
    has_qdrant_api_key: bool = False
    has_postgres_connection_string: bool = False
    approved_persona_prompt: str | None = None
    setup_complete: bool
    validation_warnings: list[str] = []


class PromptRefineRequest(BaseModel):
    persona_prompt: str = Field(min_length=1)


class PromptRefineResponse(BaseModel):
    suggestion: str


class SessionCreateRequest(BaseModel):
    title: str | None = Field(default=None, max_length=120)


class ChatMessage(BaseModel):
    id: str
    role: Literal["user", "assistant"]
    content: str
    created_at: datetime


class SessionResponse(BaseModel):
    id: str
    title: str
    created_at: datetime
    updated_at: datetime
    messages: list[ChatMessage] = []


class MessageRequest(BaseModel):
    message: str = Field(min_length=1)


class MessageResponse(BaseModel):
    session: SessionResponse
    answer: ChatMessage
    quota: QuotaStatus


class IntentResult(BaseModel):
    needs_knowledge_base: bool = False
    needs_customer_data: bool = False
    reason: str = ""


class GraphRunRequest(BaseModel):
    message: str
    history: list[dict[str, Any]]
    user_config: dict[str, Any]
