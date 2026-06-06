from functools import lru_cache

from fastapi import APIRouter, Depends, HTTPException, status

from app.config import Settings, get_settings
from app.deps import get_current_user, get_store
from app.schemas import (
    AuthUser,
    MeResponse,
    MessageRequest,
    MessageResponse,
    PromptRefineRequest,
    PromptRefineResponse,
    SessionCreateRequest,
    SessionResponse,
    UserConfigRequest,
    UserConfigResponse,
)
from app.services.chat import ChatService
from app.services.embeddings import OpenRouterEmbedder
from app.services.llm import OpenAIResponsesClient
from app.services.prompt import PromptService
from app.services.qdrant_validation import fetch_qdrant_vector_size
from app.services.quota import require_trial_session_available
from app.services.store import FirestoreStore

router = APIRouter()


@lru_cache
def _chat_service() -> ChatService:
    return ChatService(get_settings())


def get_chat_service() -> ChatService:
    return _chat_service()


def get_prompt_service(settings: Settings = Depends(get_settings)) -> PromptService:
    return PromptService(OpenAIResponsesClient(settings))


@router.get("/health")
async def health() -> dict[str, str]:
    return {"status": "ok"}


@router.get("/me", response_model=MeResponse)
async def me(user: AuthUser = Depends(get_current_user), store: FirestoreStore = Depends(get_store)) -> MeResponse:
    setup_complete = store.setup_complete(user.uid)
    return MeResponse(
        uid=user.uid,
        email=user.email,
        name=user.name,
        setup_complete=setup_complete,
        quota=store.get_quota_status(user.uid),
    )


@router.post("/config", response_model=UserConfigResponse)
async def save_config(
    request: UserConfigRequest,
    user: AuthUser = Depends(get_current_user),
    store: FirestoreStore = Depends(get_store),
    settings: Settings = Depends(get_settings),
) -> UserConfigResponse:
    warnings = await _validate_config_if_possible(request, settings)
    saved = store.save_user_config(user.uid, request.model_dump())
    return redacted_config_response(saved, setup_complete=store.setup_complete(user.uid), warnings=warnings)


@router.post("/config/prompt/refine", response_model=PromptRefineResponse)
async def refine_prompt(
    request: PromptRefineRequest,
    _: AuthUser = Depends(get_current_user),
    prompt_service: PromptService = Depends(get_prompt_service),
) -> PromptRefineResponse:
    suggestion = await prompt_service.refine(request.persona_prompt)
    return PromptRefineResponse(suggestion=suggestion)


@router.post("/sessions", response_model=SessionResponse)
async def create_session(
    request: SessionCreateRequest,
    user: AuthUser = Depends(get_current_user),
    store: FirestoreStore = Depends(get_store),
) -> SessionResponse:
    if not store.setup_complete(user.uid):
        require_trial_session_available(store.get_quota_status(user.uid))
    return store.create_session(user.uid, title=request.title)


@router.get("/sessions", response_model=list[SessionResponse])
async def list_sessions(
    user: AuthUser = Depends(get_current_user),
    store: FirestoreStore = Depends(get_store),
) -> list[SessionResponse]:
    return store.list_sessions(user.uid)


@router.get("/sessions/{session_id}", response_model=SessionResponse)
async def get_session(
    session_id: str,
    user: AuthUser = Depends(get_current_user),
    store: FirestoreStore = Depends(get_store),
) -> SessionResponse:
    session = store.get_session(user.uid, session_id)
    if session is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Session not found")
    return session


@router.post("/sessions/{session_id}/messages", response_model=MessageResponse)
async def send_message(
    session_id: str,
    request: MessageRequest,
    user: AuthUser = Depends(get_current_user),
    store: FirestoreStore = Depends(get_store),
    chat_service: ChatService = Depends(get_chat_service),
) -> MessageResponse:
    return await chat_service.send_message(uid=user.uid, session_id=session_id, message=request.message, store=store)


def redacted_config_response(
    config: dict | None,
    *,
    setup_complete: bool,
    warnings: list[str] | None = None,
) -> UserConfigResponse:
    config = config or {}
    return UserConfigResponse(
        qdrant_url=config.get("qdrant_url"),
        qdrant_collection=config.get("qdrant_collection"),
        embedding_model=config.get("embedding_model"),
        has_qdrant_api_key=bool(config.get("qdrant_api_key")),
        has_postgres_connection_string=bool(config.get("postgres_connection_string")),
        approved_persona_prompt=config.get("approved_persona_prompt"),
        setup_complete=setup_complete,
        validation_warnings=warnings or [],
    )


async def _validate_config_if_possible(request: UserConfigRequest, settings: Settings) -> list[str]:
    warnings: list[str] = []
    qdrant_size: int | None = None
    embedding_size: int | None = None

    try:
        qdrant_size = await fetch_qdrant_vector_size(
            request.qdrant_url,
            request.qdrant_api_key,
            request.qdrant_collection,
        )
    except Exception:
        warnings.append("Qdrant collection dimension could not be validated.")

    if settings.openrouter_api_key:
        try:
            embedding = await OpenRouterEmbedder(settings).embed_query("dimension check", request.embedding_model)
            embedding_size = len(embedding)
        except Exception:
            warnings.append("OpenRouter embedding dimension could not be validated.")
    else:
        warnings.append("OpenRouter API key is not configured, so embedding dimension was not validated.")

    if qdrant_size and embedding_size and qdrant_size != embedding_size:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Embedding dimension {embedding_size} does not match Qdrant collection dimension {qdrant_size}.",
        )
    return warnings
