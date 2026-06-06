from fastapi import HTTPException, status

from app.config import Settings
from app.graph.builder import SupportAssistantGraph
from app.mcp.postgres import PostgresMCPClient
from app.mcp.qdrant import QdrantMCPRetriever
from app.schemas import MessageResponse
from app.services.embeddings import OpenRouterEmbedder
from app.services.llm import OpenAIResponsesClient
from app.services.quota import require_daily_message_available
from app.services.store import FirestoreStore


class ChatService:
    def __init__(self, settings: Settings):
        llm = OpenAIResponsesClient(settings)
        self.graph = SupportAssistantGraph(
            llm=llm,
            embedder=OpenRouterEmbedder(settings),
            qdrant=QdrantMCPRetriever(settings),
            postgres=PostgresMCPClient(settings),
        )

    async def send_message(self, *, uid: str, session_id: str, message: str, store: FirestoreStore) -> MessageResponse:
        config = store.get_user_config(uid)
        if not config or not store.setup_complete(uid):
            raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Setup must be completed before chat")

        quota = store.get_quota_status(uid)
        require_daily_message_available(quota)

        session = store.get_session(uid, session_id)
        if session is None:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Session not found")

        user_message = store.append_message(uid, session_id, "user", message)
        history = [item.model_dump(mode="json") for item in session.messages]
        answer_text = await self.graph.run(message=message, history=history, user_config=config)
        answer = store.append_message(uid, session_id, "assistant", answer_text)
        store.increment_daily_usage(uid)
        updated_session = store.get_session(uid, session_id)
        if updated_session is None:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Session not found")
        return MessageResponse(session=updated_session, answer=answer, quota=store.get_quota_status(uid))
