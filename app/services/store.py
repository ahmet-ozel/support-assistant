from datetime import UTC, datetime
from typing import Any
from uuid import uuid4

from google.cloud import firestore

from app.config import Settings, get_settings
from app.schemas import ChatMessage, QuotaStatus, SessionResponse
from app.services.firebase import FirebaseService
from app.services.quota import quota_status


def utc_now() -> datetime:
    return datetime.now(UTC)


def date_key() -> str:
    return utc_now().strftime("%Y-%m-%d")


class FirestoreStore:
    def __init__(self, firebase: FirebaseService, settings: Settings | None = None):
        self.firebase = firebase
        self.settings = settings or get_settings()

    @property
    def db(self) -> firestore.Client:
        return self.firebase.db

    def _user_ref(self, uid: str):
        return self.db.collection("users").document(uid)

    def _config_ref(self, uid: str):
        return self._user_ref(uid).collection("config").document("main")

    def _usage_ref(self, uid: str, key: str | None = None):
        return self._user_ref(uid).collection("usage").document(key or date_key())

    def _sessions_ref(self, uid: str):
        return self._user_ref(uid).collection("sessions")

    def get_user_config(self, uid: str) -> dict[str, Any] | None:
        snapshot = self._config_ref(uid).get()
        return snapshot.to_dict() if snapshot.exists else None

    def setup_complete(self, uid: str) -> bool:
        config = self.get_user_config(uid) or {}
        required = [
            "qdrant_url",
            "qdrant_api_key",
            "qdrant_collection",
            "embedding_model",
            "approved_persona_prompt",
        ]
        return all(bool(config.get(key)) for key in required)

    def save_user_config(self, uid: str, config: dict[str, Any]) -> dict[str, Any]:
        payload = {
            **config,
            "updated_at": utc_now(),
        }
        self._config_ref(uid).set(payload, merge=True)
        return self.get_user_config(uid) or payload

    def get_daily_usage(self, uid: str) -> int:
        snapshot = self._usage_ref(uid).get()
        if not snapshot.exists:
            return 0
        data = snapshot.to_dict() or {}
        return int(data.get("count", 0))

    def increment_daily_usage(self, uid: str) -> int:
        ref = self._usage_ref(uid)
        transaction = self.db.transaction()

        @firestore.transactional
        def update_in_transaction(txn, usage_ref):
            snapshot = usage_ref.get(transaction=txn)
            count = int((snapshot.to_dict() or {}).get("count", 0)) if snapshot.exists else 0
            count += 1
            txn.set(
                usage_ref,
                {
                    "count": count,
                    "date": date_key(),
                    "updated_at": utc_now(),
                },
                merge=True,
            )
            return count

        return update_in_transaction(transaction, ref)

    def get_quota_status(self, uid: str) -> QuotaStatus:
        return quota_status(
            daily_limit=self.settings.registered_daily_message_limit,
            trial_session_limit=self.settings.trial_session_limit,
            daily_used=self.get_daily_usage(uid),
            session_count=self.count_sessions(uid),
        )

    def count_sessions(self, uid: str) -> int:
        return sum(1 for _ in self._sessions_ref(uid).stream())

    def create_session(self, uid: str, title: str | None = None) -> SessionResponse:
        now = utc_now()
        session_id = str(uuid4())
        payload = {
            "id": session_id,
            "title": title or "New chat",
            "created_at": now,
            "updated_at": now,
            "messages": [],
        }
        self._sessions_ref(uid).document(session_id).set(payload)
        return self._session_from_dict(payload)

    def list_sessions(self, uid: str) -> list[SessionResponse]:
        snapshots = self._sessions_ref(uid).order_by("updated_at", direction=firestore.Query.DESCENDING).stream()
        return [self._session_from_dict(snapshot.to_dict() or {}) for snapshot in snapshots]

    def get_session(self, uid: str, session_id: str) -> SessionResponse | None:
        snapshot = self._sessions_ref(uid).document(session_id).get()
        if not snapshot.exists:
            return None
        return self._session_from_dict(snapshot.to_dict() or {})

    def append_message(self, uid: str, session_id: str, role: str, content: str) -> ChatMessage:
        session = self.get_session(uid, session_id)
        if session is None:
            from fastapi import HTTPException, status

            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Session not found")

        message = ChatMessage(id=str(uuid4()), role=role, content=content, created_at=utc_now())
        messages = [msg.model_dump(mode="python") for msg in session.messages]
        messages.append(message.model_dump(mode="python"))
        title = session.title
        if title == "New chat" and role == "user":
            title = content[:80]
        self._sessions_ref(uid).document(session_id).set(
            {
                "messages": messages,
                "title": title,
                "updated_at": utc_now(),
            },
            merge=True,
        )
        return message

    def _session_from_dict(self, data: dict[str, Any]) -> SessionResponse:
        messages = [ChatMessage(**message) for message in data.get("messages", [])]
        return SessionResponse(
            id=data["id"],
            title=data.get("title") or "New chat",
            created_at=data.get("created_at") or utc_now(),
            updated_at=data.get("updated_at") or utc_now(),
            messages=messages,
        )
