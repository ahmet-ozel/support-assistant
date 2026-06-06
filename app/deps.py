from typing import Annotated

from fastapi import Depends, Header, HTTPException, status

from app.config import Settings, get_settings
from app.schemas import AuthUser
from app.services.firebase import FirebaseService
from app.services.store import FirestoreStore


def parse_bearer_token(authorization: str | None) -> str:
    if not authorization:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Missing authorization header")
    prefix = "Bearer "
    if not authorization.startswith(prefix):
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Expected Bearer token")
    token = authorization[len(prefix) :].strip()
    if not token:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Missing bearer token")
    return token


def get_firebase_service(settings: Annotated[Settings, Depends(get_settings)]) -> FirebaseService:
    return FirebaseService(settings)


def get_store(firebase: Annotated[FirebaseService, Depends(get_firebase_service)]) -> FirestoreStore:
    return FirestoreStore(firebase)


async def get_current_user(
    authorization: Annotated[str | None, Header(alias="Authorization")] = None,
    firebase: FirebaseService = Depends(get_firebase_service),
) -> AuthUser:
    token = parse_bearer_token(authorization)
    decoded = firebase.verify_id_token(token)
    return AuthUser(
        uid=decoded["uid"],
        email=decoded.get("email"),
        name=decoded.get("name"),
    )
