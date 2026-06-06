from functools import cached_property
from pathlib import Path
from typing import Any

import firebase_admin
from firebase_admin import auth, credentials, firestore

from app.config import Settings


class FirebaseService:
    def __init__(self, settings: Settings):
        self.settings = settings

    @cached_property
    def app(self) -> firebase_admin.App:
        if firebase_admin._apps:
            return firebase_admin.get_app()

        if self.settings.firebase_credentials_file:
            path = Path(self.settings.firebase_credentials_file)
            cred = credentials.Certificate(str(path))
            return firebase_admin.initialize_app(cred)

        return firebase_admin.initialize_app()

    @cached_property
    def db(self) -> firestore.Client:
        return firestore.client(app=self.app)

    def verify_id_token(self, token: str) -> dict[str, Any]:
        return auth.verify_id_token(token, app=self.app)
