from typing import Protocol

import httpx
from fastapi import HTTPException, status

from app.config import Settings


class Embedder(Protocol):
    async def embed_query(self, text: str, model: str) -> list[float]:
        ...


class OpenRouterEmbedder:
    def __init__(self, settings: Settings):
        self.settings = settings

    async def embed_query(self, text: str, model: str) -> list[float]:
        if not self.settings.openrouter_api_key:
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail="OpenRouter API key is not configured",
            )

        headers = {
            "Authorization": f"Bearer {self.settings.openrouter_api_key}",
            "Content-Type": "application/json",
        }
        if self.settings.openrouter_site_url:
            headers["HTTP-Referer"] = self.settings.openrouter_site_url
        if self.settings.openrouter_app_name:
            headers["X-Title"] = self.settings.openrouter_app_name

        async with httpx.AsyncClient(timeout=30) as client:
            response = await client.post(
                self.settings.openrouter_embeddings_url,
                headers=headers,
                json={"model": model, "input": text},
            )
        response.raise_for_status()
        payload = response.json()
        data = payload.get("data") or []
        if not data or "embedding" not in data[0]:
            raise HTTPException(
                status_code=status.HTTP_502_BAD_GATEWAY,
                detail="OpenRouter embedding response was invalid",
            )
        return data[0]["embedding"]
