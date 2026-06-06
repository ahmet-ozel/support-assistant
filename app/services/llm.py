from typing import Any, Protocol

from fastapi import HTTPException, status
from openai import AsyncOpenAI

from app.config import Settings


class TextGenerator(Protocol):
    async def generate_text(self, messages: list[dict[str, Any]], *, max_output_tokens: int | None = None) -> str:
        ...


class OpenAIResponsesClient:
    def __init__(self, settings: Settings):
        if not settings.openai_api_key:
            self.client: AsyncOpenAI | None = None
        else:
            self.client = AsyncOpenAI(api_key=settings.openai_api_key)
        self.model = settings.openai_model
        self.reasoning_effort = settings.openai_reasoning_effort

    async def generate_text(self, messages: list[dict[str, Any]], *, max_output_tokens: int | None = None) -> str:
        if self.client is None:
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail="OpenAI API key is not configured",
            )

        kwargs: dict[str, Any] = {
            "model": self.model,
            "input": messages,
        }
        if max_output_tokens is not None:
            kwargs["max_output_tokens"] = max_output_tokens
        if self.reasoning_effort:
            kwargs["reasoning"] = {"effort": self.reasoning_effort}

        response = await self.client.responses.create(**kwargs)
        return self._extract_text(response)

    @staticmethod
    def _extract_text(response: Any) -> str:
        text = getattr(response, "output_text", None)
        if text and text.strip():
            return text.strip()

        chunks: list[str] = []
        for item in getattr(response, "output", []) or []:
            for content in getattr(item, "content", []) or []:
                value = getattr(content, "text", None)
                if value:
                    chunks.append(value)
        return "\n".join(chunks).strip()
