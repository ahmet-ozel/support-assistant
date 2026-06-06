import pytest

from app.services.prompt import PromptService


class FakeLLM:
    async def generate_text(self, messages, *, max_output_tokens=None):
        return "You are a direct support representative who answers using approved company context."


@pytest.mark.asyncio
async def test_prompt_refine_returns_llm_suggestion():
    service = PromptService(FakeLLM())
    suggestion = await service.refine("be helpful")
    assert "support representative" in suggestion
