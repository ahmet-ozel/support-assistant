import pytest

from app.services.intent import detect_intent


class FakeLLM:
    async def generate_text(self, messages, *, max_output_tokens=None):
        return '{"needs_knowledge_base": true, "needs_customer_data": true, "reason": "needs both"}'


@pytest.mark.asyncio
async def test_detect_intent_parses_json():
    intent = await detect_intent("Where is my order and how do I configure returns?", FakeLLM())
    assert intent.needs_knowledge_base is True
    assert intent.needs_customer_data is True
