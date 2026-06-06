from app.services.llm import TextGenerator


PROMPT_REWRITE_SYSTEM = """Rewrite the user's rough support persona into a clear system prompt.
Keep the business intent, remove ambiguity, and make it suitable for a customer-support chat model.
Do not invent company facts. Do not mention internal model or tooling details.
Return only the improved prompt."""


class PromptService:
    def __init__(self, llm: TextGenerator):
        self.llm = llm

    async def refine(self, persona_prompt: str) -> str:
        return await self.llm.generate_text(
            [
                {"role": "system", "content": PROMPT_REWRITE_SYSTEM},
                {"role": "user", "content": persona_prompt},
            ],
            max_output_tokens=900,
        )
