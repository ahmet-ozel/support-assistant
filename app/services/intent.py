import json
from typing import Any

from app.schemas import IntentResult
from app.services.llm import TextGenerator


INTENT_SYSTEM_PROMPT = """Classify the user's support message.
Return JSON only with these fields:
needs_knowledge_base: true when product, policy, document, or troubleshooting context is needed.
needs_customer_data: true when account, order, subscription, billing, ticket, or profile data is needed.
reason: a short explanation."""


async def detect_intent(message: str, llm: TextGenerator) -> IntentResult:
    raw = await llm.generate_text(
        [
            {"role": "system", "content": INTENT_SYSTEM_PROMPT},
            {"role": "user", "content": message},
        ],
        max_output_tokens=300,
    )
    try:
        parsed: dict[str, Any] = json.loads(_extract_json(raw))
        return IntentResult(**parsed)
    except Exception:
        return heuristic_intent(message)


def heuristic_intent(message: str) -> IntentResult:
    lowered = message.lower()
    customer_terms = ["order", "invoice", "billing", "subscription", "account", "ticket", "customer", "refund"]
    kb_terms = ["how", "docs", "document", "policy", "troubleshoot", "setup", "configure", "feature", "knowledge"]
    return IntentResult(
        needs_knowledge_base=any(term in lowered for term in kb_terms),
        needs_customer_data=any(term in lowered for term in customer_terms),
        reason="Heuristic fallback",
    )


def _extract_json(raw: str) -> str:
    text = raw.strip()
    if text.startswith("```"):
        text = text.strip("`")
        if text.lower().startswith("json"):
            text = text[4:]
    start = text.find("{")
    end = text.rfind("}")
    if start >= 0 and end >= start:
        return text[start : end + 1]
    return text
