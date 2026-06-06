from typing import Any, TypedDict


class ChatGraphState(TypedDict, total=False):
    message: str
    history: list[dict[str, Any]]
    user_config: dict[str, Any]
    intent: dict[str, Any]
    query_embedding: list[float]
    knowledge_context: str
    customer_context: str
    answer: str
