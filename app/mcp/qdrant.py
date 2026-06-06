from dataclasses import dataclass

from qdrant_client import AsyncQdrantClient

from app.config import Settings


@dataclass(frozen=True)
class QdrantCredentials:
    url: str
    api_key: str
    collection: str


class QdrantMCPRetriever:
    """Vector-store retrieval.

    The query vector is produced upstream with the embedding model the user
    selected (served through OpenRouter). Because the collection is embedded
    with that same model, the search is performed directly against Qdrant with
    the precomputed vector instead of letting a server-side model re-embed the
    query, which would break the vector space.
    """

    _PAYLOAD_FIELDS = (
        "document",
        "prod_name",
        "product_type_name",
        "colour_group_name",
        "detail_desc",
        "article_id",
    )

    def __init__(self, settings: Settings, client: AsyncQdrantClient | None = None):
        self.settings = settings
        self._client = client

    async def search(
        self,
        *,
        query: str,
        credentials: QdrantCredentials,
        query_vector: list[float] | None = None,
        limit: int = 5,
    ) -> str:
        if not query_vector:
            return "No query embedding was available to search the knowledge base."

        client = self._client or AsyncQdrantClient(
            url=credentials.url,
            api_key=credentials.api_key,
            timeout=30,
        )
        response = await client.query_points(
            collection_name=credentials.collection,
            query=query_vector,
            limit=limit,
            with_payload=True,
        )
        return self._format(response.points)

    def _format(self, points: list) -> str:
        if not points:
            return "No relevant knowledge base entries were found."

        lines: list[str] = []
        for point in points:
            payload = point.payload or {}
            snippet = self._best_text(payload)
            score = getattr(point, "score", None)
            prefix = f"[score {score:.3f}] " if isinstance(score, (int, float)) else ""
            lines.append(f"{prefix}{snippet}")
        return "\n".join(lines)

    def _best_text(self, payload: dict) -> str:
        document = payload.get("document")
        if isinstance(document, str) and document.strip():
            return document.strip()
        parts = [
            str(payload[field])
            for field in self._PAYLOAD_FIELDS
            if payload.get(field)
        ]
        return " | ".join(parts) if parts else "(no payload text)"
