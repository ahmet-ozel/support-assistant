from typing import Any

import httpx


async def fetch_qdrant_vector_size(qdrant_url: str, api_key: str, collection: str) -> int | None:
    base = qdrant_url.rstrip("/")
    headers = {"api-key": api_key}
    async with httpx.AsyncClient(timeout=20) as client:
        response = await client.get(f"{base}/collections/{collection}", headers=headers)
    response.raise_for_status()
    payload = response.json()
    vectors = (((payload.get("result") or {}).get("config") or {}).get("params") or {}).get("vectors")
    return _vector_size(vectors)


def _vector_size(vectors: Any) -> int | None:
    if isinstance(vectors, dict) and isinstance(vectors.get("size"), int):
        return int(vectors["size"])
    if isinstance(vectors, dict):
        for value in vectors.values():
            size = _vector_size(value)
            if size:
                return size
    return None
