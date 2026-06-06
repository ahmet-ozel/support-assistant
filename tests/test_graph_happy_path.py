import pytest

from app.graph.builder import SupportAssistantGraph


class FakeLLM:
    def __init__(self):
        self.calls = 0

    async def generate_text(self, messages, *, max_output_tokens=None):
        self.calls += 1
        if self.calls == 1:
            return '{"needs_knowledge_base": true, "needs_customer_data": true, "reason": "needs context"}'
        if self.calls == 2:
            return "select id, email from customers where email = 'a@example.com'"
        return "Here is the supported answer."


class FakeEmbedder:
    async def embed_query(self, text, model):
        return [0.1, 0.2, 0.3]


class FakeQdrant:
    async def search(self, *, query, credentials, query_vector=None, limit=5):
        assert query_vector == [0.1, 0.2, 0.3]
        return "KB: return policy is 30 days."


class FakePostgres:
    async def query(self, *, connection_string, sql):
        assert sql.lower().startswith("select")
        return "Customer: a@example.com"


@pytest.mark.asyncio
async def test_graph_happy_path_with_mocked_dependencies():
    graph = SupportAssistantGraph(
        llm=FakeLLM(),
        embedder=FakeEmbedder(),
        qdrant=FakeQdrant(),
        postgres=FakePostgres(),
    )
    answer = await graph.run(
        message="How do I refund customer a@example.com?",
        history=[],
        user_config={
            "qdrant_url": "https://example.qdrant.io",
            "qdrant_api_key": "secret",
            "qdrant_collection": "docs",
            "embedding_model": "openai/text-embedding-3-small",
            "postgres_connection_string": "postgresql://readonly@example/db",
            "approved_persona_prompt": "Answer concisely.",
        },
    )
    assert answer == "Here is the supported answer."
