import json
import logging
from typing import Any

from langgraph.graph import END, START, StateGraph

from app.graph.state import ChatGraphState
from app.mcp.postgres import PostgresMCPClient
from app.mcp.qdrant import QdrantCredentials, QdrantMCPRetriever
from app.services.embeddings import Embedder
from app.services.intent import detect_intent
from app.services.llm import TextGenerator

logger = logging.getLogger(__name__)
from app.services.sql_guard import sanitize_select_sql


class SupportAssistantGraph:
    def __init__(
        self,
        *,
        llm: TextGenerator,
        embedder: Embedder,
        qdrant: QdrantMCPRetriever,
        postgres: PostgresMCPClient,
    ):
        self.llm = llm
        self.embedder = embedder
        self.qdrant = qdrant
        self.postgres = postgres
        self.graph = self._build().compile()

    async def run(self, *, message: str, history: list[dict[str, Any]], user_config: dict[str, Any]) -> str:
        result = await self.graph.ainvoke(
            {
                "message": message,
                "history": history,
                "user_config": user_config,
            }
        )
        return result["answer"]

    def _build(self):
        graph = StateGraph(ChatGraphState)
        graph.add_node("intent_detection", self._detect_intent)
        graph.add_node("kb_retrieval", self._retrieve_kb)
        graph.add_node("customer_retrieval", self._retrieve_customer_data)
        graph.add_node("answer", self._answer)

        graph.add_edge(START, "intent_detection")
        graph.add_conditional_edges(
            "intent_detection",
            self._route_after_intent,
            {"kb": "kb_retrieval", "customer": "customer_retrieval", "answer": "answer"},
        )
        graph.add_conditional_edges(
            "kb_retrieval",
            self._route_after_kb,
            {"customer": "customer_retrieval", "answer": "answer"},
        )
        graph.add_edge("customer_retrieval", "answer")
        graph.add_edge("answer", END)
        return graph

    async def _detect_intent(self, state: ChatGraphState) -> dict[str, Any]:
        intent = await detect_intent(state["message"], self.llm)
        return {"intent": intent.model_dump()}

    def _route_after_intent(self, state: ChatGraphState) -> str:
        intent = state.get("intent", {})
        if intent.get("needs_knowledge_base"):
            return "kb"
        if intent.get("needs_customer_data"):
            return "customer"
        return "answer"

    def _route_after_kb(self, state: ChatGraphState) -> str:
        intent = state.get("intent", {})
        config = state.get("user_config", {})
        if intent.get("needs_customer_data") and config.get("postgres_connection_string"):
            return "customer"
        return "answer"

    async def _retrieve_kb(self, state: ChatGraphState) -> dict[str, Any]:
        config = state["user_config"]
        embedding = await self.embedder.embed_query(state["message"], config["embedding_model"])
        credentials = QdrantCredentials(
            url=config["qdrant_url"],
            api_key=config["qdrant_api_key"],
            collection=config["qdrant_collection"],
        )
        context = await self.qdrant.search(query=state["message"], credentials=credentials, query_vector=embedding)
        return {"query_embedding": embedding, "knowledge_context": context}

    async def _retrieve_customer_data(self, state: ChatGraphState) -> dict[str, Any]:
        config = state["user_config"]
        connection_string = config.get("postgres_connection_string")
        if not connection_string:
            return {"customer_context": "No customer database is configured."}

        schema = await self._load_schema(connection_string)

        schema_hint = (
            f"Available tables and columns:\n{schema}\n\n"
            if schema
            else "The database schema could not be read; rely only on tables that clearly exist.\n\n"
        )

        raw_sql = await self.llm.generate_text(
            [
                {
                    "role": "system",
                    "content": (
                        "Write one PostgreSQL SELECT query that answers the user question "
                        "using only the tables and columns listed below. "
                        "Never reference a table or column that is not in the list. "
                        "Use only read-only SQL. Add a LIMIT no higher than 50. Return SQL only.\n\n"
                        + schema_hint
                    ),
                },
                {"role": "user", "content": state["message"]},
            ],
            max_output_tokens=600,
        )
        try:
            sql = sanitize_select_sql(raw_sql, max_rows=50)
        except ValueError:
            return {"customer_context": "Could not build a safe query for the customer database from this question."}

        try:
            result = await self.postgres.query(connection_string=connection_string, sql=sql)
        except Exception:
            logger.exception("Customer database query failed for SQL: %s", sql)
            return {"customer_context": "The customer database could not be reached for this request."}
        return {"customer_context": result}

    async def _load_schema(self, connection_string: str) -> str:
        introspection_sql = (
            "SELECT table_name, column_name FROM information_schema.columns "
            "WHERE table_schema = 'public' ORDER BY table_name, ordinal_position LIMIT 200"
        )
        try:
            raw = await self.postgres.query(connection_string=connection_string, sql=introspection_sql)
        except Exception:
            logger.exception("Schema introspection failed")
            return ""

        try:
            rows = json.loads(raw)
        except (TypeError, ValueError):
            return ""

        tables: dict[str, list[str]] = {}
        for row in rows:
            table = row.get("table_name")
            column = row.get("column_name")
            if table and column:
                tables.setdefault(table, []).append(column)
        return "\n".join(f"{name}({', '.join(cols)})" for name, cols in tables.items())

    async def _answer(self, state: ChatGraphState) -> dict[str, Any]:
        config = state["user_config"]
        persona = config.get("approved_persona_prompt") or "You are a concise customer-support assistant."
        context = self._context_block(state)
        messages = [
            {"role": "system", "content": persona},
            {
                "role": "developer",
                "content": (
                    "Answer using the retrieved context when relevant. "
                    "If context is missing, say what you can answer and what information is needed. "
                    "Do not expose secrets, connection strings, API keys, or internal tool details.\n\n"
                    f"{context}"
                ),
            },
            *self._history_to_messages(state.get("history", [])),
            {"role": "user", "content": state["message"]},
        ]
        answer = await self.llm.generate_text(messages, max_output_tokens=1800)
        if not answer or not answer.strip():
            answer = (
                "I could not generate a response for that. Please rephrase your "
                "question or add a bit more detail."
            )
        return {"answer": answer}

    @staticmethod
    def _history_to_messages(history: list[dict[str, Any]]) -> list[dict[str, str]]:
        messages: list[dict[str, str]] = []
        for item in history[-12:]:
            role = item.get("role")
            content = item.get("content")
            if role in {"user", "assistant"} and isinstance(content, str):
                messages.append({"role": role, "content": content})
        return messages

    @staticmethod
    def _context_block(state: ChatGraphState) -> str:
        blocks: list[str] = []
        if state.get("knowledge_context"):
            blocks.append(f"Knowledge base context:\n{state['knowledge_context']}")
        if state.get("customer_context"):
            blocks.append(f"Customer data context:\n{state['customer_context']}")
        if not blocks:
            return "No external context was retrieved for this turn."
        return "\n\n".join(blocks)
