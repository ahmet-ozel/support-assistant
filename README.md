# Support Assistant Backend

FastAPI backend for a customer-support assistant. It verifies Firebase ID tokens, stores per-user setup in Firestore, enforces quota, retrieves context from a vector store and an optional customer database, and answers with the OpenAI Responses API.

## Architecture

- Auth and quota: Firebase Admin SDK plus Firestore.
- Chat model: OpenAI Responses API with `gpt-5-mini`.
- Query embeddings: OpenRouter embeddings endpoint using the server token.
- Knowledge base retrieval: Qdrant. The query is embedded with the user-selected model through OpenRouter and the precomputed vector is searched directly against the collection, so the query and the stored vectors share the same embedding space.
- Customer data retrieval: Postgres MCP server. The default command is `npx -y @modelcontextprotocol/server-postgres {connection_string}`, configurable in env.
- Orchestration: LangGraph nodes for intent detection, retrieval, and answer generation.

Secrets are not stored in code. Put Firebase service account JSON in `secrets/`, use `.env`, and never commit those files.

## Setup

1. Create a virtual environment.

```bash
python -m venv .venv
. .venv/Scripts/activate
pip install -r requirements.txt
```

2. Copy env values.

```bash
copy .env.example .env
```

3. Fill these values in `.env`.

- `OPENAI_API_KEY`
- `OPENROUTER_API_KEY`
- `FIREBASE_CREDENTIALS_FILE`

4. Put the Firebase Admin service account at the configured path, for example `backend/secrets/firebase-admin.json`.

5. Run the API.

```bash
uvicorn app.main:app --reload
```

## Environment Variables

- `OPENAI_API_KEY`: OpenAI API key for the Responses API.
- `OPENAI_MODEL`: Defaults to `gpt-5-mini`.
- `OPENROUTER_API_KEY`: OpenRouter key used server-side for embeddings.
- `OPENROUTER_EMBEDDINGS_URL`: Defaults to `https://openrouter.ai/api/v1/embeddings`.
- `OPENROUTER_SITE_URL` and `OPENROUTER_APP_NAME`: Optional OpenRouter attribution headers.
- `FIREBASE_CREDENTIALS_FILE`: Path to Firebase Admin credentials JSON.
- `BACKEND_CORS_ORIGINS`: Comma-separated frontend origins.
- `POSTGRES_MCP_COMMAND`, `POSTGRES_MCP_ARGS`, `POSTGRES_MCP_QUERY_TOOL`: Postgres MCP command settings.
- `REGISTERED_DAILY_MESSAGE_LIMIT`: Defaults to 20 messages per UTC day.
- `TRIAL_SESSION_LIMIT`: Defaults to 1 session before setup is complete.

`*_MCP_ARGS` supports pipe-delimited arguments. Use `{connection_string}` in `POSTGRES_MCP_ARGS` where the user connection string should be inserted.

## API

All endpoints except `GET /health` require `Authorization: Bearer <Firebase ID token>`.

- `GET /health`
- `GET /me`
- `POST /config`
- `POST /config/prompt/refine`
- `POST /sessions`
- `GET /sessions`
- `GET /sessions/{id}`
- `POST /sessions/{id}/messages`

`POST /config` stores Qdrant, embedding model, optional Postgres connection string, and the approved persona prompt. The response redacts secrets.

## Retrieval Notes

Knowledge base retrieval connects to Qdrant Cloud with per-user credentials (`qdrant_url`, `qdrant_api_key`, `qdrant_collection`). The user message is embedded through OpenRouter with the embedding model selected during setup, and that vector is searched directly against the collection. During setup the collection dimension is compared with the embedding dimension; if both are available and mismatch, the config save fails.

Customer data retrieval starts a Postgres MCP server per request with the per-user connection string. The connection string is passed through `{connection_string}` in `POSTGRES_MCP_ARGS` and as `POSTGRES_URL`. SQL is generated as SELECT-only, parsed with `sqlglot`, forced through a conservative guard, and limited to 50 rows before it is sent to the MCP server.

## Docker

```bash
docker compose up --build
```

The image includes Python dependencies and Node/npm for the Postgres MCP default.

## Tests

```bash
pytest
```

Tests use mocked LLM, MCP, and embedding services. They do not call OpenAI, OpenRouter, Firebase, Qdrant, or Postgres.

## Reasonable Defaults

- UTC is used for daily quota reset.
- Sessions and messages are stored under `users/{uid}/sessions` in Firestore.
- Chat requires setup completion. Trial quota limits pre-setup session creation to one session.
- If Qdrant dimension validation cannot run because a service is unavailable, config can still be saved with warnings. If both dimensions are available and mismatch, config save fails.
