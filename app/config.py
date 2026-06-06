from functools import lru_cache
from shlex import split as shell_split

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    app_env: str = "development"
    backend_cors_origins: str = "http://localhost:3000"

    openai_api_key: str | None = None
    openai_model: str = "gpt-5-mini"
    openai_reasoning_effort: str = "minimal"

    openrouter_api_key: str | None = None
    openrouter_embeddings_url: str = "https://openrouter.ai/api/v1/embeddings"
    openrouter_site_url: str | None = None
    openrouter_app_name: str = "Support Assistant"

    firebase_credentials_file: str | None = None


    postgres_mcp_command: str = "npx"
    postgres_mcp_args: str = "-y|@modelcontextprotocol/server-postgres|{connection_string}"
    postgres_mcp_query_tool: str = "query"

    registered_daily_message_limit: int = Field(default=20, ge=1)
    trial_session_limit: int = Field(default=1, ge=1)

    def cors_origins(self) -> list[str]:
        return [origin.strip() for origin in self.backend_cors_origins.split(",") if origin.strip()]

    @staticmethod
    def parse_args(raw: str) -> list[str]:
        if not raw.strip():
            return []
        if "|" in raw:
            return [part for part in raw.split("|") if part != ""]
        return shell_split(raw)


@lru_cache
def get_settings() -> Settings:
    return Settings()
