from app.config import Settings
from app.mcp.client import MCPToolClient


class PostgresMCPClient:
    def __init__(self, settings: Settings, client: MCPToolClient | None = None):
        self.settings = settings
        self.client = client or MCPToolClient()

    async def query(self, *, connection_string: str, sql: str) -> str:
        args = [
            part.replace("{connection_string}", connection_string)
            for part in self.settings.parse_args(self.settings.postgres_mcp_args)
        ]
        env = {"POSTGRES_URL": connection_string}
        return await self.client.call_tool(
            command=self.settings.postgres_mcp_command,
            args=args,
            env=env,
            tool_name=self.settings.postgres_mcp_query_tool,
            arguments={"sql": sql},
        )
