import json
from typing import Any

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client


class MCPToolClient:
    async def call_tool(
        self,
        *,
        command: str,
        args: list[str],
        env: dict[str, str],
        tool_name: str,
        arguments: dict[str, Any],
    ) -> str:
        params = StdioServerParameters(command=command, args=args, env=env)
        async with stdio_client(params) as (read_stream, write_stream):
            async with ClientSession(read_stream, write_stream) as session:
                await session.initialize()
                result = await session.call_tool(tool_name, arguments=arguments)
        return mcp_result_to_text(result)


def mcp_result_to_text(result: Any) -> str:
    content = getattr(result, "content", None)
    if not content:
        if hasattr(result, "model_dump"):
            return json.dumps(result.model_dump(), default=str)
        return str(result)

    parts: list[str] = []
    for item in content:
        text = getattr(item, "text", None)
        if text:
            parts.append(text)
        elif hasattr(item, "model_dump"):
            parts.append(json.dumps(item.model_dump(), default=str))
        else:
            parts.append(str(item))
    return "\n".join(parts)
