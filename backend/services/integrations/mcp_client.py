"""Small MCP client for read-only connectors (GitHub today).

Permissions are enforced in layers; each one blocks writes on its own:
1. The credential is read-only (fine-grained token / read-only scope).
2. The server runs in read-only mode, which removes every write tool.
3. This client only lists and calls tools in the connector's allowlist, whatever the server offers.
4. The caller checks the user's own access before opening a session.
Tool results are untrusted data; callers escape them before they reach a prompt.
"""
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
import json
import logging
from typing import Any, AsyncIterator, Dict, List, Optional

from mcp import ClientSession
from mcp.client.streamable_http import streamablehttp_client

logger = logging.getLogger(__name__)

MAX_RESULT_CHARS = 6000


class McpToolError(RuntimeError):
    """A tool call failed, was refused by the allowlist, or the server was unreachable."""


@dataclass
class McpServerConfig:
    name: str
    url: str
    headers: Dict[str, str]
    allowed_tools: List[str]
    timeout_s: float = 20.0


@dataclass
class McpTool:
    name: str
    description: str
    input_schema: Dict[str, Any] = field(default_factory=dict)

    def brief(self) -> str:
        """One line for the model: name, description, and parameter names (required marked *)."""
        props = (self.input_schema or {}).get("properties") or {}
        required = set((self.input_schema or {}).get("required") or [])
        params = ", ".join(
            f"{name}{'*' if name in required else ''}: {str((spec or {}).get('type', 'any'))}"
            for name, spec in props.items()
        )
        desc = " ".join((self.description or "").split())[:200]
        return f"- {self.name}({params}): {desc}"


class McpConnection:
    def __init__(self, config: McpServerConfig, session: ClientSession) -> None:
        self.config = config
        self._session = session
        self._tools: Optional[List[McpTool]] = None

    async def list_tools(self) -> List[McpTool]:
        """The server's tools, filtered down to the allowlist."""
        if self._tools is None:
            result = await self._session.list_tools()
            allowed = set(self.config.allowed_tools)
            self._tools = [
                McpTool(name=t.name, description=t.description or "", input_schema=dict(t.inputSchema or {}))
                for t in result.tools
                if t.name in allowed
            ]
        return self._tools

    async def call_tool(self, name: str, arguments: Dict[str, Any]) -> str:
        if name not in set(self.config.allowed_tools):
            raise McpToolError(f"Tool '{name}' is not allowed for {self.config.name}.")
        if name not in {t.name for t in await self.list_tools()}:
            raise McpToolError(f"Tool '{name}' is not offered by the {self.config.name} server.")
        result = await self._session.call_tool(name, arguments)
        texts: List[str] = []
        for item in result.content or []:
            text = getattr(item, "text", None)
            if text:
                texts.append(text)
        body = "\n".join(texts) or json.dumps(getattr(result, "structuredContent", None) or {})
        if getattr(result, "isError", False):
            raise McpToolError(body[:500] or f"{name} failed")
        return body[:MAX_RESULT_CHARS]


@asynccontextmanager
async def open_mcp(config: McpServerConfig) -> AsyncIterator[McpConnection]:
    """One MCP session for the length of a connector part (all its tool steps reuse it)."""
    try:
        async with streamablehttp_client(config.url, headers=config.headers, timeout=config.timeout_s) as (read, write, _):
            async with ClientSession(read, write) as session:
                await session.initialize()
                yield McpConnection(config, session)
    except McpToolError:
        raise
    except Exception as exc:  # network errors, auth failures, protocol errors
        logger.warning("MCP connection to %s failed: %s", config.name, exc)
        raise McpToolError(f"Could not reach the {config.name} MCP server: {exc}") from exc
