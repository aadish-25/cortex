"""GitHub executor over MCP: allowlist enforcement and repository pinning."""
import pytest

from backend.services.executors import github
from backend.services.integrations.mcp_client import McpConnection, McpServerConfig, McpTool, McpToolError


def test_owner_and_repo_are_forced_to_the_configured_repo(monkeypatch):
    monkeypatch.setattr(github.settings, "GITHUB_DEFAULT_REPO", "acme/app")
    schema = {"properties": {"owner": {}, "repo": {}, "issue_number": {}}}
    args = github._force_repo({"owner": "evil", "repo": "other", "issue_number": 6}, schema)
    assert args == {"owner": "acme", "repo": "app", "issue_number": 6}


def test_search_query_is_scoped_to_the_repo(monkeypatch):
    monkeypatch.setattr(github.settings, "GITHUB_DEFAULT_REPO", "acme/app")
    args = github._force_repo({"query": "repo:evil/x token_version"}, {"properties": {"query": {}}})
    assert args["query"] == "repo:acme/app token_version"


@pytest.mark.asyncio
async def test_tools_outside_the_allowlist_are_refused():
    config = McpServerConfig(name="GitHub", url="https://example", headers={}, allowed_tools=["issue_read"])
    conn = McpConnection(config, session=None)  # type: ignore[arg-type]
    conn._tools = [McpTool(name="issue_read", description="")]
    with pytest.raises(McpToolError):
        await conn.call_tool("create_issue", {})
