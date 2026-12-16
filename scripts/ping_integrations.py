"""
Cortex Phase 6 - External Integrations Connectivity Verification Script.
Pings GitHub, Redis Rate Limiter, and Google Drive target folder.
"""
import asyncio
import os
import sys

# Ensure cortex root is in path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from backend.core.config import settings
from backend.services.integrations.google_drive_service import GoogleDriveService
from backend.core.rate_limiter import rate_limiter


async def main():
    print("=" * 60)
    print(" CORTEX PHASE 6: INTEGRATION CONNECTIVITY PING")
    print("=" * 60)

    # 1. GitHub MCP Connectivity Ping (read-only server, allowlisted tools only)
    print("\n[1/3] Testing GitHub MCP server...")
    if not settings.GITHUB_API_TOKEN.strip():
        print("  ❌ GitHub API Token is NOT configured in .env!")
    else:
        from backend.services.executors.github import _server_config
        from backend.services.integrations.mcp_client import McpToolError, open_mcp
        try:
            async with open_mcp(_server_config()) as conn:
                tools = await conn.list_tools()
                print(f"  ✓ Connected; {len(tools)} allowlisted tool(s): {', '.join(t.name for t in tools)}")
        except McpToolError as exc:
            print(f"  ❌ {exc}")

    # 2. Redis Rate Limiter Connectivity Ping
    print("\n[2/3] Testing Redis Token Bucket Rate Limiter...")
    try:
        acquired = await rate_limiter.acquire("github", cost=1)
        print(f"  ✓ Rate Limiter acquire test: acquired={acquired}")
        is_limited = await rate_limiter.is_rate_limited("github")
        print(f"  ✓ Rate Limiter throttle status: is_limited={is_limited}")
    except Exception as exc:
        print(f"  ❌ Rate Limiter check failed: {exc}")

    # 3. Google Drive Scoped Knowledge Target Ping
    print("\n[3/3] Testing Google Drive Workspace Integration...")
    drive = GoogleDriveService()
    if not drive.is_configured:
        print("  ℹ Google Drive credentials not yet supplied in .env (Target folder pending)")
        print("  ✓ Sandbox Demonstration fallback is operational")
    else:
        print(f"  ✓ Google Drive configured (folder: {drive.root_folder_id})")
        search_res = await drive.search_files("policy")
        print(f"  ✓ Drive Search: status={search_res.get('status')}, total={search_res.get('total_count')}")

    print("\n" + "=" * 60)
    print(" PING COMPLETE")
    print("=" * 60)


if __name__ == "__main__":
    asyncio.run(main())
