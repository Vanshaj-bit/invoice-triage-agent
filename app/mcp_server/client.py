import asyncio
import json
import sys
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

from app.db.postgres import get_connection


async def _call_mcp_tool_async(tool_name: str, arguments: dict) -> str:
    server_params = StdioServerParameters(
        command=sys.executable,
        args=["-m", "app.mcp_server.ap_tools"],
    )
    async with stdio_client(server_params) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()
            result = await session.call_tool(tool_name, arguments=arguments)
            return result.content[0].text if result.content else "NO_OUTPUT"


def call_mcp_tool(tool_name: str, arguments: dict) -> str:
    """Sync wrapper so LangGraph nodes can invoke MCP tools cleanly."""
    return asyncio.run(_call_mcp_tool_async(tool_name, arguments))


def call_mcp_tool_idempotent(
    idempotency_key: str,
    thread_id: str | None,
    tool_name: str,
    arguments: dict,
) -> tuple[str, bool]:
    """Replay-safe MCP invocation backed by PostgreSQL mcp_action_ledger.

    Returns (result_text, replayed_from_ledger).
    """
    with get_connection() as conn:
        with conn.cursor() as cur:
            cur.execute(
                "SELECT result FROM mcp_action_ledger WHERE idempotency_key = %s",
                (idempotency_key,),
            )
            existing = cur.fetchone()
            if existing:
                return existing["result"], True

    output = call_mcp_tool(tool_name, arguments)

    with get_connection() as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                INSERT INTO mcp_action_ledger (idempotency_key, thread_id, tool_name, payload, result)
                VALUES (%s, %s, %s, %s, %s)
                ON CONFLICT (idempotency_key) DO NOTHING;
                """,
                (idempotency_key, thread_id, tool_name, json.dumps(arguments), output),
            )
            cur.execute(
                "SELECT result FROM mcp_action_ledger WHERE idempotency_key = %s",
                (idempotency_key,),
            )
            stored = cur.fetchone()
            return (stored["result"] if stored else output), False
