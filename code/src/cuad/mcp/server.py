from __future__ import annotations

import asyncio
import json

from cuad.mcp import tools as mcp_tools


def mcp_tools_manifest() -> list[dict]:
    return [
        {
            "name": "forecast_load",
            "description": "Run CUAD forecast for region/horizon; returns point + 90% interval + run_id",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "region": {"type": "string", "default": "ISO-NE"},
                    "horizon": {"type": "integer", "default": 24},
                },
                "required": ["region", "horizon"],
            },
        },
        {
            "name": "get_uncertainty_interval",
            "description": "Fetch calibrated interval for a completed run",
            "inputSchema": {
                "type": "object",
                "properties": {"run_id": {"type": "string"}},
                "required": ["run_id"],
            },
        },
        {
            "name": "explain_drivers",
            "description": "Per-agent attribution explaining forecast drivers",
            "inputSchema": {
                "type": "object",
                "properties": {"run_id": {"type": "string"}},
                "required": ["run_id"],
            },
        },
    ]


def _dispatch(name: str, arguments: dict) -> dict:
    if name == "forecast_load":
        return mcp_tools.forecast_load(arguments["region"], int(arguments["horizon"]))
    if name == "get_uncertainty_interval":
        return mcp_tools.get_uncertainty_interval(arguments["run_id"])
    if name == "explain_drivers":
        return mcp_tools.explain_drivers(arguments["run_id"])
    raise ValueError(f"Unknown tool: {name}")


async def run_stdio_server() -> None:
    try:
        from mcp.server import Server
        from mcp.server.stdio import stdio_server
        from mcp.types import TextContent, Tool
    except ImportError as exc:
        raise RuntimeError("Install MCP support: pip install 'cuad-stlf[mcp]'") from exc

    server = Server("cuad-stlf")

    @server.list_tools()
    async def list_tools() -> list[Tool]:
        return [
            Tool(
                name=t["name"],
                description=t["description"],
                inputSchema=t["inputSchema"],
            )
            for t in mcp_tools_manifest()
        ]

    @server.call_tool()
    async def call_tool(name: str, arguments: dict) -> list[TextContent]:
        result = _dispatch(name, arguments or {})
        return [TextContent(type="text", text=json.dumps(result, indent=2, default=str))]

    async with stdio_server() as (read_stream, write_stream):
        await server.run(read_stream, write_stream, server.create_initialization_options())


def main() -> None:
    asyncio.run(run_stdio_server())


if __name__ == "__main__":
    main()
