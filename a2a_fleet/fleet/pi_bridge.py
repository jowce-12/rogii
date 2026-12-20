"""MCP server that gives a pi agent the caller's PC, through the gateway.

The gateway starts one per conversation, as an entry in that run's MCP config;
pi starts the process. It offers two kinds of tools:

* the client capabilities the agent declared (list_dir, read_file, ...);
* the tools of the agent's MCP servers that run on the caller's PC, under
  `<server>__<tool>` names, with the schemas those servers published.

Each call travels over a loopback connection to the gateway, which asks the
caller's PC exactly as it does for other agents (the PC's policy, folder scope,
and the person's consent) and sends back the answer.

Configuration comes from the environment the gateway sets:
    FLEET_BRIDGE_PORT          loopback port of this conversation's channel
    FLEET_BRIDGE_TOKEN         secret that proves the call comes from this conversation
    FLEET_BRIDGE_CAPABILITIES  comma-separated capabilities the agent declared
    FLEET_BRIDGE_PC_TOOLS      JSON file listing the PC's MCP tools (may be absent)
"""

from __future__ import annotations

import asyncio
import base64
import json
import os
import uuid

from pathlib import Path
from typing import Any

import mcp.types as types

from mcp.server.lowlevel import Server
from mcp.server.stdio import stdio_server

from fleet.protocol import CAPABILITIES, MCP_CALL, PI_BRIDGE_SERVER, mcp_tool_name


class Refused(Exception):
    """The PC (or the gateway) did not answer the call."""


async def _ask_pc(capability: str, args: dict[str, Any]) -> dict[str, Any]:
    """Sends one request to the gateway and waits, as long as it takes, for the PC's answer."""
    reader, writer = await asyncio.open_connection('127.0.0.1', int(os.environ['FLEET_BRIDGE_PORT']))
    try:
        request = {
            'token': os.environ['FLEET_BRIDGE_TOKEN'],
            'id': uuid.uuid4().hex,
            'capability': capability,
            'args': args,
        }
        writer.write(json.dumps(request).encode('ascii') + b'\n')
        await writer.drain()
        line = await reader.readline()
    finally:
        writer.close()
    if not line:
        raise Refused('the gateway closed the request')
    answer = json.loads(line)
    if not answer.get('ok'):
        raise Refused(f'refused or failed on the PC: {answer.get("error")}')
    return answer


def _text(value: str, error: bool = False) -> types.CallToolResult:
    return types.CallToolResult(content=[types.TextContent(type='text', text=value)], is_error=error)


def build_server(capabilities: list[str], pc_tools: list[dict[str, Any]]) -> Server:
    """The bridge's MCP server for this conversation's capabilities and PC tools."""
    tools = [
        types.Tool(name=name, description=CAPABILITIES[name].description, input_schema=CAPABILITIES[name].input_schema())
        for name in capabilities
    ]
    routes: dict[str, tuple[str, str]] = {}
    for item in pc_tools:
        name = mcp_tool_name(item['server'], item['name'])
        routes[name] = (item['server'], item['name'])
        schema = item.get('inputSchema') if isinstance(item.get('inputSchema'), dict) else {'type': 'object'}
        description = f"[{item['server']}, on the user's PC] {item.get('description') or item['name']}"
        tools.append(types.Tool(name=name, description=description[:1024], input_schema=schema))

    async def list_tools(_ctx: Any, _params: Any) -> types.ListToolsResult:
        return types.ListToolsResult(tools=tools)

    async def call_tool(_ctx: Any, params: types.CallToolRequestParams) -> types.CallToolResult:
        arguments = params.arguments or {}
        try:
            if params.name in routes:
                server, tool = routes[params.name]
                answer = await _ask_pc(MCP_CALL, {'server': server, 'tool': tool, 'arguments': arguments})
                return types.CallToolResult.model_validate((answer.get('result') or {}).get('result'))
            if params.name in capabilities:
                answer = await _ask_pc(params.name, arguments)
                content: list[Any] = [types.TextContent(type='text', text=json.dumps(answer.get('result'), ensure_ascii=False))]
                for item in answer.get('files') or []:
                    if str(item.get('media_type', '')).startswith('image/'):
                        data = base64.b64encode(Path(item['path']).read_bytes()).decode('ascii')
                        content.append(types.ImageContent(type='image', data=data, mime_type=item['media_type']))
                return types.CallToolResult(content=content)
            return _text(f'unknown tool {params.name}', error=True)
        except (Refused, OSError, ValueError) as exc:
            return _text(str(exc), error=True)

    return Server(
        PI_BRIDGE_SERVER,
        instructions="Tools that reach the user's own PC. The PC decides whether to answer and may ask the user first.",
        on_list_tools=list_tools,
        on_call_tool=call_tool,
    )


async def _serve(server: Server) -> None:
    async with stdio_server() as (read, write):
        await server.run(read, write, server.create_initialization_options())


def main() -> None:
    """Serves this conversation's PC tools over stdio."""
    capabilities = [name for name in os.environ.get('FLEET_BRIDGE_CAPABILITIES', '').split(',') if name]
    for name in capabilities:
        if name not in CAPABILITIES:
            raise SystemExit(f'unknown capability {name!r}')
    tools_file = os.environ.get('FLEET_BRIDGE_PC_TOOLS')
    pc_tools = json.loads(Path(tools_file).read_text(encoding='utf-8')) if tools_file else []
    asyncio.run(_serve(build_server(capabilities, pc_tools)))


if __name__ == '__main__':
    main()
