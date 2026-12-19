"""MCP server that gives a pi agent the caller's PC, through the gateway.

The gateway starts one per request, as an entry in that run's MCP config; pi
starts the process. Each tool call travels over a loopback connection to the
gateway, which asks the caller's PC exactly as it does for other agents (the
PC's policy, folder scope, and the person's consent) and sends back the answer.

Configuration comes from the environment the gateway sets:
    FLEET_BRIDGE_PORT          loopback port of this run's channel
    FLEET_BRIDGE_TOKEN         secret that proves the call comes from this run
    FLEET_BRIDGE_CAPABILITIES  comma-separated capabilities the agent declared
"""

from __future__ import annotations

import asyncio
import json
import os
import uuid

from typing import Any

from mcp.server.mcpserver import Image, MCPServer
from mcp.server.mcpserver.exceptions import ToolError

from fleet.protocol import CAPABILITIES, PI_BRIDGE_SERVER


server = MCPServer(
    PI_BRIDGE_SERVER,
    instructions="Tools that look at the user's own PC. The PC decides whether to answer and may ask the user first.",
)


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
        raise ToolError('the gateway closed the request')
    answer = json.loads(line)
    if not answer.get('ok'):
        raise ToolError(f'refused or failed on the PC: {answer.get("error")}')
    return answer


async def system_info() -> dict:
    return (await _ask_pc('system_info', {}))['result']


async def list_roots() -> dict:
    return (await _ask_pc('list_roots', {}))['result']


async def disk_usage(path: str) -> dict:
    return (await _ask_pc('disk_usage', {'path': path}))['result']


async def list_dir(path: str, limit: int = 20) -> dict:
    return (await _ask_pc('list_dir', {'path': path, 'limit': limit}))['result']


async def read_file(path: str, max_bytes: int = 65536, from_end: bool = False) -> dict:
    return (await _ask_pc('read_file', {'path': path, 'max_bytes': max_bytes, 'from_end': from_end}))['result']


async def screenshot() -> Image:
    answer = await _ask_pc('screenshot', {})
    images = [item for item in answer.get('files', []) if item['media_type'] == 'image/png']
    if not images:
        raise ToolError('the PC sent no image')
    return Image(path=images[0]['path'])


TOOLS = {
    'system_info': system_info,
    'list_roots': list_roots,
    'disk_usage': disk_usage,
    'list_dir': list_dir,
    'read_file': read_file,
    'screenshot': screenshot,
}


def main() -> None:
    """Registers the declared capabilities as tools and serves them over stdio."""
    declared = [name for name in os.environ.get('FLEET_BRIDGE_CAPABILITIES', '').split(',') if name]
    for name in declared:
        if name not in TOOLS or name not in CAPABILITIES:
            raise SystemExit(f'unknown capability {name!r}')
        server.tool(name=name, description=CAPABILITIES[name].description)(TOOLS[name])
    server.run()


if __name__ == '__main__':
    main()
