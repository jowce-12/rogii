"""The `claude` agent type: Claude answers, with three kinds of tools.

* The tools of the agent's MCP servers that run next to the gateway. Calls to
  them happen right away, inside a turn.
* The tools of its MCP servers that run on the caller's PC, and the declared
  client capabilities. Both reach the PC: the session runs the tool-use loop
  one step at a time, so the gateway can pause the A2A task while the PC
  decides whether to answer, and pick the loop up again when the answer comes
  back. The model never sees more of the PC than the PC's own policy hands back.

Before the first turn, the session asks the PC for the tool lists of the MCP
servers there (which also installs them on first use, with the person's consent).
"""

from __future__ import annotations

import base64
import json

from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import Any

import mcp.types as mcp_types

from fleet.catalog import AgentSpec
from fleet.mcp_adapter import McpResult, McpTool
from fleet.protocol import CAPABILITIES, MCP_CALL, MCP_TOOLS
from fleet.protocol import mcp_tool_name as _exposed_name


MAX_TURNS = 20
MAX_ATTACHMENT_TEXT = 200_000
IMAGE_TYPES = ('image/png', 'image/jpeg', 'image/gif', 'image/webp')

DEFAULT_SYSTEM = """\
You help the user with questions about their work and their own PC. Tools whose \
names start with a server name and two underscores query systems next to you. \
The other tools reach the user's PC, which decides by its own rules whether to \
answer and may ask the user first. A call that comes back as an error was \
refused or failed: do not retry it in another form, answer with what you have \
and say what you could not check. Keep the answer short and concrete."""

CallMcp = Callable[[McpTool, dict[str, Any]], Awaitable[McpResult]]


def mcp_tool_name(tool: McpTool) -> str:
    """The name Claude sees for an MCP tool: server__tool, within the API's naming rules."""
    return _exposed_name(tool.server, tool.name)


def _attachment_blocks(files: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Content blocks for files the caller attached to the request."""
    blocks: list[dict[str, Any]] = []
    for item in files:
        data = Path(item['path']).read_bytes()
        if item['media_type'] in IMAGE_TYPES:
            blocks.append(_image_block(data, item['media_type']))
            continue
        text = data[:MAX_ATTACHMENT_TEXT].decode('utf-8', 'replace') if b'\x00' not in data[:8192] else None
        body = text if text is not None else f'(binary file, {len(data)} bytes, not shown)'
        blocks.append({'type': 'text', 'text': f'Attached file {item["name"]}:\n{body}'})
    return blocks


def _image_block(data: bytes, media_type: str) -> dict[str, Any]:
    return {
        'type': 'image',
        'source': {'type': 'base64', 'media_type': media_type, 'data': base64.b64encode(data).decode('ascii')},
    }


class ClaudeSession:
    """One request to a `claude` agent, driven step by step by the gateway."""

    def __init__(
        self,
        agent: AgentSpec,
        prompt: str,
        files: list[dict[str, Any]],
        client: Any,
        mcp_tools: list[McpTool] | None = None,
        call_mcp: CallMcp | None = None,
        client_mcp: list[str] | None = None,
    ) -> None:
        self._agent = agent
        self._client = client
        self._call_mcp = call_mcp
        self._mcp = {mcp_tool_name(tool): tool for tool in mcp_tools or []}  # next to the gateway
        self._pc_mcp: dict[str, McpTool] = {}  # on the PC, filled in by the discovery below
        self._discover = list(client_mcp or [])  # PC MCP servers whose tools are not known yet
        self._messages: list[dict[str, Any]] = [
            {'role': 'user', 'content': [*_attachment_blocks(files), {'type': 'text', 'text': prompt}]}
        ]
        self._events: list[dict[str, Any]] = []
        # Calls waiting for the PC, in order: (tool_use id, request name, arguments).
        self._pending: list[tuple[str, str, dict[str, Any]]] = []
        self._results: list[dict[str, Any]] = []
        self._finished = False
        self._turns = 0

    async def next_event(self) -> dict[str, Any]:
        """The next thing to report: progress, output, a capability request, done or error."""
        while not self._events:
            if self._discover:
                server = self._discover[0]
                return {'type': 'capability_request', 'id': f'tools:{server}', 'capability': MCP_TOOLS,
                        'args': {'server': server}}  # fmt: skip
            if self._pending:
                request_id, name, args = self._pending[0]
                return {'type': 'capability_request', 'id': request_id, 'capability': name, 'args': args}
            if self._finished:
                return {'type': 'done'}
            await self._turn()
        return self._events.pop(0)

    async def provide(self, request_id: str, result: dict[str, Any], files: list[dict[str, Any]]) -> None:
        """Hands the PC's answer to the model as the matching tool result."""
        if self._discover and request_id == f'tools:{self._discover[0]}':
            self._learn_tools(self._discover.pop(0), result)
            return
        call_id, name, _ = self._pending.pop(0)
        if call_id != request_id:
            raise RuntimeError(f'answer for {request_id} arrived while waiting for {call_id}')
        if name == MCP_CALL:
            self._results.append(self._pc_mcp_result(call_id, result))
        elif result.get('ok'):
            content: list[dict[str, Any]] = [
                {'type': 'text', 'text': json.dumps(result.get('result'), ensure_ascii=False)}
            ]
            content += [
                _image_block(Path(item['path']).read_bytes(), item['media_type'])
                for item in files
                if item['media_type'] in IMAGE_TYPES
            ]
            self._results.append({'type': 'tool_result', 'tool_use_id': call_id, 'content': content})
        else:
            self._results.append(
                {
                    'type': 'tool_result',
                    'tool_use_id': call_id,
                    'content': f'Refused or failed on the PC: {result.get("error")}',
                    'is_error': True,
                }
            )
        if not self._pending:
            # Every result of one turn goes back together, in one user message.
            self._messages.append({'role': 'user', 'content': self._results})
            self._results = []

    async def ask(self, prompt: str, files: list[dict[str, Any]]) -> None:
        """A follow-up in the same conversation: the earlier turns stay in the history."""
        if self._pending or self._results:
            raise RuntimeError('the previous turn has not finished')
        self._messages.append({'role': 'user', 'content': [*_attachment_blocks(files), {'type': 'text', 'text': prompt}]})
        self._events.clear()
        self._finished = False
        self._turns = 0

    async def close(self) -> None:
        """Nothing to release: the conversation lives in memory only."""

    async def _turn(self) -> None:
        self._turns += 1
        if self._turns > MAX_TURNS:
            self._events.append({'type': 'error', 'message': f'no answer within {MAX_TURNS} model turns'})
            return
        response = await self._client.beta.messages.create(
            model=self._agent.model,
            max_tokens=16000,
            system=self._agent.system or DEFAULT_SYSTEM,
            thinking={'type': 'adaptive'},
            output_config={'effort': 'medium'},
            # If a safety classifier declines, the API retries on the fallback
            # model Anthropic recommends instead of returning a refusal.
            betas=['server-side-fallback-2026-07-01'],
            fallbacks='default',
            messages=self._messages,
            **({'tools': tools} if (tools := self._tool_definitions()) else {}),
        )
        if response.stop_reason == 'refusal':
            self._events.append({'type': 'error', 'message': 'the model declined this request'})
            return
        if response.stop_reason == 'max_tokens':
            self._events.append({'type': 'error', 'message': 'the model ran out of output tokens'})
            return
        self._messages.append({'role': 'assistant', 'content': response.content})
        if response.stop_reason == 'pause_turn':
            return
        text = ''.join(block.text for block in response.content if block.type == 'text').strip()
        calls = [block for block in response.content if block.type == 'tool_use']
        if response.stop_reason == 'tool_use' and calls:
            if text:
                self._events.append({'type': 'progress', 'text': text})
            # MCP tools next to the gateway run here and now; anything on the PC waits for the PC, one at a time.
            for call in calls:
                arguments = call.input if isinstance(call.input, dict) else {}
                if call.name in self._pc_mcp:
                    tool = self._pc_mcp[call.name]
                    self._pending.append((call.id, MCP_CALL, {'server': tool.server, 'tool': tool.name, 'arguments': arguments}))
                elif call.name in self._agent.client_capabilities and call.name not in self._mcp:
                    self._pending.append((call.id, call.name, arguments))
                else:
                    self._results.append(await self._run_mcp(call))
            if not self._pending:
                self._messages.append({'role': 'user', 'content': self._results})
                self._results = []
            return
        if text:
            self._events.append({'type': 'output', 'text': text})
        self._finished = True

    def _tool_definitions(self) -> list[dict[str, Any]]:
        tools = [
            {'name': name, 'description': f'[{tool.server}] {tool.description}'[:1024], 'input_schema': tool.input_schema}
            for name, tool in self._mcp.items()
        ]
        tools += [
            {
                'name': name,
                'description': f"[{tool.server}, on the user's PC] {tool.description}"[:1024],
                'input_schema': tool.input_schema,
            }
            for name, tool in self._pc_mcp.items()
        ]
        tools += [
            {
                'name': name,
                'description': CAPABILITIES[name].description,
                'strict': True,
                'input_schema': CAPABILITIES[name].input_schema(),
            }
            for name in self._agent.client_capabilities
        ]
        return tools

    def _learn_tools(self, server: str, result: dict[str, Any]) -> None:
        if not result.get('ok'):
            self._events.append({'type': 'progress', 'text': f'{server} is not available on this PC: {result.get("error")}'})
            return
        for raw in (result.get('result') or {}).get('tools') or []:
            if not isinstance(raw, dict) or not isinstance(raw.get('name'), str):
                continue
            schema = raw.get('inputSchema') if isinstance(raw.get('inputSchema'), dict) else {'type': 'object'}
            tool = McpTool(server, raw['name'], str(raw.get('description') or raw['name']), schema)
            self._pc_mcp[mcp_tool_name(tool)] = tool

    def _pc_mcp_result(self, call_id: str, result: dict[str, Any]) -> dict[str, Any]:
        if result.get('ok'):
            try:
                outcome = McpResult.from_call(mcp_types.CallToolResult.model_validate((result.get('result') or {}).get('result')))
            except ValueError as exc:
                outcome = McpResult.error(f'the PC sent an unreadable result: {exc}')
        else:
            outcome = McpResult.error(f'Refused or failed on the PC: {result.get("error")}')
        block: dict[str, Any] = {'type': 'tool_result', 'tool_use_id': call_id, 'content': outcome.claude_content()}
        if outcome.is_error:
            block['is_error'] = True
        return block

    async def _run_mcp(self, call: Any) -> dict[str, Any]:
        tool = self._mcp.get(call.name)
        if tool is None or self._call_mcp is None:
            return {'type': 'tool_result', 'tool_use_id': call.id, 'content': f'unknown tool {call.name}', 'is_error': True}
        self._events.append({'type': 'progress', 'text': f'asking {tool.server}: {tool.name}'})
        arguments = call.input if isinstance(call.input, dict) else {}
        result = await self._call_mcp(tool, arguments)
        block: dict[str, Any] = {'type': 'tool_result', 'tool_use_id': call.id, 'content': result.claude_content()}
        if result.is_error:
            block['is_error'] = True
        return block
