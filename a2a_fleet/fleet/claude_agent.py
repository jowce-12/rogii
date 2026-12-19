"""The `claude` agent type: Claude answers, with two kinds of tools.

* The tools of the agent's MCP servers, which run next to the gateway. Calls to
  them happen right away, inside a turn.
* The declared client capabilities, which reach the caller's PC. The session
  runs the tool-use loop one step at a time, so the gateway can pause the A2A
  task while the PC decides whether to answer, and pick the loop up again when
  the answer comes back. The model never sees more of the PC than the PC's own
  policy hands back.
"""

from __future__ import annotations

import base64
import hashlib
import json
import re

from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import Any

from fleet.catalog import AgentSpec
from fleet.mcp_adapter import McpResult, McpTool
from fleet.protocol import CAPABILITIES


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
    name = re.sub(r'[^A-Za-z0-9_-]', '_', f'{tool.server}__{tool.name}')
    if len(name) > 64:
        name = name[:55] + '_' + hashlib.sha256(name.encode()).hexdigest()[:8]
    return name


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
    ) -> None:
        self._agent = agent
        self._client = client
        self._call_mcp = call_mcp
        self._mcp = {mcp_tool_name(tool): tool for tool in mcp_tools or []}
        self._tools: list[dict[str, Any]] = [
            {
                'name': name,
                'description': f'[{tool.server}] {tool.description}'[:1024],
                'input_schema': tool.input_schema,
            }
            for name, tool in self._mcp.items()
        ]
        self._tools += [
            {
                'name': name,
                'description': CAPABILITIES[name].description,
                'strict': True,
                'input_schema': CAPABILITIES[name].input_schema(),
            }
            for name in agent.client_capabilities
        ]
        self._messages: list[dict[str, Any]] = [
            {'role': 'user', 'content': [*_attachment_blocks(files), {'type': 'text', 'text': prompt}]}
        ]
        self._events: list[dict[str, Any]] = []
        self._pending: list[Any] = []  # tool_use blocks still waiting for the PC's answer
        self._results: list[dict[str, Any]] = []
        self._finished = False
        self._turns = 0

    async def next_event(self) -> dict[str, Any]:
        """The next thing to report: progress, output, a capability request, done or error."""
        while not self._events:
            if self._pending:
                call = self._pending[0]
                return {'type': 'capability_request', 'id': call.id, 'capability': call.name, 'args': call.input}
            if self._finished:
                return {'type': 'done'}
            await self._turn()
        return self._events.pop(0)

    async def provide(self, request_id: str, result: dict[str, Any], files: list[dict[str, Any]]) -> None:
        """Hands the PC's answer to the model as the matching tool result."""
        call = self._pending.pop(0)
        if call.id != request_id:
            raise RuntimeError(f'answer for {request_id} arrived while waiting for {call.id}')
        if result.get('ok'):
            content: list[dict[str, Any]] = [
                {'type': 'text', 'text': json.dumps(result.get('result'), ensure_ascii=False)}
            ]
            content += [
                _image_block(Path(item['path']).read_bytes(), item['media_type'])
                for item in files
                if item['media_type'] in IMAGE_TYPES
            ]
            self._results.append({'type': 'tool_result', 'tool_use_id': call.id, 'content': content})
        else:
            self._results.append(
                {
                    'type': 'tool_result',
                    'tool_use_id': call.id,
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
            **({'tools': self._tools} if self._tools else {}),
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
            # MCP tools run here and now; the PC's capabilities wait for the PC, one at a time.
            for call in calls:
                if call.name in self._mcp or call.name not in self._agent.client_capabilities:
                    self._results.append(await self._run_mcp(call))
            self._pending = [call for call in calls if call.name in self._agent.client_capabilities]
            if not self._pending:
                self._messages.append({'role': 'user', 'content': self._results})
                self._results = []
            return
        if text:
            self._events.append({'type': 'output', 'text': text})
        self._finished = True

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
