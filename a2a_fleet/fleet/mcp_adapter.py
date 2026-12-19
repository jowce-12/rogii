"""MCP servers as tool sources for `claude` agents on the gateway.

Each `mcp` catalog entry is installed like any other package, started on first
use, and kept running; every Claude session that may use it shares the one
connection. If the server process dies, the next use starts it again.
"""

from __future__ import annotations

import asyncio
import base64
import contextlib
import json
import logging
import threading

from dataclasses import dataclass, field
from typing import Any

import mcp.types as mcp_types

from mcp import ClientSession, ConnectionClosedError, MCPError, StdioServerParameters
from mcp.client.stdio import stdio_client

from fleet.installer import Progress
from fleet.runtime import AgentHost


logger = logging.getLogger('fleet.mcp')

STARTUP_TIMEOUT = 30.0
IMAGE_TYPES = ('image/png', 'image/jpeg', 'image/gif', 'image/webp')


class McpUnavailable(RuntimeError):
    """The MCP server could not be started or stopped answering."""


@dataclass(frozen=True)
class McpTool:
    """One tool of one MCP server."""

    server: str
    name: str
    description: str
    input_schema: dict[str, Any]


@dataclass
class McpResult:
    """A tool call's outcome, reduced to what a model can read."""

    texts: list[str] = field(default_factory=list)
    images: list[tuple[bytes, str]] = field(default_factory=list)
    is_error: bool = False

    @classmethod
    def error(cls, message: str) -> McpResult:
        """A failed call."""
        return cls(texts=[message], is_error=True)

    @classmethod
    def from_call(cls, result: Any) -> McpResult:
        """Converts a CallToolResult; anything else (such as a request for input) counts as an error."""
        if not isinstance(result, mcp_types.CallToolResult):
            return cls.error(f'the server answered with {type(result).__name__}, which this gateway does not handle')
        out = cls(is_error=bool(result.is_error))
        for item in result.content:
            if isinstance(item, mcp_types.TextContent):
                out.texts.append(item.text)
            elif isinstance(item, mcp_types.ImageContent) and item.mime_type in IMAGE_TYPES:
                out.images.append((base64.b64decode(item.data), item.mime_type))
            elif isinstance(item, mcp_types.EmbeddedResource) and isinstance(
                item.resource, mcp_types.TextResourceContents
            ):
                out.texts.append(f'[{item.resource.uri}]\n{item.resource.text}')
            elif isinstance(item, mcp_types.ResourceLink):
                out.texts.append(f'[resource link] {item.name}: {item.uri}')
            else:
                out.texts.append(f'[{getattr(item, "type", type(item).__name__)} content not shown]')
        if not out.texts and result.structured_content is not None:
            out.texts.append(json.dumps(result.structured_content, ensure_ascii=False))
        return out

    def claude_content(self) -> list[dict[str, Any]]:
        """Content blocks for a Claude tool_result."""
        blocks: list[dict[str, Any]] = [{'type': 'text', 'text': text} for text in self.texts if text]
        blocks += [
            {
                'type': 'image',
                'source': {'type': 'base64', 'media_type': media_type, 'data': base64.b64encode(data).decode('ascii')},
            }
            for data, media_type in self.images
        ]
        return blocks or [{'type': 'text', 'text': '(no content)'}]


class McpServer:
    """One running MCP server process and its client session, owned by a single task."""

    def __init__(self, agent_id: str, argv: list[str], cwd: str, log_path: str, timeout: float) -> None:
        self.agent_id = agent_id
        self._params = StdioServerParameters(command=argv[0], args=argv[1:], cwd=cwd)
        self._log_path = log_path
        self._timeout = timeout
        self._ready = asyncio.Event()
        self._stop = asyncio.Event()
        self._task: asyncio.Task[None] | None = None
        self.session: ClientSession | None = None
        self.tools: list[McpTool] = []
        self.error: BaseException | None = None

    @property
    def alive(self) -> bool:
        """Whether the session is up."""
        return self.session is not None and self._task is not None and not self._task.done()

    async def start(self) -> None:
        """Starts the server and waits until its tools are listed."""
        self._task = asyncio.get_running_loop().create_task(self._run())
        try:
            await asyncio.wait_for(self._ready.wait(), STARTUP_TIMEOUT)
        except TimeoutError:
            await self.stop()
            raise McpUnavailable(f'{self.agent_id} did not start within {STARTUP_TIMEOUT:g}s') from None
        if not self.alive:
            raise McpUnavailable(f'{self.agent_id} could not be started: {self.error!r}')

    async def _run(self) -> None:
        # stdio_client must be entered and left in the same task, so this task owns it.
        try:
            with open(self._log_path, 'a', encoding='utf-8') as errlog:
                async with (
                    stdio_client(self._params, errlog=errlog) as (read, write),
                    ClientSession(read, write, read_timeout_seconds=self._timeout) as session,
                ):
                    await session.initialize()
                    self.tools = await self._list_tools(session)
                    self.session = session
                    self._ready.set()
                    await self._stop.wait()
        except asyncio.CancelledError:
            raise
        except BaseException as exc:  # noqa: BLE001 - reported to whoever waits on start()
            self.error = exc
            logger.warning('%s stopped: %r', self.agent_id, exc)
        finally:
            self.session = None
            self._ready.set()

    async def _list_tools(self, session: ClientSession) -> list[McpTool]:
        tools: list[McpTool] = []
        cursor: str | None = None
        while True:
            params = mcp_types.PaginatedRequestParams(cursor=cursor) if cursor else None
            page = await session.list_tools(params=params)
            tools += [
                McpTool(self.agent_id, tool.name, tool.description or tool.title or tool.name, dict(tool.input_schema))
                for tool in page.tools
            ]
            cursor = page.next_cursor
            if not cursor:
                return tools

    async def call(self, name: str, arguments: dict[str, Any]) -> McpResult:
        """Calls one tool. Protocol errors come back as error results; a dead connection raises."""
        session = self.session
        if session is None:
            raise McpUnavailable(f'{self.agent_id} is not running')
        try:
            result = await asyncio.wait_for(session.call_tool(name, arguments), self._timeout + 5)
        except TimeoutError:
            return McpResult.error(f'{self.agent_id}.{name} did not answer within {self._timeout:g}s')
        except ConnectionClosedError as exc:
            raise McpUnavailable(f'{self.agent_id} closed the connection: {exc}') from exc
        except MCPError as exc:
            return McpResult.error(f'{self.agent_id}.{name} failed: {exc}')
        return McpResult.from_call(result)

    async def stop(self) -> None:
        """Ends the session, which stops the server process."""
        self._stop.set()
        if self._task is not None:
            try:
                await asyncio.wait_for(asyncio.shield(self._task), 10)
            except TimeoutError:
                self._task.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await self._task


class McpPool:
    """The MCP servers of one host, started on demand and shared."""

    def __init__(self, host: AgentHost) -> None:
        self._host = host
        self._servers: dict[str, McpServer] = {}
        self._locks: dict[str, asyncio.Lock] = {}

    async def _server(self, agent_id: str, progress: Progress) -> McpServer:
        lock = self._locks.setdefault(agent_id, asyncio.Lock())
        async with lock:
            server = self._servers.get(agent_id)
            if server is not None and server.alive:
                return server
            if server is not None:
                await server.stop()
            await asyncio.to_thread(self._host.ensure, agent_id, progress, threading.Event())
            argv, cwd = self._host.server_command(agent_id)
            spec = self._host.catalog.get(agent_id)
            log_path = str(self._host.root / 'logs' / f'{agent_id}.log')
            server = McpServer(agent_id, argv, str(cwd), log_path, spec.timeout_sec)
            self._servers[agent_id] = server
            await server.start()
            logger.info('%s started with %d tools', agent_id, len(server.tools))
            return server

    async def tools(self, agent_id: str, progress: Progress) -> list[McpTool]:
        """The tools of an MCP server, starting (and if needed installing) it first."""
        return list((await self._server(agent_id, progress)).tools)

    async def call(self, tool: McpTool, arguments: dict[str, Any]) -> McpResult:
        """Calls a tool, starting its server again once if the connection had died."""
        failure: McpUnavailable | None = None
        for _ in range(2):
            try:
                server = await self._server(tool.server, lambda _text: None)
            except McpUnavailable as exc:
                return McpResult.error(str(exc))
            try:
                return await server.call(tool.name, arguments)
            except McpUnavailable as exc:
                # The process is gone but its session object is not: drop it so the
                # next attempt starts a fresh server instead of reusing the dead one.
                failure = exc
                logger.warning('%s; starting it again', exc)
                await self._discard(tool.server, server)
        return McpResult.error(str(failure))

    async def _discard(self, agent_id: str, server: McpServer) -> None:
        async with self._locks.setdefault(agent_id, asyncio.Lock()):
            if self._servers.get(agent_id) is server:
                del self._servers[agent_id]
        await server.stop()

    async def close(self) -> None:
        """Stops every server."""
        for server in list(self._servers.values()):
            await server.stop()
        self._servers.clear()
