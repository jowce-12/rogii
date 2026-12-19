"""MCP servers as tool sources for `claude` and `pi` agents on the gateway.

Each `mcp` catalog entry is installed like any other package, started on first
use, and kept running; every session that may use it shares the one
connection. If the server process dies, the next use starts it again.

Claude sessions call the pool directly. pi runs as its own process, so the
pool is also served to it over streamable HTTP on a loopback-only port
(`McpHttpProxy`); each conversation gets a token that opens only the servers
its user may use.
"""

from __future__ import annotations

import asyncio
import base64
import contextlib
import hashlib
import json
import logging
import secrets
import socket
import threading

from dataclasses import dataclass, field
from typing import Any

import mcp.types as mcp_types
import uvicorn

from mcp import ClientSession, ConnectionClosedError, MCPError, StdioServerParameters
from mcp.client.stdio import stdio_client
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import JSONResponse, Response
from starlette.routing import Route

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
        self.raw_tools: list[dict[str, Any]] = []  # as the server published them, for the HTTP proxy
        self.instructions: str | None = None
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
                    initialized = await session.initialize()
                    self.instructions = getattr(initialized, 'instructions', None)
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
            self.raw_tools += [tool.model_dump(mode='json', by_alias=True, exclude_none=True) for tool in page.tools]
            tools += [
                McpTool(self.agent_id, tool.name, tool.description or tool.title or tool.name, dict(tool.input_schema))
                for tool in page.tools
            ]
            cursor = page.next_cursor
            if not cursor:
                return tools

    async def call(self, name: str, arguments: dict[str, Any]) -> Any:
        """Calls one tool and returns the server's result as is, or an error message (str).

        A dead connection raises `McpUnavailable` so the pool can start the server again.
        """
        session = self.session
        if session is None:
            raise McpUnavailable(f'{self.agent_id} is not running')
        try:
            return await asyncio.wait_for(session.call_tool(name, arguments), self._timeout + 5)
        except TimeoutError:
            return f'{self.agent_id}.{name} did not answer within {self._timeout:g}s'
        except ConnectionClosedError as exc:
            raise McpUnavailable(f'{self.agent_id} closed the connection: {exc}') from exc
        except MCPError as exc:
            return f'{self.agent_id}.{name} failed: {exc}'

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

    async def describe(self, agent_id: str) -> tuple[list[dict[str, Any]], str | None]:
        """The server's tools as it published them, and its instructions."""
        server = await self._server(agent_id, lambda _text: None)
        return list(server.raw_tools), server.instructions

    async def call(self, tool: McpTool, arguments: dict[str, Any]) -> McpResult:
        """Calls a tool for a Claude session."""
        result = await self.call_raw(tool.server, tool.name, arguments)
        return McpResult.error(result) if isinstance(result, str) else McpResult.from_call(result)

    async def call_raw(self, server_id: str, name: str, arguments: dict[str, Any]) -> Any:
        """Calls a tool, starting its server again once if the connection had died.

        Returns the server's result, or an error message (str).
        """
        failure: McpUnavailable | None = None
        for _ in range(2):
            try:
                server = await self._server(server_id, lambda _text: None)
            except McpUnavailable as exc:
                return str(exc)
            try:
                return await server.call(name, arguments)
            except McpUnavailable as exc:
                # The process is gone but its session object is not: drop it so the
                # next attempt starts a fresh server instead of reusing the dead one.
                failure = exc
                logger.warning('%s; starting it again', exc)
                await self._discard(server_id, server)
        return str(failure)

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


# Revisions of MCP whose initialize handshake this proxy answers. The proxy only
# offers tools, so the differences between them do not matter here.
PROXY_PROTOCOL_VERSIONS = ('2025-11-25', '2025-06-18', '2025-03-26', '2024-11-05')


class _QuietServer(uvicorn.Server):
    """A uvicorn server that leaves signal handling to the process's main server."""

    def capture_signals(self) -> contextlib.AbstractContextManager[None]:  # type: ignore[override]
        return contextlib.nullcontext()


class McpHttpProxy:
    """The pool's MCP servers over streamable HTTP, on 127.0.0.1 only, for pi runs.

    A minimal server side of the protocol: initialize, ping, tools/list and
    tools/call, answered with plain JSON (no server-initiated messages). Every
    request must carry the bearer token of a grant, and a grant opens only the
    servers it was issued for.
    """

    def __init__(self, pool: McpPool) -> None:
        self._pool = pool
        self._grants: dict[str, frozenset[str]] = {}  # token digest -> servers
        self._server: _QuietServer | None = None
        self._task: asyncio.Task[None] | None = None
        self.port: int | None = None

    def grant(self, servers: list[str]) -> str:
        """A new token that opens `servers`."""
        token = secrets.token_urlsafe(32)
        self._grants[hashlib.sha256(token.encode()).hexdigest()] = frozenset(servers)
        return token

    def revoke(self, token: str) -> None:
        """Closes a token for good."""
        self._grants.pop(hashlib.sha256(token.encode()).hexdigest(), None)

    def url(self, server_id: str) -> str:
        """Where a granted run reaches one server."""
        assert self.port is not None, 'proxy not started'
        return f'http://127.0.0.1:{self.port}/mcp/{server_id}'

    async def start(self) -> None:
        """Starts serving on a free loopback port (idempotent)."""
        if self._task is not None:
            return
        sock = socket.socket()
        sock.bind(('127.0.0.1', 0))
        self.port = sock.getsockname()[1]
        app = Starlette(routes=[Route('/mcp/{server}', self._handle, methods=['POST', 'GET', 'DELETE'])])
        config = uvicorn.Config(app, lifespan='off', log_level='warning')
        self._server = _QuietServer(config)
        self._task = asyncio.get_running_loop().create_task(self._server.serve(sockets=[sock]))
        while not self._server.started:
            if self._task.done():
                self._task.result()
            await asyncio.sleep(0.01)

    async def stop(self) -> None:
        """Stops serving."""
        if self._server is not None and self._task is not None:
            self._server.should_exit = True
            with contextlib.suppress(asyncio.CancelledError):
                await self._task
        self._server = self._task = None

    async def _handle(self, request: Request) -> Response:
        header = request.headers.get('authorization', '')
        token = header[7:].strip() if header[:7].lower() == 'bearer ' else ''
        allowed = self._grants.get(hashlib.sha256(token.encode()).hexdigest()) if token else None
        if allowed is None:
            return JSONResponse({'error': 'missing or invalid token'}, status_code=401)
        server_id = request.path_params['server']
        if server_id not in allowed:
            return JSONResponse({'error': f'no access to {server_id}'}, status_code=403)
        if request.method != 'POST':
            return Response(status_code=405)  # no server-initiated stream, no sessions to end
        try:
            body = json.loads(await request.body())
        except ValueError:
            return JSONResponse({'jsonrpc': '2.0', 'id': None, 'error': {'code': -32700, 'message': 'parse error'}})
        if isinstance(body, list):
            answers = [answer for item in body if (answer := await self._answer(server_id, item)) is not None]
            return JSONResponse(answers) if answers else Response(status_code=202)
        answer = await self._answer(server_id, body)
        return JSONResponse(answer) if answer is not None else Response(status_code=202)

    async def _answer(self, server_id: str, message: Any) -> dict[str, Any] | None:
        if not isinstance(message, dict) or 'id' not in message:
            return None  # a notification (or a response to us): nothing to answer
        method = message.get('method')
        params = message.get('params') or {}

        def reply(result: Any) -> dict[str, Any]:
            return {'jsonrpc': '2.0', 'id': message['id'], 'result': result}

        def fail(code: int, text: str) -> dict[str, Any]:
            return {'jsonrpc': '2.0', 'id': message['id'], 'error': {'code': code, 'message': text}}

        try:
            if method == 'initialize':
                asked = params.get('protocolVersion')
                tools, instructions = await self._pool.describe(server_id)
                result: dict[str, Any] = {
                    'protocolVersion': asked if asked in PROXY_PROTOCOL_VERSIONS else PROXY_PROTOCOL_VERSIONS[0],
                    'capabilities': {'tools': {'listChanged': False}},
                    'serverInfo': {'name': server_id, 'version': '1'},
                }
                if instructions:
                    result['instructions'] = instructions
                return reply(result)
            if method == 'ping':
                return reply({})
            if method == 'tools/list':
                tools, _ = await self._pool.describe(server_id)
                return reply({'tools': tools})
            if method == 'tools/call':
                arguments = params.get('arguments') or {}
                if not isinstance(params.get('name'), str) or not isinstance(arguments, dict):
                    return fail(-32602, 'tools/call needs a name and an arguments object')
                result = await self._pool.call_raw(server_id, params['name'], arguments)
                if isinstance(result, str):
                    return reply({'content': [{'type': 'text', 'text': result}], 'isError': True})
                return reply(result.model_dump(mode='json', by_alias=True, exclude_none=True))
            return fail(-32601, f'method {method!r} is not offered by this proxy')
        except McpUnavailable as exc:
            return fail(-32603, str(exc))
