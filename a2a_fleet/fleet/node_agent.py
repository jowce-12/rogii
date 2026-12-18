"""The node agent: an A2A server that runs on each machine and manages its tools.

A request is one user message holding a data part:

    {"action": "ensure", "tool": "mini-llm", "params": {"model": "mini-1"}}

Actions: catalog, status, install, uninstall, start, stop, ensure, invoke.
Every request becomes an A2A task. Progress arrives as status updates, the
outcome as a data artifact named `result`, and a tool's reply as a streamed
text artifact named `output`.
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import hmac
import ipaddress
import logging
import secrets
import socket
import threading

from collections.abc import AsyncIterator, Callable
from pathlib import Path
from typing import Any

import uvicorn

from a2a.helpers import (
    get_data_parts,
    new_data_part,
    new_task_from_user_message,
    new_text_part,
)
from a2a.server.agent_execution import AgentExecutor, RequestContext
from a2a.server.events import EventQueue
from a2a.server.request_handlers import DefaultRequestHandler
from a2a.server.routes import create_agent_card_routes, create_jsonrpc_routes
from a2a.server.tasks import InMemoryTaskStore, TaskUpdater
from a2a.types import (
    AgentCapabilities,
    AgentCard,
    AgentInterface,
    AgentSkill,
    HTTPAuthSecurityScheme,
    SecurityRequirement,
    SecurityScheme,
    StringList,
    TaskState,
)
from a2a.utils.constants import AGENT_CARD_WELL_KNOWN_PATH, TransportProtocol
from starlette.applications import Starlette
from starlette.middleware import Middleware
from starlette.responses import JSONResponse
from starlette.types import ASGIApp, Receive, Scope, Send

from fleet.adapters import AdapterError
from fleet.catalog import Catalog, CatalogError, load_catalog
from fleet.installer import InstallError
from fleet.runtime import NodeRuntime, OperationError


logger = logging.getLogger('fleet.node')

AUTH_SCHEME = 'bearer'
ACTIONS = ('catalog', 'status', 'install', 'uninstall', 'start', 'stop', 'ensure', 'invoke')
SKILLS = {
    'catalog': 'List the tools this node is allowed to install, with their parameters.',
    'status': 'Report which tools are installed and which are running.',
    'install': 'Download, verify and install a catalog tool.',
    'uninstall': 'Stop and remove a tool.',
    'start': 'Start an installed server tool and wait for its health check.',
    'stop': 'Stop a running server tool.',
    'ensure': 'Install a tool if needed and, for a server tool, start it.',
    'invoke': 'Send a prompt to an installed tool and stream back its reply.',
}


class BadRequest(ValueError):
    """The message is not a request this agent understands."""


def parse_request(parts: Any) -> dict[str, Any]:
    """Extracts the request object from a message's parts."""
    data = get_data_parts(parts)
    if len(data) != 1 or not isinstance(data[0], dict):
        raise BadRequest(
            'send exactly one data part, e.g. {"action": "status"}; '
            f'actions: {", ".join(ACTIONS)}'
        )
    request = data[0]
    if request.get('action') not in ACTIONS:
        raise BadRequest(
            f'unknown action {request.get("action")!r}; actions: {", ".join(ACTIONS)}'
        )
    return request


class FleetExecutor(AgentExecutor):
    """Maps A2A requests onto `NodeRuntime` operations."""

    def __init__(self, runtime: NodeRuntime) -> None:
        self._runtime = runtime
        # Requests parked in input-required, waiting for the operator's answer.
        self._awaiting_approval: dict[str, dict[str, Any]] = {}

    async def execute(self, context: RequestContext, event_queue: EventQueue) -> None:
        """Handles one incoming message: a new request, or the answer to an approval question."""
        assert context.message is not None
        assert context.task_id is not None
        assert context.context_id is not None
        updater = TaskUpdater(event_queue, context.task_id, context.context_id)

        def say(text: str) -> Any:
            return updater.new_agent_message([new_text_part(text)])

        parked = self._awaiting_approval.pop(context.task_id, None)
        if parked is not None:
            answers = get_data_parts(context.message.parts)
            if not (answers and isinstance(answers[0], dict) and answers[0].get('approve') is True):
                await updater.reject(say('not approved by the operator'))
                return
            request = parked
        else:
            if context.current_task is None:
                await event_queue.enqueue_event(new_task_from_user_message(context.message))
            try:
                request = parse_request(context.message.parts)
                if request['action'] not in ('catalog', 'status') and self._runtime.needs_approval(
                    request['action'], request.get('tool')
                ):
                    tool = self._runtime.catalog.get(request['tool'])
                    self._awaiting_approval[context.task_id] = request
                    await updater.requires_input(
                        say(
                            f'Installing {tool.id} {tool.version} needs approval. '
                            'Reply on this task with {"approve": true} to continue.'
                        )
                    )
                    return
            except (BadRequest, CatalogError) as exc:
                await updater.reject(say(str(exc)))
                return

        await updater.start_work()
        cancel = threading.Event()
        try:
            result = await self._run(request, updater, cancel)
        except asyncio.CancelledError:
            cancel.set()
            raise
        except (BadRequest, CatalogError) as exc:
            await updater.reject(say(str(exc)))
            return
        except (InstallError, OperationError, AdapterError) as exc:
            logger.warning('%s failed: %s', request['action'], exc)
            await updater.failed(say(str(exc)))
            return
        await updater.add_artifact([new_data_part(result)], name='result')
        await updater.complete()

    async def cancel(self, context: RequestContext, event_queue: EventQueue) -> None:
        """Marks the task cancelled; a running download notices through its cancel flag."""
        assert context.task_id is not None
        assert context.context_id is not None
        self._awaiting_approval.pop(context.task_id, None)
        await TaskUpdater(event_queue, context.task_id, context.context_id).cancel()

    async def _run(
        self, request: dict[str, Any], updater: TaskUpdater, cancel: threading.Event
    ) -> dict[str, Any]:
        loop = asyncio.get_running_loop()
        runtime = self._runtime
        action, tool, params = request['action'], request.get('tool'), request.get('params')

        def progress(text: str) -> None:
            """Called from the worker thread; blocks until the update is queued, so order holds."""
            if cancel.is_set():
                return
            message = updater.new_agent_message([new_text_part(text)])
            asyncio.run_coroutine_threadsafe(
                updater.update_status(TaskState.TASK_STATE_WORKING, message=message), loop
            ).result(timeout=30)

        def stream_reply() -> dict[str, Any]:
            artifact_id = secrets.token_hex(8)
            sent = 0
            held: str | None = None

            def emit(text: str, last: bool) -> None:
                nonlocal sent
                asyncio.run_coroutine_threadsafe(
                    updater.add_artifact(
                        [new_text_part(text)],
                        artifact_id=artifact_id,
                        name='output',
                        append=sent > 0,
                        last_chunk=last,
                    ),
                    loop,
                ).result(timeout=30)
                sent += 1

            chars = 0
            # One chunk is held back so that the final one can be flagged as last.
            for chunk in runtime.invoke(tool, request.get('prompt'), params):
                if cancel.is_set():
                    break
                if not chunk:
                    continue
                if held is not None:
                    emit(held, last=False)
                held = chunk
                chars += len(chunk)
            if held is not None and not cancel.is_set():
                emit(held, last=True)
            return {'tool': tool, 'output_chars': chars}

        operations: dict[str, Callable[[], dict[str, Any]]] = {
            'catalog': runtime.describe_catalog,
            'status': runtime.status,
            'install': lambda: runtime.install(tool, progress, cancel),
            'uninstall': lambda: runtime.uninstall(tool, progress),
            'start': lambda: runtime.start(tool, params, progress),
            'stop': lambda: runtime.stop(tool, progress),
            'ensure': lambda: runtime.ensure(tool, params, progress, cancel),
            'invoke': stream_reply,
        }
        return await asyncio.to_thread(operations[action])


class BearerAuthMiddleware:
    """Rejects any request without the node's bearer token, except the public agent card."""

    def __init__(self, app: ASGIApp, token: str, public_paths: frozenset[str]) -> None:
        self._app = app
        self._expected = f'Bearer {token}'.encode()
        self._public_paths = public_paths

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope['type'] != 'http' or scope['path'] in self._public_paths:
            await self._app(scope, receive, send)
            return
        supplied = dict(scope['headers']).get(b'authorization', b'')
        if not hmac.compare_digest(supplied, self._expected):
            response = JSONResponse(
                {'error': 'missing or invalid bearer token'},
                status_code=401,
                headers={'WWW-Authenticate': 'Bearer'},
            )
            await response(scope, receive, send)
            return
        await self._app(scope, receive, send)


def build_agent_card(name: str, public_url: str, catalog: Catalog) -> AgentCard:
    """Describes this node: where to reach it, how to authenticate, what it can do."""
    skills = [
        AgentSkill(
            id=action,
            name=action,
            description=description,
            tags=['lifecycle'],
            input_modes=['application/json'],
            output_modes=['application/json', 'text/plain'],
        )
        for action, description in SKILLS.items()
    ]
    skills += [
        AgentSkill(
            id=f'tool/{tool.id}',
            name=f'{tool.id} {tool.version}',
            description=tool.description or f'Catalog tool {tool.id}.',
            tags=['tool', tool.interface],
            input_modes=['application/json'],
            output_modes=['text/plain'],
        )
        for tool in catalog.tools.values()
    ]
    return AgentCard(
        name=name,
        description='Installs, runs and invokes catalog-approved LLM tools on this machine.',
        version='0.1.0',
        supported_interfaces=[
            AgentInterface(
                url=public_url,
                protocol_binding=TransportProtocol.JSONRPC,
                protocol_version='1.0',
            )
        ],
        capabilities=AgentCapabilities(streaming=True, push_notifications=False),
        default_input_modes=['application/json'],
        default_output_modes=['application/json', 'text/plain'],
        security_schemes={
            AUTH_SCHEME: SecurityScheme(
                http_auth_security_scheme=HTTPAuthSecurityScheme(
                    scheme='bearer', description='Per-node shared token.'
                )
            )
        },
        security_requirements=[SecurityRequirement(schemes={AUTH_SCHEME: StringList()})],
        skills=skills,
    )


def build_app(runtime: NodeRuntime, card: AgentCard, token: str) -> Starlette:
    """Assembles the ASGI app: agent card route, JSON-RPC route, bearer auth."""
    handler = DefaultRequestHandler(
        agent_executor=FleetExecutor(runtime),
        task_store=InMemoryTaskStore(),
        agent_card=card,
    )

    @contextlib.asynccontextmanager
    async def lifespan(_: Starlette) -> AsyncIterator[None]:
        try:
            yield
        finally:
            await asyncio.to_thread(runtime.stop_all)

    return Starlette(
        routes=[*create_agent_card_routes(card), *create_jsonrpc_routes(handler, rpc_url='/')],
        middleware=[
            Middleware(
                BearerAuthMiddleware,
                token=token,
                public_paths=frozenset({AGENT_CARD_WELL_KNOWN_PATH}),
            )
        ],
        lifespan=lifespan,
    )


def load_or_create_token(path: Path) -> str:
    """Reads the node's token, generating one on first start."""
    if path.exists():
        token = path.read_text(encoding='utf-8').strip()
        if len(token) < 32:
            raise SystemExit(f'{path} holds a token shorter than 32 characters')
        return token
    path.parent.mkdir(parents=True, exist_ok=True)
    token = secrets.token_urlsafe(32)
    path.touch(mode=0o600)
    path.write_text(token, encoding='utf-8')
    return token


def _is_loopback(host: str) -> bool:
    if host == 'localhost':
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def main(argv: list[str] | None = None) -> None:
    """Runs the node agent."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--catalog', required=True, type=Path, help='trusted tool catalog (YAML)')
    parser.add_argument('--root', required=True, type=Path, help='directory for tools, logs and state')
    parser.add_argument('--name', default=socket.gethostname(), help='agent name shown in the card')
    parser.add_argument('--host', default='127.0.0.1')
    parser.add_argument('--port', type=int, default=8801)
    parser.add_argument('--public-url', help='URL other agents use to reach this node')
    parser.add_argument('--token-file', type=Path, help='defaults to <root>/token.txt')
    parser.add_argument('--ssl-certfile')
    parser.add_argument('--ssl-keyfile')
    parser.add_argument(
        '--allow-plain-http',
        action='store_true',
        help='permit a non-loopback bind without TLS (the token then travels in clear text)',
    )
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(name)s %(message)s')
    logging.getLogger('httpx').setLevel(logging.WARNING)  # one line per health poll otherwise

    tls = bool(args.ssl_certfile and args.ssl_keyfile)
    if not tls and not _is_loopback(args.host) and not args.allow_plain_http:
        parser.error(
            f'refusing to serve plain HTTP on {args.host}: pass --ssl-certfile/--ssl-keyfile, '
            'or --allow-plain-http if TLS is terminated in front of this agent'
        )

    runtime = NodeRuntime(load_catalog(args.catalog), args.root)
    token_file = args.token_file or runtime.root / 'token.txt'
    token = load_or_create_token(token_file)
    public_url = args.public_url or f'{"https" if tls else "http"}://{args.host}:{args.port}/'
    app = build_app(runtime, build_agent_card(args.name, public_url, runtime.catalog), token)
    logger.info('node %s serving %s (token in %s)', args.name, public_url, token_file)
    uvicorn.run(
        app,
        host=args.host,
        port=args.port,
        ssl_certfile=args.ssl_certfile,
        ssl_keyfile=args.ssl_keyfile,
        log_level='warning',
    )


if __name__ == '__main__':
    main()
