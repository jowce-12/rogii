"""The central A2A gateway.

Every `runs_on: server` agent in the catalog becomes an A2A agent of its own at
/agents/<id>/ (card at /agents/<id>/.well-known/agent-card.json). Besides those:

    GET /agents          the agents this user may use, server-run and client-run
    GET /client-catalog  install specs of the client-run agents, for the PC's local runtime

Requests carry text, optional attachments (raw file parts) and optional
catalog parameters. An agent that needs information from the caller's PC pauses
its task in input-required with a capability request (see `fleet.protocol`);
the gateway keeps the agent's process waiting until the PC answers or the wait
times out.
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import logging
import re
import secrets
import shutil
import threading
import time

from collections.abc import AsyncIterator, Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

import uvicorn
import yaml

from a2a.helpers import get_message_text, new_task_from_user_message, new_text_part
from a2a.server.agent_execution import AgentExecutor, RequestContext
from a2a.server.events import EventQueue
from a2a.server.request_handlers import DefaultRequestHandler
from a2a.server.tasks import InMemoryTaskStore, TaskUpdater
from a2a.types import (
    AgentCapabilities,
    AgentCard,
    AgentExtension,
    AgentSkill,
    Part,
    TaskState,
)
from starlette.applications import Starlette
from starlette.middleware import Middleware
from starlette.requests import Request
from starlette.responses import JSONResponse
from starlette.routing import Mount, Route
from starlette.types import ASGIApp, Scope

from fleet.a2a_app import (
    AgentDispatcher,
    BearerAuth,
    Unavailable,
    agent_app,
    is_loopback,
    set_endpoint,
    token_digest,
)
from fleet.adapters import AdapterError, StdioAgentSession
from fleet.catalog import MODEL_INTERFACES, AgentSpec, Catalog, CatalogError, load_catalog
from fleet.installer import InstallError, Progress
from fleet.mcp_adapter import McpHttpProxy, McpPool, McpUnavailable
from fleet.protocol import CAPABILITY_REQUEST, CAPABILITY_RESULT, EXTENSION_URI, PARAMS, data_part, find_data
from fleet.runtime import AgentHost, OperationError, check_prompt


logger = logging.getLogger('fleet.gateway')

MAX_ATTACHMENT_BYTES = 50 * 1024 * 1024
DEFAULT_PARK_TIMEOUT = 300.0
DEFAULT_CONVERSATION_IDLE = 900.0
DEFAULT_CONVERSATIONS_PER_USER = 4


class BadRequest(ValueError):
    """The message is not something this agent accepts."""


class ConversationBusy(BadRequest):
    """The conversation is still answering, or the user has too many open."""


class Session(Protocol):
    """A run that can stop to ask the caller's PC for something."""

    async def next_event(self) -> dict[str, Any]: ...
    async def provide(self, request_id: str, result: dict[str, Any], files: list[dict[str, Any]]) -> None: ...
    async def close(self) -> None: ...


class StdioSession:
    """Async face of a stdio agent process."""

    def __init__(self, session: StdioAgentSession) -> None:
        self._session = session

    async def next_event(self) -> dict[str, Any]:
        return await asyncio.to_thread(self._session.next_event)

    async def provide(self, request_id: str, result: dict[str, Any], files: list[dict[str, Any]]) -> None:
        message = {'type': 'capability_result', 'id': request_id, **result, 'files': files}
        await asyncio.to_thread(self._session.send, message)

    async def close(self) -> None:
        await asyncio.to_thread(self._session.close)


@dataclass
class Conversation:
    """A claude or pi session kept between the tasks of one A2A context of one user."""

    key: tuple[str, str, str]  # user, agent, context
    session: Any
    folder: Path
    grant: str | None = None  # this conversation's token for the MCP proxy (pi only)
    busy: bool = True
    last_used: float = field(default_factory=time.monotonic)


@dataclass
class Run:
    """One task's work in progress, kept between execute() calls while the task waits on a PC."""

    task_id: str
    agent: AgentSpec
    session: Session
    work_dir: Path
    conversation: Conversation | None = None
    artifact_id: str = field(default_factory=lambda: secrets.token_hex(8))
    chunks_sent: int = 0
    pending: dict[str, Any] | None = None
    timer: asyncio.TimerHandle | None = None


class Users:
    """Who may call the gateway. The users file holds SHA-256 digests of tokens, never tokens."""

    def __init__(self, digests: dict[str, str]) -> None:
        self._by_digest = {digest: name for name, digest in digests.items()}

    @classmethod
    def load(cls, path: Path) -> Users:
        """Reads `users: {name: {token_sha256: <hex>}}`."""
        raw = yaml.safe_load(path.read_text(encoding='utf-8')) or {}
        digests = {}
        for name, entry in (raw.get('users') or {}).items():
            digest = (entry or {}).get('token_sha256', '')
            if not re.fullmatch(r'[0-9a-f]{64}', digest):
                raise SystemExit(f'{path}: user {name!r} needs a token_sha256 of 64 hex characters')
            digests[name] = digest
        if not digests:
            raise SystemExit(f'{path} lists no users')
        return cls(digests)

    def authenticate(self, token: str) -> str | None:
        """The user a token belongs to, if any."""
        return self._by_digest.get(token_digest(token))


def _safe_name(name: str, index: int) -> str:
    base = re.sub(r'[^A-Za-z0-9._-]', '_', Path(name or '').name).lstrip('.')[:100]
    return base or f'file-{index}'


def save_files(parts: list[Part], dest: Path) -> list[dict[str, Any]]:
    """Writes the raw file parts of a message into `dest` and describes them for the agent."""
    files: list[dict[str, Any]] = []
    total = 0
    for index, part in enumerate(parts):
        if part.HasField('url'):
            raise BadRequest('the gateway does not fetch URLs; attach the file itself')
        if not part.HasField('raw'):
            continue
        total += len(part.raw)
        if total > MAX_ATTACHMENT_BYTES:
            raise BadRequest(f'attachments exceed {MAX_ATTACHMENT_BYTES} bytes')
        dest.mkdir(parents=True, exist_ok=True)
        name = _safe_name(part.filename, index)
        target = dest / name
        while target.exists():
            target = dest / f'{secrets.token_hex(2)}-{name}'
        target.write_bytes(part.raw)
        files.append(
            {'name': part.filename or name, 'path': str(target), 'media_type': part.media_type or 'application/octet-stream'}
        )
    return files


class ServerAgentExecutor(AgentExecutor):
    """Runs one server-side catalog agent for A2A requests."""

    def __init__(self, agent: AgentSpec, gateway: Gateway) -> None:
        self._agent = agent
        self._gateway = gateway

    async def execute(self, context: RequestContext, event_queue: EventQueue) -> None:
        """A new request, or a PC's answer to a capability request this agent made."""
        assert context.message is not None and context.task_id and context.context_id
        updater = TaskUpdater(event_queue, context.task_id, context.context_id)

        run = self._gateway.unpark(context.task_id)
        if run is not None:
            await self._resume(run, context, updater)
            return
        if context.current_task is not None:
            if context.current_task.status.state == TaskState.TASK_STATE_INPUT_REQUIRED:
                await updater.failed(self._say(updater, 'this request waited too long for the PC and was dropped'))
            else:
                await updater.reject(self._say(updater, 'this task does not take further messages'))
            return
        await event_queue.enqueue_event(new_task_from_user_message(context.message))

        parts = list(context.message.parts)
        work_dir = self._gateway.root / 'work' / context.task_id
        try:
            prompt = get_message_text(context.message)
            check_prompt(prompt)
            params = find_data(parts, PARAMS)
            self._agent.resolve_params(params)
            files = save_files(parts, work_dir / 'attachments')
            if files and self._agent.interface in ('cli', 'openai-http'):
                raise BadRequest(f'{self._agent.id} does not take attachments')
        except (BadRequest, CatalogError) as exc:
            shutil.rmtree(work_dir, ignore_errors=True)
            await updater.reject(self._say(updater, str(exc)))
            return

        await updater.start_work()
        cancel = threading.Event()
        loop = asyncio.get_running_loop()

        def progress(text: str) -> None:
            if not cancel.is_set():
                asyncio.run_coroutine_threadsafe(
                    updater.update_status(TaskState.TASK_STATE_WORKING, message=self._say(updater, text)), loop
                ).result(timeout=30)

        host = self._gateway.host
        try:
            await asyncio.to_thread(host.ensure, self._agent.id, progress, cancel)
            if self._agent.interface in ('cli', 'openai-http'):
                await self._one_shot(prompt, params, updater, cancel)
                shutil.rmtree(work_dir, ignore_errors=True)
                return
            work_dir.mkdir(parents=True, exist_ok=True)
            user = context.call_context.user.user_name
            conversation = None
            if self._agent.interface in MODEL_INTERFACES:
                conversation = await self._gateway.open_turn(
                    self._agent, user, context.context_id, prompt, files, progress
                )
                session: Session = conversation.session
            else:
                raw = await asyncio.to_thread(host.open_stdio, self._agent.id, params, work_dir)
                session = StdioSession(raw)
                try:
                    await session_start(raw, prompt, self._agent, params, files, work_dir)
                except BaseException:
                    await session.close()
                    raise
        except asyncio.CancelledError:
            cancel.set()
            shutil.rmtree(work_dir, ignore_errors=True)
            raise
        except BadRequest as exc:
            shutil.rmtree(work_dir, ignore_errors=True)
            await updater.reject(self._say(updater, str(exc)))
            return
        except (InstallError, OperationError, AdapterError, McpUnavailable) as exc:
            shutil.rmtree(work_dir, ignore_errors=True)
            logger.warning('%s failed: %s', self._agent.id, exc)
            await updater.failed(self._say(updater, str(exc)))
            return
        except Exception as exc:
            shutil.rmtree(work_dir, ignore_errors=True)
            logger.exception('%s failed', self._agent.id)
            await updater.failed(self._say(updater, _describe_error(exc)))
            return
        run = Run(
            task_id=context.task_id, agent=self._agent, session=session, work_dir=work_dir, conversation=conversation
        )
        await self._pump(run, updater, context.requested_extensions)

    async def cancel(self, context: RequestContext, event_queue: EventQueue) -> None:
        """Stops a waiting run; a running one is stopped by the framework cancelling execute()."""
        assert context.task_id and context.context_id
        run = self._gateway.unpark(context.task_id)
        if run is not None:
            await self._gateway.end_run(run)
        await TaskUpdater(event_queue, context.task_id, context.context_id).cancel()

    @staticmethod
    def _say(updater: TaskUpdater, text: str) -> Any:
        return updater.new_agent_message([new_text_part(text)])

    async def _one_shot(
        self, prompt: str, params: dict[str, Any] | None, updater: TaskUpdater, cancel: threading.Event
    ) -> None:
        loop = asyncio.get_running_loop()
        artifact_id = secrets.token_hex(8)

        def stream() -> None:
            sent = 0
            for chunk in self._gateway.host.invoke(self._agent.id, prompt, params):
                if cancel.is_set():
                    return
                if chunk:
                    asyncio.run_coroutine_threadsafe(
                        updater.add_artifact(
                            [new_text_part(chunk)], artifact_id=artifact_id, name='output', append=sent > 0
                        ),
                        loop,
                    ).result(timeout=30)
                    sent += 1

        try:
            await asyncio.to_thread(stream)
        except asyncio.CancelledError:
            cancel.set()
            raise
        except (OperationError, AdapterError, CatalogError) as exc:
            await updater.failed(self._say(updater, str(exc)))
            return
        await updater.complete()

    async def _resume(self, run: Run, context: RequestContext, updater: TaskUpdater) -> None:
        assert context.message is not None and run.pending is not None
        answer = find_data(list(context.message.parts), CAPABILITY_RESULT)
        if answer is None or answer.get('request_id') != run.pending['request_id']:
            await self._gateway.end_run(run)
            await updater.failed(self._say(updater, 'expected the answer to the pending capability request'))
            return
        try:
            files = save_files(list(context.message.parts), run.work_dir / 'from-client')
        except BadRequest as exc:
            answer, files = {'ok': False, 'error': str(exc)}, []
        result = (
            {'ok': True, 'result': answer.get('result')}
            if answer.get('ok') is True
            else {'ok': False, 'error': str(answer.get('error') or 'refused')}
        )
        request_id = run.pending['request_id']
        run.pending = None
        await updater.start_work()
        try:
            await run.session.provide(request_id, result, files)
        except Exception as exc:
            await self._gateway.end_run(run)
            await updater.failed(self._say(updater, _describe_error(exc)))
            return
        await self._pump(run, updater, context.requested_extensions)

    async def _pump(self, run: Run, updater: TaskUpdater, requested_extensions: set[str]) -> None:
        """Forwards what the agent produces until it finishes, fails, or waits on the PC."""
        parked = False
        finished = False  # a conversation survives only a turn that ended well
        try:
            while True:
                event = await run.session.next_event()
                kind = event.get('type')
                if kind == 'output':
                    text = str(event.get('text') or '')
                    if text:
                        await updater.add_artifact(
                            [new_text_part(text)],
                            artifact_id=run.artifact_id,
                            name='output',
                            append=run.chunks_sent > 0,
                        )
                        run.chunks_sent += 1
                elif kind == 'progress':
                    await updater.update_status(
                        TaskState.TASK_STATE_WORKING, message=self._say(updater, str(event.get('text') or ''))
                    )
                elif kind == 'capability_request':
                    request = await self._vet(run, event, requested_extensions)
                    if request is None:
                        continue
                    run.pending = request
                    self._gateway.park(run)
                    parked = True
                    await updater.requires_input(
                        updater.new_agent_message(
                            [
                                new_text_part(f'{run.agent.id} needs {request["capability"]} from your PC'),
                                data_part(request, CAPABILITY_REQUEST),
                            ]
                        )
                    )
                    return
                elif kind == 'error':
                    await updater.failed(self._say(updater, str(event.get('message') or 'the agent reported an error')))
                    return
                elif kind == 'done':
                    finished = True
                    if run.chunks_sent:
                        await updater.add_artifact(
                            [new_text_part('')], artifact_id=run.artifact_id, name='output', append=True, last_chunk=True
                        )
                    await updater.complete()
                    return
                else:
                    logger.warning('%s sent an unknown event type %r', run.agent.id, kind)
        except asyncio.CancelledError:
            raise
        except AdapterError as exc:
            await updater.failed(self._say(updater, str(exc)))
        except Exception as exc:
            logger.exception('%s failed', run.agent.id)
            await updater.failed(self._say(updater, _describe_error(exc)))
        finally:
            if not parked:
                await self._gateway.end_run(run, keep=finished)

    async def _vet(self, run: Run, event: dict[str, Any], requested_extensions: set[str]) -> dict[str, Any] | None:
        """Turns a capability request into one for the PC, or answers it here with an error."""
        name = event.get('capability')
        request_id = str(event.get('id') or secrets.token_hex(4))
        args = event.get('args') or {}
        problem = None
        if name not in run.agent.client_capabilities:
            problem = f'{name!r} is not declared for {run.agent.id} in the catalog'
        elif EXTENSION_URI not in requested_extensions:
            problem = 'the caller cannot answer client capability requests'
        elif not isinstance(args, dict):
            problem = 'capability arguments must be an object'
        if problem:
            await run.session.provide(request_id, {'ok': False, 'error': problem}, [])
            return None
        return {'request_id': request_id, 'agent': run.agent.id, 'capability': name, 'args': args}


async def session_start(
    session: StdioAgentSession,
    prompt: str,
    agent: AgentSpec,
    params: dict[str, Any] | None,
    files: list[dict[str, Any]],
    work_dir: Path,
) -> None:
    """Sends a stdio agent its start line."""
    message = {
        'type': 'start',
        'prompt': prompt,
        'params': agent.resolve_params(params),
        'files': files,
        'capabilities': list(agent.client_capabilities),
        'work_dir': str(work_dir),
    }
    await asyncio.to_thread(session.send, message)


def _describe_error(exc: Exception) -> str:
    text = str(exc) or type(exc).__name__
    if 'authentication method' in text:
        return 'the gateway has no Claude credentials (run `ant auth login` or set ANTHROPIC_API_KEY there)'
    return f'{type(exc).__name__}: {text}'[:500]


class Gateway:
    """Hosts the server-run agents and serves the catalog to PCs."""

    def __init__(
        self,
        catalog: Catalog,
        root: Path,
        users: Users,
        public_url: str,
        park_timeout: float = DEFAULT_PARK_TIMEOUT,
        claude_client_factory: Callable[[], Any] | None = None,
        pi_command: str | None = None,
        pi_models: Path | None = None,
        conversation_idle: float = DEFAULT_CONVERSATION_IDLE,
        conversations_per_user: int = DEFAULT_CONVERSATIONS_PER_USER,
    ) -> None:
        self.catalog = catalog
        self.root = root.resolve()
        self.users = users
        self.public_url = public_url.rstrip('/')
        self.park_timeout = park_timeout
        self.host = AgentHost(catalog, self.root)
        self.mcp = McpPool(self.host)
        self.mcp_proxy = McpHttpProxy(self.mcp)
        self.conversation_idle = conversation_idle
        self.conversations_per_user = conversations_per_user
        self._conversations: dict[tuple[str, str, str], Conversation] = {}
        self._opening: set[tuple[str, str, str]] = set()
        self._parked: dict[str, Run] = {}
        self._background: set[asyncio.Task[None]] = set()
        self._claude_client_factory = claude_client_factory
        self._claude_client: Any = None
        self.pi_command = pi_command
        self.pi_models = pi_models
        self._apps: dict[str, ASGIApp] = {}
        task_store = InMemoryTaskStore()
        for agent in catalog.on('server'):
            if not agent.is_agent:
                continue  # an MCP server is a tool source, not something callers address
            card = self.card(agent)
            handler = DefaultRequestHandler(
                agent_executor=ServerAgentExecutor(agent, self),
                task_store=task_store,
                agent_card=card,
                validate_required_extensions=True,
            )
            self._apps[agent.id] = agent_app(card, handler)

    def card(self, agent: AgentSpec) -> AgentCard:
        """The A2A card of one server-run agent."""
        card = AgentCard(
            name=agent.id,
            description=agent.description or f'Catalog agent {agent.id}.',
            version=agent.version,
            capabilities=AgentCapabilities(streaming=True, push_notifications=False),
            default_input_modes=['text/plain', 'application/octet-stream'],
            default_output_modes=['text/plain'],
            skills=[
                AgentSkill(
                    id=agent.id,
                    name=agent.id,
                    description=agent.description or agent.id,
                    tags=[agent.interface, 'server', *(f'mcp:{server}' for server in agent.mcp_servers)],
                )
            ],
        )
        if agent.client_capabilities:
            extension = AgentExtension(
                uri=EXTENSION_URI,
                required=True,
                description='May pause to ask the calling PC for local information; call through a local runtime.',
            )
            extension.params.update({'capabilities': list(agent.client_capabilities)})
            card.capabilities.extensions.append(extension)
        set_endpoint(card, f'{self.public_url}/agents/{agent.id}/', 'Per-user token issued by the gateway.')
        return card

    async def claude_session(
        self, agent: AgentSpec, prompt: str, files: list[dict[str, Any]], user: str, progress: Progress
    ) -> Session:
        """A session of a `claude` agent, with the MCP tools this user may use."""
        from fleet.claude_agent import ClaudeSession  # noqa: PLC0415

        tools = []
        for server in self.catalog.mcp_servers_for(agent, user):
            tools += await self.mcp.tools(server, progress)

        if self._claude_client is None:
            if self._claude_client_factory is not None:
                self._claude_client = self._claude_client_factory()
            else:
                import anthropic  # noqa: PLC0415

                self._claude_client = anthropic.AsyncAnthropic()
        return ClaudeSession(agent, prompt, files, self._claude_client, tools, self.mcp.call)

    async def pi_session(
        self,
        agent: AgentSpec,
        prompt: str,
        files: list[dict[str, Any]],
        user: str,
        progress: Progress,
        folder: Path,
    ) -> tuple[Any, str]:
        """A pi process for a new conversation, reaching the MCP servers this user may use."""
        from fleet.pi_agent import PiSession, find_pi  # noqa: PLC0415

        command = find_pi(self.pi_command)
        servers = self.catalog.mcp_servers_for(agent, user)
        for server_id in servers:
            await self.mcp.tools(server_id, progress)  # started before pi connects, shared by every run
        await self.mcp_proxy.start()
        grant = self.mcp_proxy.grant(servers)
        session = PiSession(
            agent,
            pi_command=command,
            mcp_urls={server_id: self.mcp_proxy.url(server_id) for server_id in servers},
            mcp_token=grant,
            models_file=self.pi_models,
            run_dir=folder,
            bridge_timeout=self.park_timeout + 60,
        )
        try:
            await session.start()
            await session.ask(prompt, files)
        except BaseException:
            await session.close()
            self.mcp_proxy.revoke(grant)
            raise
        return session, grant

    # --- conversations --------------------------------------------------------

    async def open_turn(
        self,
        agent: AgentSpec,
        user: str,
        context_id: str,
        prompt: str,
        files: list[dict[str, Any]],
        progress: Progress,
    ) -> Conversation:
        """Starts a turn: in the user's existing conversation for this context, or in a new one.

        Conversations are keyed by user as well as context, so nobody can continue
        another user's conversation by sending its context id.
        """
        key = (user, agent.id, context_id)
        conversation = self._conversations.get(key)
        if conversation is not None or key in self._opening:
            if conversation is None or conversation.busy:
                raise ConversationBusy('this conversation is still answering an earlier request')
            conversation.busy = True
            try:
                await conversation.session.ask(prompt, files)
            except BaseException:
                await self.close_conversation(conversation)
                raise
            return conversation

        self._opening.add(key)
        try:
            await self._make_room(user)
            folder = self.root / 'conversations' / secrets.token_hex(8)
            folder.mkdir(parents=True)
            grant = None
            try:
                if agent.interface == 'claude':
                    session = await self.claude_session(agent, prompt, files, user, progress)
                else:
                    session, grant = await self.pi_session(agent, prompt, files, user, progress, folder)
            except BaseException:
                shutil.rmtree(folder, ignore_errors=True)
                raise
            conversation = Conversation(key, session, folder, grant)
            self._conversations[key] = conversation
            return conversation
        finally:
            self._opening.discard(key)

    async def _make_room(self, user: str) -> None:
        mine = [item for item in self._conversations.values() if item.key[0] == user]
        while len(mine) >= self.conversations_per_user:
            idle = [item for item in mine if not item.busy]
            if not idle:
                raise ConversationBusy(f'you already have {len(mine)} conversations in progress')
            oldest = min(idle, key=lambda item: item.last_used)
            await self.close_conversation(oldest)
            mine.remove(oldest)

    async def close_conversation(self, conversation: Conversation) -> None:
        """Ends a conversation: its session, its MCP grant and its files."""
        if self._conversations.get(conversation.key) is conversation:
            del self._conversations[conversation.key]
        try:
            await conversation.session.close()
        finally:
            if conversation.grant:
                self.mcp_proxy.revoke(conversation.grant)
            shutil.rmtree(conversation.folder, ignore_errors=True)

    async def _reap_idle(self) -> None:
        while True:
            await asyncio.sleep(1.0)
            now = time.monotonic()
            for conversation in list(self._conversations.values()):
                if not conversation.busy and now - conversation.last_used > self.conversation_idle:
                    logger.info('closing idle conversation %s/%s', conversation.key[0], conversation.key[1])
                    await self.close_conversation(conversation)

    @property
    def conversations(self) -> int:
        """How many conversations are open."""
        return len(self._conversations)

    # --- runs waiting on a PC -----------------------------------------------

    def park(self, run: Run) -> None:
        """Keeps a run until the PC answers, for at most `park_timeout` seconds."""
        self._parked[run.task_id] = run
        run.timer = asyncio.get_running_loop().call_later(self.park_timeout, self._expire, run.task_id)

    def unpark(self, task_id: str) -> Run | None:
        """Takes a waiting run back."""
        run = self._parked.pop(task_id, None)
        if run is not None and run.timer is not None:
            run.timer.cancel()
        return run

    def _expire(self, task_id: str) -> None:
        run = self._parked.pop(task_id, None)
        if run is not None:
            logger.info('%s: no answer from the PC within %gs, stopping task %s', run.agent.id, self.park_timeout, task_id)
            task = asyncio.get_running_loop().create_task(self.end_run(run))
            self._background.add(task)
            task.add_done_callback(self._background.discard)

    async def end_run(self, run: Run, keep: bool = False) -> None:
        """Ends a task's run. Its conversation stays open only if the turn ended well (`keep`)."""
        try:
            if run.conversation is None:
                await run.session.close()
            elif keep:
                run.conversation.busy = False
                run.conversation.last_used = time.monotonic()
            else:
                await self.close_conversation(run.conversation)
        finally:
            shutil.rmtree(run.work_dir, ignore_errors=True)

    @property
    def waiting(self) -> int:
        """How many runs are waiting on a PC."""
        return len(self._parked)

    # --- HTTP ---------------------------------------------------------------

    def _user(self, scope: Scope) -> str:
        return scope['user'].display_name

    async def _resolve(self, agent_id: str, scope: Scope) -> ASGIApp:
        app = self._apps.get(agent_id)
        if app is None:
            raise Unavailable(404, f'no server agent {agent_id!r}')
        if not self.catalog.get(agent_id).allows(self._user(scope)):
            raise Unavailable(403, f'you may not use {agent_id}')
        return app

    async def list_agents(self, request: Request) -> JSONResponse:
        """The agents this user may use."""
        user = self._user(request.scope)
        agents = []
        for agent in self.catalog.agents.values():
            if not agent.is_agent or not agent.allows(user):
                continue
            entry = agent.summary()
            if agent.runs_on == 'server':
                entry['url'] = f'{self.public_url}/agents/{agent.id}/'
            agents.append(entry)
        return JSONResponse({'agents': agents})

    async def client_catalog(self, request: Request) -> JSONResponse:
        """Install specs of the client-run agents this user may use."""
        return JSONResponse(self.catalog.client_document(self._user(request.scope)))

    def app(self) -> Starlette:
        """The ASGI app: listings, one A2A agent per server agent, token authentication."""

        @contextlib.asynccontextmanager
        async def lifespan(_: Starlette) -> AsyncIterator[None]:
            reaper = asyncio.get_running_loop().create_task(self._reap_idle())
            try:
                yield
            finally:
                reaper.cancel()
                for task_id in list(self._parked):
                    run = self.unpark(task_id)
                    if run is not None:
                        await self.end_run(run)
                for conversation in list(self._conversations.values()):
                    await self.close_conversation(conversation)
                await self.mcp_proxy.stop()
                await self.mcp.close()
                await asyncio.to_thread(self.host.stop_all)

        return Starlette(
            routes=[
                Route('/agents', self.list_agents, methods=['GET']),
                Route('/client-catalog', self.client_catalog, methods=['GET']),
                Mount('/agents', app=AgentDispatcher(self._resolve)),
            ],
            middleware=[Middleware(BearerAuth, authenticate=self.users.authenticate)],
            lifespan=lifespan,
        )


def main(argv: list[str] | None = None) -> None:
    """Runs the gateway."""
    parser = argparse.ArgumentParser(description='Central A2A gateway for catalog agents.')
    parser.add_argument('--catalog', required=True, type=Path, help='agent catalog (YAML)')
    parser.add_argument('--users', required=True, type=Path, help='users and token digests (YAML)')
    parser.add_argument('--root', required=True, type=Path, help='directory for installed agents, logs and work files')
    parser.add_argument('--host', default='127.0.0.1')
    parser.add_argument('--port', type=int, default=8700)
    parser.add_argument('--public-url', help='URL PCs use to reach the gateway')
    parser.add_argument('--park-timeout', type=float, default=DEFAULT_PARK_TIMEOUT,
                        help='seconds a task may wait for a PC to answer')  # fmt: skip
    parser.add_argument('--conversation-idle', type=float, default=DEFAULT_CONVERSATION_IDLE,
                        help='seconds a claude or pi conversation is kept after its last turn')  # fmt: skip
    parser.add_argument('--conversations-per-user', type=int, default=DEFAULT_CONVERSATIONS_PER_USER,
                        help='open conversations per user; the oldest idle one closes first')  # fmt: skip
    parser.add_argument('--pi', help='pi executable for pi agents (default: pi on PATH)')
    parser.add_argument('--pi-models', type=Path,
                        help="models.json handed to every pi run, e.g. to point a provider at an in-house endpoint")  # fmt: skip
    parser.add_argument('--ssl-certfile')
    parser.add_argument('--ssl-keyfile')
    parser.add_argument('--allow-plain-http', action='store_true',
                        help='permit a non-loopback bind without TLS (tokens then travel in clear text)')  # fmt: skip
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(name)s %(message)s')
    logging.getLogger('httpx').setLevel(logging.WARNING)
    logging.getLogger('a2a').setLevel(logging.WARNING)  # the card resolver logs whole cards at INFO

    tls = bool(args.ssl_certfile and args.ssl_keyfile)
    if not tls and not is_loopback(args.host) and not args.allow_plain_http:
        parser.error(
            f'refusing to serve plain HTTP on {args.host}: pass --ssl-certfile/--ssl-keyfile, '
            'or --allow-plain-http if TLS is terminated in front of the gateway'
        )
    public_url = args.public_url or f'{"https" if tls else "http"}://{args.host}:{args.port}'
    gateway = Gateway(
        load_catalog(args.catalog),
        args.root,
        Users.load(args.users),
        public_url,
        args.park_timeout,
        pi_command=args.pi,
        pi_models=args.pi_models,
        conversation_idle=args.conversation_idle,
        conversations_per_user=args.conversations_per_user,
    )
    logger.info('gateway serving %s with %d server agents', public_url, len(gateway.catalog.on('server')))
    uvicorn.run(
        gateway.app(),
        host=args.host,
        port=args.port,
        ssl_certfile=args.ssl_certfile,
        ssl_keyfile=args.ssl_keyfile,
        log_level='warning',
    )


if __name__ == '__main__':
    main()
