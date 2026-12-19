"""The local runtime: one per PC, the only thing on the PC that apps talk to.

It listens on loopback only and offers every agent the user may use at
http://127.0.0.1:<port>/agents/<id>/, whether the agent runs on the gateway or
on this PC:

* server-run agents: requests are relayed to the gateway. When an agent pauses
  to ask for information from this PC, the runtime answers it here, by this
  PC's own policy: unknown or undeclared capabilities and paths outside the
  shared folders are refused, `ask` capabilities wait for the person at the PC.
* client-run agents: installed on this PC from the gateway's catalog after the
  person at the PC agrees, then run here.

Every capability answer and every install decision goes to an audit log on the PC.
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import hmac
import json
import logging
import secrets
import threading
import time
import uuid

from collections.abc import AsyncIterator, Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx
import uvicorn
import yaml

from a2a.client import A2ACardResolver, Client, ClientCallContext, ClientConfig, ClientFactory
from a2a.extensions.common import HTTP_EXTENSION_HEADER
from a2a.helpers import get_message_text, new_raw_part, new_task_from_user_message, new_text_part
from a2a.server.agent_execution import AgentExecutor, RequestContext
from a2a.server.events import EventQueue
from a2a.server.request_handlers import DefaultRequestHandler
from a2a.server.tasks import InMemoryTaskStore, TaskUpdater
from a2a.types import (
    AgentCapabilities,
    AgentCard,
    AgentSkill,
    CancelTaskRequest,
    Message,
    Part,
    Role,
    SendMessageRequest,
    TaskState,
)
from a2a.utils.errors import A2AError
from starlette.applications import Starlette
from starlette.middleware import Middleware
from starlette.requests import Request
from starlette.responses import JSONResponse
from starlette.routing import Mount, Route
from starlette.types import ASGIApp, Scope

from fleet.a2a_app import AgentDispatcher, BearerAuth, Unavailable, agent_app, load_or_create_token, read_token, set_endpoint
from fleet.adapters import AdapterError
from fleet.capabilities import CapabilityDenied, CapabilityError, LocalPolicy, run_capability
from fleet.catalog import AgentSpec, CatalogError, parse_catalog
from fleet.installer import InstallError
from fleet.protocol import (
    CAPABILITY_REQUEST,
    CAPABILITY_RESULT,
    CONSENT_ANSWER,
    CONSENT_REQUEST,
    EXTENSION_URI,
    PARAMS,
    data_part,
    find_data,
)
from fleet.runtime import AgentHost, OperationError, check_prompt


logger = logging.getLogger('fleet.local')

DEFAULT_PORT = 8800
REFRESH_INTERVAL = 5.0
CAPABILITY_TIMEOUT = 60.0
PENDING_MAX_AGE = 3600.0


@dataclass
class LocalConfig:
    """Where the gateway is, how to log in to it, and what this PC shares."""

    gateway: str
    gateway_token: str
    policy: LocalPolicy
    port: int = DEFAULT_PORT
    gateway_ca: str | None = None


def load_config(path: Path) -> LocalConfig:
    """Reads the local config. Relative paths in it are relative to the file."""
    raw = yaml.safe_load(path.read_text(encoding='utf-8')) or {}
    base = path.resolve().parent

    def here(value: str) -> Path:
        candidate = Path(value).expanduser()
        return candidate if candidate.is_absolute() else base / candidate

    if not raw.get('gateway') or not raw.get('gateway_token_file'):
        raise SystemExit(f'{path} needs `gateway` and `gateway_token_file`')
    policy_raw = {
        'capabilities': raw.get('capabilities') or {},
        'allowed_paths': [str(here(entry)) for entry in raw.get('allowed_paths') or []],
    }
    return LocalConfig(
        gateway=str(raw['gateway']).rstrip('/'),
        gateway_token=read_token(here(raw['gateway_token_file'])),
        policy=LocalPolicy.from_config(policy_raw),
        port=int(raw.get('port', DEFAULT_PORT)),
        gateway_ca=str(here(raw['gateway_ca'])) if raw.get('gateway_ca') else None,
    )


class AuditLog:
    """One JSON line per decision about this PC's data or software."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self._lock = threading.Lock()

    def write(self, **fields: Any) -> None:
        """Appends one record."""
        record = {'time': datetime.now(UTC).isoformat(timespec='seconds'), **fields}
        line = json.dumps(record, ensure_ascii=False)
        with self._lock, open(self.path, 'a', encoding='utf-8') as handle:
            handle.write(line + '\n')


class GatewayLink:
    """The PC's authenticated connection to the gateway."""

    def __init__(self, base_url: str, token: str, ca_file: str | None = None) -> None:
        self.base_url = base_url.rstrip('/')
        self._http = httpx.AsyncClient(
            headers={'Authorization': f'Bearer {token}'},
            timeout=httpx.Timeout(30.0, read=300.0),
            verify=ca_file or True,
        )
        self._factory = ClientFactory(ClientConfig(httpx_client=self._http))
        self._clients: dict[str, Client] = {}
        # Every call says this runtime can answer capability requests.
        self.call_context = ClientCallContext(service_parameters={HTTP_EXTENSION_HEADER: EXTENSION_URI})

    async def get_json(self, path: str) -> Any:
        """GETs a gateway endpoint."""
        response = await self._http.get(self.base_url + path)
        response.raise_for_status()
        return response.json()

    async def card(self, agent_id: str) -> AgentCard:
        """The gateway's card for a server-run agent."""
        return await A2ACardResolver(self._http, f'{self.base_url}/agents/{agent_id}').get_agent_card()

    def remember(self, agent_id: str, card: AgentCard) -> None:
        """Builds the A2A client for an agent from its card."""
        self._clients[agent_id] = self._factory.create(card)

    def client(self, agent_id: str) -> Client:
        """The A2A client for an agent seen at the last refresh."""
        return self._clients[agent_id]

    async def close(self) -> None:
        """Closes the connection."""
        await self._http.aclose()


@dataclass
class Pending:
    """A local task waiting on the person at the PC."""

    kind: str  # consent | question | install
    agent_id: str
    remote_task_id: str = ''
    remote_context_id: str = ''
    request: dict[str, Any] | None = None
    message: Message | None = None
    created: float = field(default_factory=time.monotonic)


def _approved(message: Message) -> bool:
    answer = find_data(list(message.parts), CONSENT_ANSWER)
    return bool(answer and answer.get('approve') is True)


def _say(updater: TaskUpdater, text: str) -> Message:
    return updater.new_agent_message([new_text_part(text)])


class LocalRuntime:
    """The PC's single entry point to every agent, and the keeper of the PC's rules."""

    def __init__(self, config: LocalConfig, root: Path, link: GatewayLink | None = None) -> None:
        self.config = config
        self.policy = config.policy
        self.root = root.resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        self.link = link or GatewayLink(config.gateway, config.gateway_token, config.gateway_ca)
        self.audit = AuditLog(self.root / 'audit.jsonl')
        self.host: AgentHost | None = None
        self.token = load_or_create_token(self.root / 'local-token.txt')
        self.base_url = f'http://127.0.0.1:{config.port}'
        self.pending: dict[str, Pending] = {}
        self.remote_tasks: dict[str, tuple[str, str]] = {}  # local task -> (agent, remote task)
        self._contexts: dict[tuple[str, str], str] = {}  # (agent, local context) -> remote context
        self._task_store = InMemoryTaskStore()
        self._apps: dict[str, ASGIApp] = {}
        self._cards: dict[str, bytes] = {}
        self._listing: list[dict[str, Any]] = []
        self._declared: dict[str, tuple[str, ...]] = {}
        self._refresh_lock = asyncio.Lock()
        self._refreshed_at = 0.0
        # Set by the launcher so the browser screens can stop the runtime it started.
        self.shutdown_hook: Callable[[], None] | None = None
        from fleet.web_ui import WebUI  # noqa: PLC0415 - web_ui imports this module for typing only

        self.ui = WebUI(self)

    # --- what the gateway offers ----------------------------------------------

    async def refresh(self, force: bool = False) -> None:
        """Fetches the agent list and the client catalog, and builds an A2A agent for each."""
        async with self._refresh_lock:
            if not force and time.monotonic() - self._refreshed_at < REFRESH_INTERVAL:
                return
            self._refreshed_at = time.monotonic()
            listing = (await self.link.get_json('/agents'))['agents']
            catalog = parse_catalog(await self.link.get_json('/client-catalog'))
            if self.host is None:
                self.host = AgentHost(catalog, self.root)
            else:
                self.host.catalog = catalog
            apps: dict[str, ASGIApp] = {}
            entries = []
            for entry in listing:
                agent_id = entry['id']
                url = f'{self.base_url}/agents/{agent_id}/'
                if entry['runs_on'] == 'server':
                    remote = await self.link.card(agent_id)
                    self.link.remember(agent_id, remote)
                    self._declared[agent_id] = tuple(entry.get('client_capabilities') or ())
                    card = AgentCard()
                    card.CopyFrom(remote)
                    # This runtime answers capability requests itself, so its callers need no extension.
                    del card.capabilities.extensions[:]
                    executor: AgentExecutor = RelayExecutor(agent_id, self)
                elif agent_id in catalog.agents:
                    card = self._client_card(catalog.get(agent_id))
                    executor = ClientAgentExecutor(agent_id, self)
                else:
                    continue
                set_endpoint(card, url, 'Local token of this PC (local-token.txt in the runtime root).')
                serialized = card.SerializeToString(deterministic=True)
                if agent_id in self._apps and self._cards.get(agent_id) == serialized:
                    apps[agent_id] = self._apps[agent_id]
                else:
                    handler = DefaultRequestHandler(
                        agent_executor=executor, task_store=self._task_store, agent_card=card
                    )
                    apps[agent_id] = agent_app(card, handler)
                    self._cards[agent_id] = serialized
                entries.append({**entry, 'url': url})
            self._apps = apps
            self._listing = entries

    def _client_card(self, agent: AgentSpec) -> AgentCard:
        return AgentCard(
            name=agent.id,
            description=agent.description or f'Catalog agent {agent.id}.',
            version=agent.version,
            capabilities=AgentCapabilities(streaming=True, push_notifications=False),
            default_input_modes=['text/plain'],
            default_output_modes=['text/plain'],
            skills=[
                AgentSkill(
                    id=agent.id, name=agent.id, description=agent.description or agent.id, tags=[agent.interface, 'client']
                )
            ],
        )

    async def _resolve(self, agent_id: str, scope: Scope) -> ASGIApp:
        if agent_id not in self._apps:
            try:
                await self.refresh()
            except (httpx.HTTPError, A2AError, CatalogError, KeyError) as exc:
                raise Unavailable(502, f'cannot reach the gateway: {exc}') from exc
        app = self._apps.get(agent_id)
        if app is None:
            raise Unavailable(404, f'no agent {agent_id!r} for this user')
        return app

    async def list_agents(self, _: Request) -> JSONResponse:
        """The agents available on this PC."""
        try:
            return JSONResponse({'agents': await self.listing()})
        except (httpx.HTTPError, A2AError) as exc:
            return JSONResponse({'error': f'cannot reach the gateway: {exc}'}, status_code=502)

    async def listing(self) -> list[dict[str, Any]]:
        """The agents available on this PC, refreshed from the gateway when it is due."""
        try:
            await self.refresh()
        except (httpx.HTTPError, A2AError, CatalogError, KeyError) as exc:
            if not self._listing:
                raise httpx.HTTPError(str(exc)) from exc
        agents = []
        for entry in self._listing:
            item = dict(entry)
            if entry['runs_on'] == 'client' and self.host is not None:
                item['state'] = self.host.state(self.host.catalog.get(entry['id']))
            agents.append(item)
        return agents

    # --- this PC's rules ------------------------------------------------------

    def remote_context(self, agent_id: str, local_context: str) -> str:
        """The gateway context continuing a local conversation, if there is one."""
        return self._contexts.get((agent_id, local_context), '')

    def remember_context(self, agent_id: str, local_context: str, remote_context: str) -> None:
        """Links a local conversation to the gateway's, so follow-up tasks share history."""
        if remote_context:
            self._contexts[(agent_id, local_context)] = remote_context

    def vet(self, agent_id: str, request: dict[str, Any]) -> tuple[str, str | None]:
        """allow, ask or deny (with the reason) for a capability request, before anyone is asked."""
        name = request.get('capability')
        if not isinstance(name, str) or name not in self._declared.get(agent_id, ()):
            return 'deny', f'{name!r} is not declared for {agent_id}'
        decision = self.policy.decision(name)
        if decision == 'deny':
            return 'deny', f'{name} is turned off on this PC'
        args = request.get('args')
        if isinstance(args, dict) and 'path' in args:
            try:
                self.policy.check_path(args['path'])
            except CapabilityDenied as exc:
                return 'deny', str(exc)
        return decision, None

    async def answer(self, agent_id: str, request: dict[str, Any], decision: str, reason: str | None) -> list[Part]:
        """Carries out (or refuses) a capability request and returns the reply parts for the gateway."""
        request_id = request.get('request_id')
        name = str(request.get('capability'))
        args = request.get('args') if isinstance(request.get('args'), dict) else {}
        record = {'agent': agent_id, 'capability': name, 'args': args, 'decision': decision}
        if decision not in ('allow', 'approved'):
            error = reason or 'declined by the user'
            self.audit.write(**record, ok=False, error=error)
            return [data_part({'request_id': request_id, 'ok': False, 'error': error}, CAPABILITY_RESULT)]
        try:
            result, files = await asyncio.wait_for(
                asyncio.to_thread(run_capability, name, args, self.policy), CAPABILITY_TIMEOUT
            )
        except (CapabilityDenied, CapabilityError, OSError, TimeoutError) as exc:
            error = str(exc) or type(exc).__name__
            self.audit.write(**record, ok=False, error=error)
            return [data_part({'request_id': request_id, 'ok': False, 'error': error}, CAPABILITY_RESULT)]
        sent = len(json.dumps(result)) + sum(len(item.data) for item in files)
        self.audit.write(**record, ok=True, bytes_sent=sent)
        return [
            data_part({'request_id': request_id, 'ok': True, 'result': result}, CAPABILITY_RESULT),
            *(new_raw_part(item.data, media_type=item.media_type, filename=item.name) for item in files),
        ]

    def take_pending(self, task_id: str) -> Pending | None:
        """Takes a waiting local task back, dropping ones nobody answered for an hour."""
        now = time.monotonic()
        for stale in [key for key, item in self.pending.items() if now - item.created > PENDING_MAX_AGE]:
            self.pending.pop(stale, None)
        return self.pending.pop(task_id, None)

    # --- app ------------------------------------------------------------------

    def app(self) -> Starlette:
        """The loopback ASGI app."""

        @contextlib.asynccontextmanager
        async def lifespan(_: Starlette) -> AsyncIterator[None]:
            try:
                await self.refresh(force=True)
            except (httpx.HTTPError, A2AError, CatalogError, KeyError) as exc:
                logger.warning('gateway not reachable yet (%s); will retry on demand', exc)
            try:
                yield
            finally:
                if self.host is not None:
                    await asyncio.to_thread(self.host.stop_all)
                await self.link.close()

        return Starlette(
            routes=[
                Mount('/ui', app=self.ui.app()),
                Route('/agents', self.list_agents, methods=['GET']),
                Mount('/agents', app=AgentDispatcher(self._resolve)),
            ],
            middleware=[
                Middleware(
                    BearerAuth,
                    authenticate=lambda token: 'local' if hmac.compare_digest(token, self.token) else None,
                    own_auth_prefixes=('/ui',),
                )
            ],
            lifespan=lifespan,
        )


class RelayExecutor(AgentExecutor):
    """A server-run agent seen from the PC: requests go to the gateway, capability requests stop here."""

    def __init__(self, agent_id: str, runtime: LocalRuntime) -> None:
        self._agent_id = agent_id
        self._runtime = runtime

    async def execute(self, context: RequestContext, event_queue: EventQueue) -> None:
        """A new request, or the person's answer to something this task asked them."""
        assert context.message is not None and context.task_id and context.context_id
        updater = TaskUpdater(event_queue, context.task_id, context.context_id)
        runtime = self._runtime
        pending = runtime.take_pending(context.task_id)
        if pending is None:
            if context.current_task is not None:
                await updater.failed(_say(updater, 'this request is no longer waiting for an answer'))
                return
            await event_queue.enqueue_event(new_task_from_user_message(context.message))
            outgoing = Message(
                role=Role.ROLE_USER,
                message_id=str(uuid.uuid4()),
                parts=list(context.message.parts),
                context_id=runtime.remote_context(self._agent_id, context.context_id),
            )
        elif pending.kind == 'consent':
            assert pending.request is not None
            approved = _approved(context.message)
            outgoing = Message(
                role=Role.ROLE_USER,
                message_id=str(uuid.uuid4()),
                parts=await runtime.answer(
                    self._agent_id, pending.request, 'approved' if approved else 'refused', None
                ),
                task_id=pending.remote_task_id,
                context_id=pending.remote_context_id,
            )
        else:
            outgoing = Message(
                role=Role.ROLE_USER,
                message_id=str(uuid.uuid4()),
                parts=list(context.message.parts),
                task_id=pending.remote_task_id,
                context_id=pending.remote_context_id,
            )
        await updater.start_work()
        try:
            await self._relay(outgoing, context, updater)
        except (A2AError, httpx.HTTPError) as exc:
            await updater.failed(_say(updater, f'cannot reach the gateway: {exc}'))
        finally:
            if context.task_id not in runtime.pending:
                runtime.remote_tasks.pop(context.task_id, None)

    async def cancel(self, context: RequestContext, event_queue: EventQueue) -> None:
        """Cancels the local task and the gateway task behind it."""
        assert context.task_id and context.context_id
        runtime = self._runtime
        runtime.pending.pop(context.task_id, None)
        remote = runtime.remote_tasks.pop(context.task_id, None)
        if remote is not None:
            with contextlib.suppress(A2AError, httpx.HTTPError):
                await runtime.link.client(remote[0]).cancel_task(
                    CancelTaskRequest(id=remote[1]), context=runtime.link.call_context
                )
        await TaskUpdater(event_queue, context.task_id, context.context_id).cancel()

    async def _relay(self, outgoing: Message, context: RequestContext, updater: TaskUpdater) -> None:
        runtime = self._runtime
        client = runtime.link.client(self._agent_id)
        assert context.task_id and context.context_id
        while True:
            state = TaskState.TASK_STATE_UNSPECIFIED
            status: Message | None = None
            remote_task = outgoing.task_id
            remote_context = outgoing.context_id
            stream = client.send_message(SendMessageRequest(message=outgoing), context=runtime.link.call_context)
            async for event in stream:
                kind = event.WhichOneof('payload')
                if kind == 'task':
                    remote_task, remote_context = event.task.id, event.task.context_id
                    state = event.task.status.state
                    if event.task.status.HasField('message'):
                        status = event.task.status.message
                    runtime.remote_tasks[context.task_id] = (self._agent_id, remote_task)
                elif kind == 'status_update':
                    update = event.status_update
                    remote_task, remote_context = update.task_id, update.context_id
                    state = update.status.state
                    if update.status.HasField('message'):
                        status = update.status.message
                        if state == TaskState.TASK_STATE_WORKING and get_message_text(status):
                            await updater.update_status(
                                TaskState.TASK_STATE_WORKING, message=updater.new_agent_message(list(status.parts))
                            )
                elif kind == 'artifact_update':
                    update = event.artifact_update
                    await updater.add_artifact(
                        list(update.artifact.parts),
                        artifact_id=update.artifact.artifact_id,
                        name=update.artifact.name,
                        append=update.append,
                        last_chunk=update.last_chunk,
                    )
                elif kind == 'message':
                    await updater.add_artifact(list(event.message.parts), name='output')
                    state = TaskState.TASK_STATE_COMPLETED
            runtime.remember_context(self._agent_id, context.context_id, remote_context)

            if state == TaskState.TASK_STATE_INPUT_REQUIRED:
                request = find_data(list(status.parts), CAPABILITY_REQUEST) if status else None
                if request is None:
                    # The agent asks the person something: pass the question on.
                    runtime.pending[context.task_id] = Pending(
                        'question', self._agent_id, remote_task, remote_context
                    )
                    parts = list(status.parts) if status else [new_text_part(f'{self._agent_id} needs more input')]
                    await updater.requires_input(updater.new_agent_message(parts))
                    return
                decision, reason = runtime.vet(self._agent_id, request)
                if decision == 'ask':
                    runtime.pending[context.task_id] = Pending(
                        'consent', self._agent_id, remote_task, remote_context, request=request
                    )
                    args = json.dumps(request.get('args') or {}, ensure_ascii=False)
                    question = f'{self._agent_id} wants {request["capability"]} on this PC: {args}'
                    consent = {'kind': 'capability', 'agent': self._agent_id, **request}
                    await updater.requires_input(
                        updater.new_agent_message([new_text_part(question), data_part(consent, CONSENT_REQUEST)])
                    )
                    return
                outgoing = Message(
                    role=Role.ROLE_USER,
                    message_id=str(uuid.uuid4()),
                    parts=await runtime.answer(self._agent_id, request, decision, reason),
                    task_id=remote_task,
                    context_id=remote_context,
                )
                continue

            detail = get_message_text(status) if status else ''
            if state == TaskState.TASK_STATE_COMPLETED:
                await updater.complete()
            elif state == TaskState.TASK_STATE_REJECTED:
                await updater.reject(_say(updater, detail or 'the agent rejected the request'))
            elif state == TaskState.TASK_STATE_CANCELED:
                await updater.cancel(_say(updater, detail or 'cancelled'))
            else:
                name = TaskState.Name(state).removeprefix('TASK_STATE_').lower()
                await updater.failed(_say(updater, detail or f'the agent ended in state {name}'))
            return


class ClientAgentExecutor(AgentExecutor):
    """A catalog agent that runs on this PC, installed only once the person at the PC agrees."""

    def __init__(self, agent_id: str, runtime: LocalRuntime) -> None:
        self._agent_id = agent_id
        self._runtime = runtime

    async def execute(self, context: RequestContext, event_queue: EventQueue) -> None:
        """A new request, or the person's answer to the install question."""
        assert context.message is not None and context.task_id and context.context_id
        updater = TaskUpdater(event_queue, context.task_id, context.context_id)
        runtime = self._runtime
        host = runtime.host
        assert host is not None
        try:
            agent = host.catalog.get(self._agent_id)
        except CatalogError as exc:
            await updater.reject(_say(updater, str(exc)))
            return
        pending = runtime.take_pending(context.task_id)
        if pending is None:
            if context.current_task is not None:
                await updater.failed(_say(updater, 'this request is no longer waiting for an answer'))
                return
            await event_queue.enqueue_event(new_task_from_user_message(context.message))
            message = context.message
            try:
                check_prompt(get_message_text(message))
                agent.resolve_params(find_data(list(message.parts), PARAMS))
            except CatalogError as exc:
                await updater.reject(_say(updater, str(exc)))
                return
            if not host.is_installed(agent):
                # Installing software on the PC always needs the person's yes,
                # whatever the catalog says: the catalog comes from the gateway.
                runtime.pending[context.task_id] = Pending('install', agent.id, message=message)
                consent = {'kind': 'install', 'agent': agent.id, 'version': agent.version, 'description': agent.description}
                await updater.requires_input(
                    updater.new_agent_message(
                        [
                            new_text_part(f'Installing {agent.id} {agent.version} on this PC needs your approval.'),
                            data_part(consent, CONSENT_REQUEST),
                        ]
                    )
                )
                return
        else:
            approved = _approved(context.message)
            runtime.audit.write(agent=agent.id, install=agent.version, decision='approved' if approved else 'refused')
            if not approved:
                await updater.reject(_say(updater, 'not approved on this PC'))
                return
            assert pending.message is not None
            message = pending.message

        await updater.start_work()
        cancel = threading.Event()
        loop = asyncio.get_running_loop()

        def progress(text: str) -> None:
            if not cancel.is_set():
                asyncio.run_coroutine_threadsafe(
                    updater.update_status(TaskState.TASK_STATE_WORKING, message=_say(updater, text)), loop
                ).result(timeout=30)

        artifact_id = secrets.token_hex(8)

        def run() -> None:
            host.ensure(agent.id, progress, cancel)
            sent = 0
            prompt = get_message_text(message)
            for chunk in host.invoke(agent.id, prompt, find_data(list(message.parts), PARAMS)):
                if cancel.is_set():
                    return
                if chunk:
                    asyncio.run_coroutine_threadsafe(
                        updater.add_artifact([new_text_part(chunk)], artifact_id=artifact_id, name='output', append=sent > 0),
                        loop,
                    ).result(timeout=30)
                    sent += 1

        try:
            await asyncio.to_thread(run)
        except asyncio.CancelledError:
            cancel.set()
            raise
        except (InstallError, OperationError, AdapterError, CatalogError) as exc:
            await updater.failed(_say(updater, str(exc)))
            return
        await updater.complete()

    async def cancel(self, context: RequestContext, event_queue: EventQueue) -> None:
        """Drops a pending install question and cancels the task."""
        assert context.task_id and context.context_id
        self._runtime.pending.pop(context.task_id, None)
        await TaskUpdater(event_queue, context.task_id, context.context_id).cancel()


def main(argv: list[str] | None = None) -> None:
    """Runs the local runtime."""
    parser = argparse.ArgumentParser(description='Local A2A runtime for one PC.')
    parser.add_argument('--config', required=True, type=Path, help='local config (YAML)')
    parser.add_argument('--root', required=True, type=Path, help='directory for local agents, audit log and token')
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(name)s %(message)s')
    logging.getLogger('httpx').setLevel(logging.WARNING)
    logging.getLogger('a2a').setLevel(logging.WARNING)  # the card resolver logs whole cards at INFO
    runtime = LocalRuntime(load_config(args.config), args.root)
    logger.info('local runtime on %s (token in %s)', runtime.base_url, runtime.root / 'local-token.txt')
    # Loopback only: this process can read the PC's files, so nothing off the PC may reach it.
    uvicorn.run(runtime.app(), host='127.0.0.1', port=runtime.config.port, log_level='warning')


if __name__ == '__main__':
    main()
