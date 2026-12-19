"""Pieces both A2A servers, the gateway and the local runtime, are built from."""

from __future__ import annotations

import hashlib
import ipaddress
import secrets

from collections.abc import Awaitable, Callable
from pathlib import Path

from a2a.server.request_handlers import DefaultRequestHandler
from a2a.server.routes import create_agent_card_routes, create_jsonrpc_routes
from a2a.types import (
    AgentCard,
    AgentInterface,
    HTTPAuthSecurityScheme,
    SecurityRequirement,
    SecurityScheme,
    StringList,
)
from a2a.utils.constants import TransportProtocol
from starlette._utils import get_route_path
from starlette.applications import Starlette
from starlette.authentication import AuthCredentials, SimpleUser
from starlette.responses import JSONResponse
from starlette.types import ASGIApp, Receive, Scope, Send


AUTH_SCHEME = 'bearer'


class Unavailable(Exception):
    """An agent path that cannot be served to this caller."""

    def __init__(self, status: int, message: str) -> None:
        super().__init__(message)
        self.status = status
        self.message = message


def agent_app(card: AgentCard, handler: DefaultRequestHandler) -> Starlette:
    """One agent: its card at /.well-known/agent-card.json and JSON-RPC at /."""
    return Starlette(routes=[*create_agent_card_routes(card), *create_jsonrpc_routes(handler, rpc_url='/')])


class AgentDispatcher:
    """Serves many agents under one mount, each at /<agent-id>/ with its own card and endpoint.

    `resolve` returns the app for an agent id, or raises `Unavailable`.
    """

    def __init__(self, resolve: Callable[[str, Scope], Awaitable[ASGIApp]]) -> None:
        self._resolve = resolve

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope['type'] != 'http':
            return
        agent_id, sep, _ = get_route_path(scope).lstrip('/').partition('/')
        try:
            app = await self._resolve(agent_id, scope)
        except Unavailable as exc:
            await JSONResponse({'error': exc.message}, status_code=exc.status)(scope, receive, send)
            return
        child = dict(scope)
        child['root_path'] = scope.get('root_path', '') + '/' + agent_id
        if not sep:
            child['path'] = scope['path'] + '/'
        await app(child, receive, send)


class BearerAuth:
    """Requires `Authorization: Bearer <token>`; `authenticate` maps a token to a user name or None."""

    def __init__(
        self,
        app: ASGIApp,
        authenticate: Callable[[str], str | None],
        public_paths: frozenset[str] = frozenset(),
        own_auth_prefixes: tuple[str, ...] = (),
    ) -> None:
        self._app = app
        self._authenticate = authenticate
        self._public_paths = public_paths
        # Paths under these prefixes check their callers themselves (the browser screens).
        self._own_auth_prefixes = own_auth_prefixes

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if (
            scope['type'] != 'http'
            or scope['path'] in self._public_paths
            or any(scope['path'] == p or scope['path'].startswith(p + '/') for p in self._own_auth_prefixes)
        ):
            await self._app(scope, receive, send)
            return
        header = dict(scope['headers']).get(b'authorization', b'').decode('latin-1')
        token = header[7:].strip() if header[:7].lower() == 'bearer ' else ''
        user = self._authenticate(token) if token else None
        if user is None:
            response = JSONResponse(
                {'error': 'missing or invalid bearer token'},
                status_code=401,
                headers={'WWW-Authenticate': 'Bearer'},
            )
            await response(scope, receive, send)
            return
        # The A2A SDK reads scope['user'] into the request context, so executors see who called.
        scope = {**scope, 'user': SimpleUser(user), 'auth': AuthCredentials(['authenticated'])}
        await self._app(scope, receive, send)


def set_endpoint(card: AgentCard, url: str, auth_description: str) -> None:
    """Points a card at `url` and declares bearer authentication."""
    del card.supported_interfaces[:]
    card.supported_interfaces.append(
        AgentInterface(url=url, protocol_binding=TransportProtocol.JSONRPC, protocol_version='1.0')
    )
    card.security_schemes.clear()
    card.security_schemes[AUTH_SCHEME].CopyFrom(
        SecurityScheme(
            http_auth_security_scheme=HTTPAuthSecurityScheme(scheme='bearer', description=auth_description)
        )
    )
    del card.security_requirements[:]
    card.security_requirements.append(SecurityRequirement(schemes={AUTH_SCHEME: StringList()}))


def token_digest(token: str) -> str:
    """How tokens are stored: never the token itself."""
    return hashlib.sha256(token.encode('utf-8')).hexdigest()


def read_token(path: Path) -> str:
    """Reads a token file, refusing short or empty ones."""
    token = path.read_text(encoding='utf-8').strip()
    if len(token) < 32:
        raise SystemExit(f'{path} holds a token shorter than 32 characters')
    return token


def load_or_create_token(path: Path) -> str:
    """Reads a token, generating one (readable by the owner only) on first use."""
    if path.exists():
        return read_token(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    token = secrets.token_urlsafe(32)
    path.touch(mode=0o600)
    path.write_text(token, encoding='utf-8')
    return token


def is_loopback(host: str) -> bool:
    """Whether a bind address only accepts connections from this machine."""
    if host == 'localhost':
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False
