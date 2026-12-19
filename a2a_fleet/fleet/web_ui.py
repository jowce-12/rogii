"""Browser screens of the local runtime: talk to agents and answer the PC's questions.

Served by the local runtime under /ui/, on 127.0.0.1 only. The page calls a
small JSON API here; this module turns each request into the same A2A calls the
command-line client makes (`fleet.client.ask`) and streams what happens back as
JSON lines, including the consent questions, which wait for the person's click.

Anything that can reach 127.0.0.1 could try these endpoints, including a web
page the person happens to have open, so:

* a session starts only from a one-time login link (valid for a minute), which
  only a holder of the runtime's local token can mint (`POST /ui/login-link`);
* the session cookie is HttpOnly and SameSite=Strict;
* every request must name this runtime's own address in its Host header, which
  stops DNS-rebinding pages;
* every state-changing request must come from this origin and carry the
  X-Fleet-UI header, which a cross-site page cannot add without a CORS preflight
  this server never grants;
* pages forbid framing and load scripts from this origin only.
"""

from __future__ import annotations

import asyncio
import base64
import binascii
import hashlib
import json
import logging
import secrets
import time

from collections.abc import AsyncIterator, Callable
from pathlib import Path
from typing import TYPE_CHECKING, Any

import httpx

from a2a.utils.errors import A2AError
from starlette.applications import Starlette
from starlette.middleware import Middleware
from starlette.requests import Request
from starlette.responses import FileResponse, HTMLResponse, JSONResponse, RedirectResponse, Response, StreamingResponse
from starlette.routing import Route
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from fleet import client


if TYPE_CHECKING:
    from fleet.local_runtime import LocalRuntime


logger = logging.getLogger('fleet.ui')

UI_DIR = Path(__file__).resolve().parent / 'ui'
STATIC = {'app.js': 'text/javascript; charset=utf-8', 'app.css': 'text/css; charset=utf-8'}
COOKIE = 'fleet_ui'
LOGIN_TTL = 60.0
QUESTION_TIMEOUT = 600.0
MAX_ATTACHMENT_BYTES = 20 * 1024 * 1024
APP_NAME = 'a2a-fleet-local'

SECURITY_HEADERS = {
    'Content-Security-Policy': (
        "default-src 'none'; script-src 'self'; style-src 'self'; img-src 'self' data:; "
        "connect-src 'self'; base-uri 'none'; form-action 'self'; frame-ancestors 'none'"
    ),
    'X-Frame-Options': 'DENY',
    'X-Content-Type-Options': 'nosniff',
    'Referrer-Policy': 'no-referrer',  # the login link holds a token
    'Cache-Control': 'no-store',
}

SIGNED_OUT = """<!doctype html><html lang="ko"><head><meta charset="utf-8"><title>A2A Fleet</title>
<link rel="stylesheet" href="/ui/static/app.css"></head><body class="signed-out"><main>
<h1>로그인이 필요합니다</h1><p>{message}</p>
<p>바탕화면의 <b>a2a-fleet-local</b>을 다시 실행하거나, 명령줄에서 <code>python -m fleet.client --token-file &lt;local-token.txt&gt; ui</code>를 실행하세요.</p>
</main></body></html>"""


def _digest(token: str) -> str:
    return hashlib.sha256(token.encode()).hexdigest()


class Guard:
    """Host check and security headers for every /ui response."""

    def __init__(self, app: ASGIApp, hosts: Callable[[], set[str]]) -> None:
        self._app = app
        self._hosts = hosts

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope['type'] != 'http':
            await self._app(scope, receive, send)
            return
        host = dict(scope['headers']).get(b'host', b'').decode('latin-1').lower()
        if host not in self._hosts():
            await JSONResponse({'error': 'wrong host'}, status_code=421)(scope, receive, send)
            return

        async def with_headers(message: Message) -> None:
            if message['type'] == 'http.response.start':
                headers = list(message.get('headers', []))
                present = {name.lower() for name, _ in headers}
                for name, value in SECURITY_HEADERS.items():
                    if name.lower().encode() not in present:
                        headers.append((name.encode(), value.encode()))
                message['headers'] = headers
            await send(message)

        await self._app(scope, receive, with_headers)


class WebUI:
    """The /ui sub-application of one local runtime."""

    def __init__(self, runtime: LocalRuntime) -> None:
        self._runtime = runtime
        self._logins: dict[str, float] = {}  # digest of one-time login token -> expiry
        self._sessions: set[str] = set()  # digests of session tokens
        self._questions: dict[str, asyncio.Future[Any]] = {}
        self._tasks: set[asyncio.Task[None]] = set()  # requests still finishing after their page left

    # --- addresses -------------------------------------------------------------

    def _hosts(self) -> set[str]:
        port = self._runtime.config.port
        return {f'127.0.0.1:{port}', f'localhost:{port}'}

    def _origins(self) -> set[str]:
        return {f'http://{host}' for host in self._hosts()}

    def login_url(self) -> str:
        """A link that signs one browser in, once, within a minute."""
        now = time.monotonic()
        self._logins = {key: expiry for key, expiry in self._logins.items() if expiry > now}
        token = secrets.token_urlsafe(32)
        self._logins[_digest(token)] = now + LOGIN_TTL
        return f'{self._runtime.base_url}/ui/login?token={token}'

    # --- checks ----------------------------------------------------------------

    def _signed_in(self, request: Request) -> bool:
        token = request.cookies.get(COOKIE, '')
        return bool(token) and _digest(token) in self._sessions

    def _may_write(self, request: Request) -> Response | None:
        """Refuses state-changing requests that do not come from this runtime's own page."""
        if not self._signed_in(request):
            return JSONResponse({'error': 'not signed in'}, status_code=401)
        if request.headers.get('origin') not in self._origins() or request.headers.get('x-fleet-ui') != '1':
            return JSONResponse({'error': 'request did not come from this page'}, status_code=403)
        if not request.headers.get('content-type', '').startswith('application/json'):
            return JSONResponse({'error': 'expected JSON'}, status_code=415)
        return None

    # --- routes ----------------------------------------------------------------

    async def health(self, _: Request) -> JSONResponse:
        """Lets the launcher see that this runtime is already running."""
        return JSONResponse({'app': APP_NAME})

    async def login_link(self, request: Request) -> JSONResponse:
        """Mints a login link for whoever holds the local token (the launcher, `fleet.client ui`)."""
        header = request.headers.get('authorization', '')
        token = header[7:].strip() if header[:7].lower() == 'bearer ' else ''
        if not token or not secrets.compare_digest(token, self._runtime.token):
            return JSONResponse({'error': 'missing or invalid bearer token'}, status_code=401)
        return JSONResponse({'url': self.login_url()})

    async def login(self, request: Request) -> Response:
        """Exchanges a one-time login token for a session cookie."""
        digest = _digest(request.query_params.get('token', ''))
        expiry = self._logins.pop(digest, 0.0)
        if expiry < time.monotonic():
            return HTMLResponse(SIGNED_OUT.format(message='이 로그인 링크는 이미 쓰였거나 만료되었습니다.'), status_code=403)
        session = secrets.token_urlsafe(32)
        self._sessions.add(_digest(session))
        response = RedirectResponse('/ui/', status_code=303)
        response.set_cookie(COOKIE, session, httponly=True, samesite='strict', path='/ui')
        return response

    async def index(self, request: Request) -> Response:
        """The page itself."""
        if not self._signed_in(request):
            return HTMLResponse(SIGNED_OUT.format(message='이 브라우저는 아직 로그인하지 않았습니다.'), status_code=401)
        return FileResponse(UI_DIR / 'index.html', media_type='text/html; charset=utf-8')

    async def static(self, request: Request) -> Response:
        """The page's script and style sheet; nothing else is served from disk."""
        name = request.path_params['name']
        if name not in STATIC:
            return Response(status_code=404)
        return FileResponse(UI_DIR / name, media_type=STATIC[name])

    async def agents(self, request: Request) -> JSONResponse:
        """The agents this PC can use."""
        if not self._signed_in(request):
            return JSONResponse({'error': 'not signed in'}, status_code=401)
        try:
            return JSONResponse({'agents': await self._runtime.listing()})
        except (httpx.HTTPError, A2AError) as exc:
            return JSONResponse({'error': f'cannot reach the gateway: {exc}'}, status_code=502)

    async def ask(self, request: Request) -> Response:
        """Sends one request to an agent and streams its progress, output and questions as JSON lines."""
        refused = self._may_write(request)
        if refused is not None:
            return refused
        try:
            body = await request.json()
            agent = body['agent']
            text = body['text']
            if not isinstance(agent, str) or not isinstance(text, str) or not text.strip():
                raise ValueError('agent and text are required')
            context_id = body.get('context_id') or None
            blobs = []
            total = 0
            for item in body.get('attachments') or []:
                data = base64.b64decode(item['data'], validate=True)
                total += len(data)
                if total > MAX_ATTACHMENT_BYTES:
                    raise ValueError(f'attachments exceed {MAX_ATTACHMENT_BYTES // (1024 * 1024)} MB')
                blobs.append((str(item.get('name') or 'file'), data, str(item.get('media_type') or '')))
        except (ValueError, KeyError, TypeError, binascii.Error) as exc:
            return JSONResponse({'error': f'bad request: {exc}'}, status_code=400)

        queue: asyncio.Queue[dict[str, Any] | None] = asyncio.Queue()
        mine: set[str] = set()

        async def put_question(kind: str, text: str, detail: dict[str, Any] | None) -> Any:
            question_id = secrets.token_hex(8)
            future: asyncio.Future[Any] = asyncio.get_running_loop().create_future()
            self._questions[question_id] = future
            mine.add(question_id)
            queue.put_nowait({'type': 'question', 'id': question_id, 'kind': kind, 'text': text, 'detail': detail})
            try:
                return await asyncio.wait_for(future, QUESTION_TIMEOUT)
            except TimeoutError:
                return None
            finally:
                self._questions.pop(question_id, None)
                mine.discard(question_id)

        async def decide(consent: dict[str, Any], question: str) -> bool:
            return (await put_question('consent', question, consent)) is True

        async def answer(question: str) -> str | None:
            reply = await put_question('text', question, None)
            return reply if isinstance(reply, str) and reply.strip() else None

        async def run() -> None:
            try:
                outcome = await client.ask(
                    self._runtime.base_url,
                    self._runtime.token,
                    agent,
                    text,
                    blobs=tuple(blobs),
                    context_id=context_id,
                    decide=decide,
                    answer=answer,
                    on_output=lambda chunk: queue.put_nowait({'type': 'output', 'text': chunk}),
                    on_progress=lambda line: queue.put_nowait({'type': 'progress', 'text': line}),
                )
                queue.put_nowait(
                    {'type': 'end', 'state': outcome.state, 'detail': outcome.detail, 'context_id': outcome.context_id}
                )
            except (A2AError, httpx.HTTPError, OSError) as exc:
                queue.put_nowait({'type': 'end', 'state': 'error', 'detail': str(exc), 'context_id': context_id})
            except Exception as exc:
                logger.exception('request to %s failed', agent)
                queue.put_nowait({'type': 'end', 'state': 'error', 'detail': f'{type(exc).__name__}: {exc}'})
            finally:
                queue.put_nowait(None)

        task = asyncio.get_running_loop().create_task(run())
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)

        async def lines() -> AsyncIterator[str]:
            try:
                while (event := await queue.get()) is not None:
                    yield json.dumps(event, ensure_ascii=False) + '\n'
            finally:
                # The page went away: refuse whatever it was still being asked, so the request ends.
                for question_id in list(mine):
                    future = self._questions.get(question_id)
                    if future is not None and not future.done():
                        future.set_result(None)

        return StreamingResponse(lines(), media_type='application/x-ndjson')

    async def answer(self, request: Request) -> Response:
        """The person's answer to a question shown on the page."""
        refused = self._may_write(request)
        if refused is not None:
            return refused
        try:
            body = await request.json()
            future = self._questions.get(str(body.get('id')))
        except (ValueError, AttributeError):
            return JSONResponse({'error': 'bad request'}, status_code=400)
        if future is None or future.done():
            return JSONResponse({'error': 'no such open question'}, status_code=404)
        if 'approve' in body:
            future.set_result(body.get('approve') is True)
        else:
            future.set_result(str(body.get('text') or ''))
        return Response(status_code=204)

    async def shutdown(self, request: Request) -> Response:
        """Stops the local runtime, when it was started by the launcher."""
        refused = self._may_write(request)
        if refused is not None:
            return refused
        hook = self._runtime.shutdown_hook
        if hook is None:
            return JSONResponse({'error': 'this runtime was not started by the launcher'}, status_code=404)
        asyncio.get_running_loop().call_later(0.2, hook)
        return Response(status_code=202)

    def app(self) -> Starlette:
        """The sub-application to mount at /ui."""
        return Starlette(
            routes=[
                Route('/health', self.health, methods=['GET']),
                Route('/login-link', self.login_link, methods=['POST']),
                Route('/login', self.login, methods=['GET']),
                Route('/', self.index, methods=['GET']),
                Route('/static/{name}', self.static, methods=['GET']),
                Route('/api/agents', self.agents, methods=['GET']),
                Route('/api/ask', self.ask, methods=['POST']),
                Route('/api/answer', self.answer, methods=['POST']),
                Route('/api/shutdown', self.shutdown, methods=['POST']),
            ],
            middleware=[Middleware(Guard, hosts=self._hosts)],
        )
