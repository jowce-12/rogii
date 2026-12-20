"""The `pi` agent type: the pi coding agent, one process per conversation, with the model the catalog names.

pi runs in RPC mode (JSON lines on stdin and stdout) inside a fresh agent folder
that holds only this conversation's configuration:

* the agent's MCP servers from the catalog (those this user may use), reached
  over HTTP through the gateway's shared connections (fleet.mcp_adapter.McpHttpProxy);
* for agents that declare client capabilities or MCP servers that run on the PC,
  the `fleet-pc` bridge (fleet.pi_bridge), whose tool calls come back to this
  session over a loopback channel and go to the caller's PC like any other
  capability request;
* an optional `models.json` from the gateway, to point a provider at another
  endpoint (an in-house GLM deployment, say).

Before pi starts, the session asks the PC for the tools of each MCP server that
runs there (an `mcp_tools` request), so the bridge can declare them to the model.

The process lives as long as the conversation: each follow-up in the same A2A
context is another prompt to the same pi session, so it remembers earlier turns.

pi's own tools (read, bash, edit, write) are not declared to the model: on a
shared gateway they would run on the gateway for any caller. Extensions,
skills, prompt templates and context files are not loaded either.
"""

from __future__ import annotations

import asyncio
import base64
import contextlib
import hmac
import json
import os
import re
import secrets
import shutil
import subprocess
import sys
import threading

from pathlib import Path
from typing import Any

from fleet.catalog import AgentSpec
from fleet.procs import group_options, tail, terminate
from fleet.protocol import MCP_TOOLS, PI_BRIDGE_SERVER
from fleet.runtime import OperationError


PROJECT_ROOT = Path(__file__).resolve().parent.parent
MAX_ATTACHMENT_TEXT = 200_000
IMAGE_TYPES = ('image/png', 'image/jpeg', 'image/gif', 'image/webp')

DEFAULT_SYSTEM = """\
You help the user with questions about their work and their own PC. Tools named \
mcp__fleet_pc__* reach the user's PC, which decides by its own rules whether to \
answer and may ask the user first. Other mcp__ tools query systems next to you. \
A tool call that fails was refused or failed: do not retry it in another form, \
answer with what you have and say what you could not check. Keep the answer \
short and concrete."""


def pi_server_name(agent_id: str) -> str:
    """pi accepts letters, digits, '_' and '-' in server names."""
    return re.sub(r'[^A-Za-z0-9_-]', '_', agent_id)


def find_pi(command: str | None) -> str:
    """The pi executable: the configured one, or `pi` on PATH."""
    found = shutil.which(command or 'pi')
    if not found:
        raise OperationError(
            'pi is not installed on the gateway: install @earendil-works/pi-coding-agent '
            'or start the gateway with --pi <path>'
        )
    return found


class PiSession:
    """One request to a `pi` agent, driven by the gateway like any session that can ask the PC."""

    def __init__(
        self,
        agent: AgentSpec,
        *,
        pi_command: str,
        mcp_urls: dict[str, str],
        mcp_token: str,
        models_file: Path | None,
        run_dir: Path,
        bridge_timeout: float,
        client_mcp: list[str] | tuple[str, ...] = (),
    ) -> None:
        self._agent = agent
        self._pi_command = pi_command
        self._mcp_urls = mcp_urls
        self._mcp_token = mcp_token
        self._models_file = models_file
        self._run_dir = run_dir
        self._bridge_timeout = bridge_timeout
        self._token = secrets.token_urlsafe(32)
        self._queue: asyncio.Queue[tuple[str, Any]] = asyncio.Queue()
        self._waiting: dict[str, asyncio.Future[dict[str, Any]]] = {}
        self._listener: asyncio.Server | None = None
        self._proc: subprocess.Popen[bytes] | None = None
        self._log_path = run_dir / 'pi-stderr.log'
        self._error: str | None = None
        self._settled = False
        # MCP servers on the PC whose tools are still to be learned, and what was learned.
        self._discover = list(client_mcp)
        self._pc_tools: list[dict[str, Any]] = []
        self._deferred: tuple[str, list[dict[str, Any]]] | None = None

    # --- start ----------------------------------------------------------------

    async def begin(self, prompt: str, files: list[dict[str, Any]]) -> None:
        """Starts the first request: at once, or once the PC has said which tools it offers."""
        if self._discover:
            self._deferred = (prompt, files)
            return
        await self.start()
        await self.ask(prompt, files)

    # --- start ----------------------------------------------------------------

    async def start(self) -> None:
        """Writes the conversation's configuration and starts pi."""
        loop = asyncio.get_running_loop()
        agent_dir = self._run_dir / 'agent'
        cwd = self._run_dir / 'cwd'
        agent_dir.mkdir(parents=True, exist_ok=True)
        cwd.mkdir(exist_ok=True)
        if self._models_file is not None:
            shutil.copyfile(self._models_file, agent_dir / 'models.json')

        servers: dict[str, Any] = {
            pi_server_name(server_id): {
                'url': url,
                'headers': {'Authorization': f'Bearer {self._mcp_token}'},
                'exposure': 'direct',
                'timeout': self._agent.timeout_sec,
            }
            for server_id, url in self._mcp_urls.items()
        }
        if self._agent.client_capabilities or self._pc_tools:
            self._listener = await asyncio.start_server(self._serve_bridge, '127.0.0.1', 0)
            port = self._listener.sockets[0].getsockname()[1]
            tools_path = self._run_dir / 'pc-mcp-tools.json'
            tools_path.write_text(json.dumps(self._pc_tools), encoding='utf-8')
            servers[PI_BRIDGE_SERVER] = {
                'command': sys.executable,
                'args': ['-m', 'fleet.pi_bridge'],
                'cwd': str(PROJECT_ROOT),
                'env': {
                    'PYTHONPATH': str(PROJECT_ROOT),
                    'FLEET_BRIDGE_PORT': str(port),
                    'FLEET_BRIDGE_TOKEN': self._token,
                    'FLEET_BRIDGE_CAPABILITIES': ','.join(self._agent.client_capabilities),
                    'FLEET_BRIDGE_PC_TOOLS': str(tools_path),
                },
                'exposure': 'direct',
                # A call can wait for the person at the PC, up to the gateway's own limit.
                'timeout': self._bridge_timeout,
            }
        mcp_path = agent_dir / 'mcp.json'
        mcp_path.touch(mode=0o600)
        mcp_path.write_text(json.dumps({'mcpServers': servers}, indent=2), encoding='utf-8')
        system_path = self._run_dir / 'system.md'
        system_path.write_text(self._agent.system or DEFAULT_SYSTEM, encoding='utf-8')

        argv = [
            self._pi_command, '--mode', 'rpc', '--no-session',
            # Nothing but the built-in MCP support: no extensions, skills, templates,
            # themes or AGENTS.md files, and no project-local configuration.
            '--no-extensions', '-e', 'builtin:mcp', '--no-skills', '--no-prompt-templates',
            '--no-themes', '--no-context-files', '--no-approve', '--offline',
            '--provider', self._agent.provider, '--model', self._agent.model,
            # Only MCP tools reach the model; pi's read, bash, edit and write stay off.
            '--tools', 'mcp__*',
            '--system-prompt', str(system_path),
        ]  # fmt: skip
        if self._agent.thinking:
            argv += ['--thinking', self._agent.thinking]
        env = {**os.environ, 'PI_CODING_AGENT_DIR': str(agent_dir)}
        log = open(self._log_path, 'ab')  # noqa: SIM115 - handed to the child process
        try:
            self._proc = subprocess.Popen(
                argv, cwd=cwd, env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=log, **group_options()
            )
        except OSError as exc:
            raise OperationError(f'pi could not be started: {exc}') from exc
        finally:
            log.close()
        threading.Thread(target=self._read, args=(loop,), daemon=True).start()

    async def ask(self, prompt: str, files: list[dict[str, Any]]) -> None:
        """Sends one request (the first, or a follow-up) to the pi session."""
        self._settled = False
        self._error = None
        self._send({'id': secrets.token_hex(4), 'type': 'prompt', **self._prompt_fields(prompt, files)})

    def _prompt_fields(self, prompt: str, files: list[dict[str, Any]]) -> dict[str, Any]:
        parts = []
        images = []
        for item in files:
            data = Path(item['path']).read_bytes()
            if item['media_type'] in IMAGE_TYPES:
                images.append({'type': 'image', 'data': base64.b64encode(data).decode('ascii'), 'mimeType': item['media_type']})
            elif b'\x00' in data[:8192]:
                parts.append(f'Attached file {item["name"]}: binary, {len(data)} bytes, not shown.')
            else:
                parts.append(f'Attached file {item["name"]}:\n{data[:MAX_ATTACHMENT_TEXT].decode("utf-8", "replace")}')
        fields: dict[str, Any] = {'message': '\n\n'.join([*parts, prompt])}
        if images:
            fields['images'] = images
        return fields

    def _send(self, command: dict[str, Any]) -> None:
        assert self._proc is not None and self._proc.stdin is not None
        try:
            self._proc.stdin.write(json.dumps(command).encode('ascii') + b'\n')
            self._proc.stdin.flush()
        except (OSError, ValueError) as exc:
            raise OperationError(f'pi stopped reading its input: {exc}') from exc

    def _read(self, loop: asyncio.AbstractEventLoop) -> None:
        assert self._proc is not None and self._proc.stdout is not None
        try:
            # Split on LF only: JSON strings may hold U+2028, which str.splitlines would break on.
            for raw in self._proc.stdout:
                try:
                    record = json.loads(raw)
                except ValueError:
                    continue
                loop.call_soon_threadsafe(self._queue.put_nowait, ('pi', record))
        finally:
            with contextlib.suppress(RuntimeError):  # the loop may already be closed
                loop.call_soon_threadsafe(self._queue.put_nowait, ('exit', None))

    async def _serve_bridge(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        """One capability request from the run's fleet-pc bridge."""
        try:
            line = await reader.readline()
            request = json.loads(line) if line else {}
            if not isinstance(request, dict) or not hmac.compare_digest(str(request.get('token', '')), self._token):
                return
            request_id = str(request.get('id') or secrets.token_hex(8))
            future: asyncio.Future[dict[str, Any]] = asyncio.get_running_loop().create_future()
            self._waiting[request_id] = future
            args = request.get('args') if isinstance(request.get('args'), dict) else {}
            await self._queue.put(('capability', {'id': request_id, 'capability': request.get('capability'), 'args': args}))
            answer = await future
            writer.write(json.dumps(answer).encode('utf-8') + b'\n')
            await writer.drain()
        except (ValueError, ConnectionError):
            pass
        finally:
            writer.close()

    # --- what the gateway's pump reads ----------------------------------------

    async def next_event(self) -> dict[str, Any]:
        """The next thing to report: progress, output, a capability request, done or error."""
        if self._discover:
            server = self._discover[0]
            return {
                'type': 'capability_request',
                'id': f'tools:{server}',
                'capability': MCP_TOOLS,
                'args': {'server': server},
            }
        while True:
            try:
                kind, item = await asyncio.wait_for(self._queue.get(), self._agent.timeout_sec)
            except TimeoutError:
                return {'type': 'error', 'message': f'pi sent nothing for {self._agent.timeout_sec:g}s'}
            if kind == 'capability':
                return {'type': 'capability_request', **item}
            if kind == 'progress':
                return {'type': 'progress', 'text': item}
            if kind == 'exit':
                if self._settled:
                    return {'type': 'done'}
                return {'type': 'error', 'message': f'pi exited before finishing: {tail(self._log_path)}'}
            event = self._translate(item)
            if event is not None:
                return event

    def _translate(self, record: dict[str, Any]) -> dict[str, Any] | None:
        kind = record.get('type')
        if kind == 'response' and not record.get('success', True):
            return {'type': 'error', 'message': f'pi rejected {record.get("command")}: {record.get("error")}'}
        if kind == 'tool_execution_start':
            name = str(record.get('toolName', ''))
            return {'type': 'progress', 'text': 'using ' + name.removeprefix('mcp__').replace('__', ': ', 1)}
        if kind == 'message_end':
            message = record.get('message') or {}
            if message.get('role') != 'assistant':
                return None
            stop = message.get('stopReason')
            text = ''.join(
                block.get('text', '') for block in message.get('content') or [] if block.get('type') == 'text'
            ).strip()
            if stop in ('error', 'aborted'):
                self._error = str(message.get('errorMessage') or stop)
                return None
            if not text:
                return None
            # Text written before tool calls is narration; the last message is the answer.
            return {'type': 'progress' if stop == 'toolUse' else 'output', 'text': text}
        if kind == 'agent_settled':
            self._settled = True
            if self._error or record.get('aborted'):
                return {'type': 'error', 'message': self._error or 'pi aborted the run'}
            return {'type': 'done'}
        return None

    async def provide(self, request_id: str, result: dict[str, Any], files: list[dict[str, Any]]) -> None:
        """Hands the PC's answer back to the bridge that is waiting for it."""
        if request_id.startswith('tools:') and self._discover and request_id == f'tools:{self._discover[0]}':
            await self._learn_tools(self._discover.pop(0), result)
            return
        future = self._waiting.pop(request_id, None)
        if future is not None and not future.done():
            future.set_result({**result, 'files': files})

    async def _learn_tools(self, server: str, result: dict[str, Any]) -> None:
        if result.get('ok'):
            tools = (result.get('result') or {}).get('tools') or []
            self._pc_tools += [{**tool, 'server': server} for tool in tools if isinstance(tool, dict) and tool.get('name')]
        else:
            # The PC said no (or could not start the server): go on without its tools.
            await self._queue.put(('progress', f'{server} is not available on this PC: {result.get("error", "refused")}'))
        if not self._discover and self._deferred is not None:
            prompt, files = self._deferred
            self._deferred = None
            await self.start()
            await self.ask(prompt, files)

    async def close(self) -> None:
        """Stops pi (which stops the MCP servers it started) and the bridge channel."""
        for future in self._waiting.values():
            if not future.done():
                future.set_result({'ok': False, 'error': 'the request was stopped'})
        self._waiting.clear()
        if self._listener is not None:
            self._listener.close()
        if self._proc is not None:
            proc = self._proc

            def stop() -> None:
                if proc.stdin is not None:
                    with contextlib.suppress(OSError):
                        proc.stdin.close()  # pi shuts down in order when its input ends
                try:
                    proc.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    terminate(proc)

            await asyncio.to_thread(stop)
