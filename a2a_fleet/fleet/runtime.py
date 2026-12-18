"""What a node does locally: install tools, keep server tools running, invoke them.

Everything here is blocking and knows nothing about A2A; `node_agent` calls it
from worker threads.
"""

from __future__ import annotations

import json
import os
import signal
import socket
import subprocess
import sys
import threading
import time

from collections import defaultdict
from collections.abc import Iterator
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import httpx

from fleet import adapters, installer
from fleet.catalog import MAX_PROMPT_CHARS_AS_ARG, Catalog, CatalogError, Tool
from fleet.installer import Progress


MAX_PROMPT_CHARS = 200_000


class OperationError(RuntimeError):
    """The request was valid, but the node is not in a state to carry it out."""


@dataclass
class Running:
    """A server tool this node started and still owns."""

    proc: subprocess.Popen[bytes]
    port: int
    params: dict[str, Any]
    started_at: float
    log_path: Path


def _free_port() -> int:
    with socket.socket() as sock:
        sock.bind(('127.0.0.1', 0))
        return sock.getsockname()[1]


def _terminate(proc: subprocess.Popen[bytes]) -> None:
    """Stops a tool together with any child processes it spawned."""
    if proc.poll() is not None:
        return
    if os.name == 'nt':
        subprocess.run(
            ['taskkill', '/PID', str(proc.pid), '/T', '/F'],
            capture_output=True,
            check=False,
        )
    else:
        try:
            os.killpg(proc.pid, signal.SIGTERM)
        except ProcessLookupError:
            return
    try:
        proc.wait(timeout=10)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait(timeout=5)


def _tail(path: Path, limit: int = 600) -> str:
    try:
        return path.read_bytes()[-limit:].decode('utf-8', 'replace').strip()
    except OSError:
        return ''


class NodeRuntime:
    """Installed-tool registry plus process supervision for one machine."""

    def __init__(self, catalog: Catalog, root: Path) -> None:
        self.catalog = catalog
        self.root = root.resolve()
        (self.root / 'logs').mkdir(parents=True, exist_ok=True)
        self._registry_path = self.root / 'installed.json'
        self._installed: dict[str, dict[str, Any]] = self._load_registry()
        self._running: dict[str, Running] = {}
        self._locks: defaultdict[str, threading.Lock] = defaultdict(threading.Lock)
        self._guard = threading.Lock()

    # --- registry -----------------------------------------------------------

    def _load_registry(self) -> dict[str, dict[str, Any]]:
        try:
            return json.loads(self._registry_path.read_text(encoding='utf-8'))
        except FileNotFoundError:
            return {}

    def _save_registry(self) -> None:
        tmp = self._registry_path.with_suffix('.tmp')
        tmp.write_text(json.dumps(self._installed, indent=2), encoding='utf-8')
        os.replace(tmp, self._registry_path)

    def _lock(self, tool_id: str) -> threading.Lock:
        with self._guard:
            return self._locks[tool_id]

    def is_installed(self, tool: Tool) -> bool:
        """Whether the catalog's version of `tool` is installed on this node."""
        record = self._installed.get(tool.id)
        if not record or record['version'] != tool.version:
            return False
        if tool.install_type in ('zip', 'file'):
            return Path(record['install_dir']).is_dir()
        return True

    def _alive(self, tool_id: str) -> Running | None:
        running = self._running.get(tool_id)
        if running and running.proc.poll() is not None:
            self._running.pop(tool_id, None)
            return None
        return running

    def needs_approval(self, action: str, tool_id: Any) -> bool:
        """Whether `action` would install a tool the catalog marks as approval-gated."""
        tool = self.catalog.get(tool_id)
        return (
            action in ('install', 'ensure')
            and tool.requires_approval
            and not self.is_installed(tool)
        )

    # --- lifecycle ----------------------------------------------------------

    def install(
        self, tool_id: Any, progress: Progress, cancel: threading.Event
    ) -> dict[str, Any]:
        """Installs the catalog version of a tool. A no-op when already installed."""
        tool = self.catalog.get(tool_id)
        with self._lock(tool.id):
            return self._install_locked(tool, progress, cancel)

    def _install_locked(
        self, tool: Tool, progress: Progress, cancel: threading.Event
    ) -> dict[str, Any]:
        if self.is_installed(tool):
            return {**self._describe(tool), 'changed': False}
        if self._alive(tool.id):
            raise OperationError(
                f'{tool.id} is running an older version; stop it before installing {tool.version}'
            )
        target = installer.install(self.catalog, tool, self.root, progress, cancel)
        self._installed[tool.id] = {
            'version': tool.version,
            'install_dir': str(target),
            'installed_at': datetime.now(timezone.utc).isoformat(timespec='seconds'),
        }
        self._save_registry()
        progress(f'installed {tool.id} {tool.version}')
        return {**self._describe(tool), 'changed': True}

    def uninstall(self, tool_id: Any, progress: Progress) -> dict[str, Any]:
        """Stops and removes a tool."""
        tool = self.catalog.get(tool_id)
        with self._lock(tool.id):
            if tool.id not in self._installed:
                return {**self._describe(tool), 'changed': False}
            self._stop_locked(tool, progress)
            installer.uninstall(tool, self.root)
            del self._installed[tool.id]
            self._save_registry()
            progress(f'removed {tool.id}')
            return {**self._describe(tool), 'changed': True}

    def start(self, tool_id: Any, params: Any, progress: Progress) -> dict[str, Any]:
        """Starts a server tool and waits until its health check passes."""
        tool = self.catalog.get(tool_id)
        resolved = self._server_params(tool, params)
        with self._lock(tool.id):
            return self._start_locked(tool, resolved, progress)

    def _server_params(self, tool: Tool, params: Any) -> dict[str, Any]:
        if not tool.is_server:
            raise CatalogError(
                f'{tool.id} is a command-line tool: it needs no start, only invoke'
            )
        return tool.resolve_params(_as_mapping(params))

    def _start_locked(
        self, tool: Tool, params: dict[str, Any], progress: Progress
    ) -> dict[str, Any]:
        if not self.is_installed(tool):
            raise OperationError(f'{tool.id} is not installed on this node')
        running = self._alive(tool.id)
        if running:
            if running.params != params:
                raise OperationError(
                    f'{tool.id} is already running with {running.params}; stop it to change parameters'
                )
            return {**self._describe(tool), 'changed': False}

        install_dir = Path(self._installed[tool.id]['install_dir'])
        port = _free_port()
        argv = self._argv(tool, {**params, 'port': port})
        log_path = self.root / 'logs' / f'{tool.id}.log'
        options: dict[str, Any] = (
            {'creationflags': subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.CREATE_NO_WINDOW}
            if os.name == 'nt'
            else {'start_new_session': True}
        )
        progress(f'starting {tool.id} on 127.0.0.1:{port}')
        try:
            with open(log_path, 'ab') as log:
                proc = subprocess.Popen(
                    argv,
                    cwd=install_dir if install_dir.is_dir() else None,
                    stdin=subprocess.DEVNULL,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    **options,
                )
        except OSError as exc:
            raise OperationError(f'{tool.id} could not be started: {exc}') from exc

        try:
            self._wait_healthy(tool, proc, port, log_path)
        except BaseException:
            _terminate(proc)
            raise
        self._running[tool.id] = Running(proc, port, params, time.time(), log_path)
        progress(f'{tool.id} is healthy')
        return {**self._describe(tool), 'changed': True}

    def _wait_healthy(
        self, tool: Tool, proc: subprocess.Popen[bytes], port: int, log_path: Path
    ) -> None:
        url = f'http://127.0.0.1:{port}{tool.health_path}'
        deadline = time.monotonic() + tool.startup_timeout_sec
        with httpx.Client(trust_env=False, timeout=2.0) as client:
            while True:
                if proc.poll() is not None:
                    raise OperationError(
                        f'{tool.id} exited with code {proc.returncode} during startup: {_tail(log_path)}'
                    )
                try:
                    if client.get(url).status_code == 200:
                        return
                except httpx.HTTPError:
                    pass
                if time.monotonic() > deadline:
                    raise OperationError(
                        f'{tool.id} did not pass its health check within {tool.startup_timeout_sec:g}s'
                    )
                time.sleep(0.2)

    def stop(self, tool_id: Any, progress: Progress) -> dict[str, Any]:
        """Stops a server tool. A no-op when it is not running."""
        tool = self.catalog.get(tool_id)
        with self._lock(tool.id):
            changed = self._stop_locked(tool, progress)
            return {**self._describe(tool), 'changed': changed}

    def _stop_locked(self, tool: Tool, progress: Progress) -> bool:
        running = self._running.pop(tool.id, None)
        if not running or running.proc.poll() is not None:
            return False
        progress(f'stopping {tool.id} (pid {running.proc.pid})')
        _terminate(running.proc)
        return True

    def ensure(
        self, tool_id: Any, params: Any, progress: Progress, cancel: threading.Event
    ) -> dict[str, Any]:
        """Brings a tool to the point where it can be invoked: installed and, if a server, running."""
        tool = self.catalog.get(tool_id)
        resolved = self._server_params(tool, params) if tool.is_server else None
        with self._lock(tool.id):
            result = self._install_locked(tool, progress, cancel)
            if resolved is not None:
                started = self._start_locked(tool, resolved, progress)
                result = {**started, 'changed': result['changed'] or started['changed']}
            return result

    def stop_all(self) -> None:
        """Stops every tool this node started. Called when the agent shuts down."""
        for running in list(self._running.values()):
            _terminate(running.proc)
        self._running.clear()

    # --- invocation ---------------------------------------------------------

    def invoke(self, tool_id: Any, prompt: Any, params: Any) -> Iterator[str]:
        """Sends one prompt to a tool and yields the reply in chunks."""
        tool = self.catalog.get(tool_id)
        if not isinstance(prompt, str) or not prompt.strip():
            raise CatalogError('invoke needs a non-empty `prompt` string')
        if len(prompt) > MAX_PROMPT_CHARS:
            raise CatalogError(f'prompt is longer than {MAX_PROMPT_CHARS} characters')
        if not self.is_installed(tool):
            raise OperationError(f'{tool.id} is not installed on this node')

        if tool.is_server:
            if _as_mapping(params):
                raise CatalogError(
                    f'{tool.id} takes its parameters at start, not at invoke'
                )
            running = self._alive(tool.id)
            if not running:
                raise OperationError(f'{tool.id} is installed but not running')
            return adapters.invoke_openai_http(
                f'http://127.0.0.1:{running.port}',
                tool.chat_path,
                tool.render_model(running.params),
                prompt,
                tool.timeout_sec,
            )

        values = tool.resolve_params(_as_mapping(params))
        if tool.prompt_via == 'arg':
            if len(prompt) > MAX_PROMPT_CHARS_AS_ARG:
                raise CatalogError(
                    f'{tool.id} takes the prompt as an argument, limited to {MAX_PROMPT_CHARS_AS_ARG} characters'
                )
            values['prompt'] = prompt
        return adapters.invoke_cli(
            self._argv(tool, values), prompt, tool.prompt_via, tool.timeout_sec
        )

    def _argv(self, tool: Tool, values: dict[str, Any]) -> list[str]:
        install_dir = self._installed[tool.id]['install_dir']
        rendered = tool.render_command(
            {**values, 'install_dir': install_dir, 'python': sys.executable}
        )
        # `{install_dir}/tool.exe` should come out with the platform's separators.
        return [
            os.path.normpath(arg) if template.startswith('{install_dir}') else arg
            for template, arg in zip(tool.command, rendered, strict=True)
        ]

    # --- reporting ----------------------------------------------------------

    def _describe(self, tool: Tool) -> dict[str, Any]:
        record = self._installed.get(tool.id)
        info: dict[str, Any] = {
            'tool': tool.id,
            'interface': tool.interface,
            'catalog_version': tool.version,
            'installed_version': record['version'] if record else None,
        }
        running = self._alive(tool.id)
        if not self.is_installed(tool):
            info['state'] = 'outdated' if record else 'not-installed'
        elif not tool.is_server:
            info['state'] = 'ready'
        elif running:
            info['state'] = 'running'
            info['port'] = running.port
            info['pid'] = running.proc.pid
            info['params'] = running.params
            info['uptime_sec'] = round(time.time() - running.started_at, 1)
        else:
            info['state'] = 'stopped'
        return info

    def status(self) -> dict[str, Any]:
        """The state of every catalog tool on this node."""
        return {'tools': [self._describe(tool) for tool in self.catalog.tools.values()]}

    def describe_catalog(self) -> dict[str, Any]:
        """The catalog as a client may see it: ids, versions and parameters only."""
        return {'tools': [tool.summary() for tool in self.catalog.tools.values()]}


def _as_mapping(params: Any) -> dict[str, Any]:
    if params is None:
        return {}
    if not isinstance(params, dict):
        raise CatalogError('`params` must be an object')
    return params
