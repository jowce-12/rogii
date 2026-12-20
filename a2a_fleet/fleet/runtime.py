"""What a host does with agents: install them, keep server agents running, run them.

The gateway uses one for the agents that run on the server, and each PC's local
runtime uses one for the agents that run on the PC. Everything here is blocking
and knows nothing about A2A; callers run it in worker threads.
"""

from __future__ import annotations

import json
import os
import socket
import subprocess
import sys
import threading
import time

from collections import defaultdict
from collections.abc import Iterator
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx

from fleet import adapters, installer
from fleet.catalog import MAX_PROMPT_CHARS_AS_ARG, AgentSpec, Catalog, CatalogError
from fleet.installer import Progress
from fleet.procs import group_options, tail, terminate


MAX_PROMPT_CHARS = 200_000


class OperationError(RuntimeError):
    """The request was valid, but the host is not in a state to carry it out."""


@dataclass
class Running:
    """A server agent this host started and still owns."""

    proc: subprocess.Popen[bytes]
    port: int
    params: dict[str, Any]
    started_at: float


def _free_port() -> int:
    with socket.socket() as sock:
        sock.bind(('127.0.0.1', 0))
        return sock.getsockname()[1]


class AgentHost:
    """Installed-agent registry plus process supervision for one machine."""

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

    def _lock(self, agent_id: str) -> threading.Lock:
        with self._guard:
            return self._locks[agent_id]

    def is_installed(self, agent: AgentSpec) -> bool:
        """Whether the catalog's version of `agent` is ready on this host."""
        if not agent.needs_install:
            return True
        record = self._installed.get(agent.id)
        if not record or record['version'] != agent.version:
            return False
        if agent.install_type in ('zip', 'file'):
            return Path(record['install_dir']).is_dir()
        return True

    def _alive(self, agent_id: str) -> Running | None:
        running = self._running.get(agent_id)
        if running and running.proc.poll() is not None:
            self._running.pop(agent_id, None)
            return None
        return running

    # --- lifecycle ----------------------------------------------------------

    def install(self, agent_id: Any, progress: Progress, cancel: threading.Event) -> bool:
        """Installs the catalog version of an agent. Returns whether anything changed."""
        agent = self.catalog.get(agent_id)
        with self._lock(agent.id):
            return self._install_locked(agent, progress, cancel)

    def _install_locked(self, agent: AgentSpec, progress: Progress, cancel: threading.Event) -> bool:
        if self.is_installed(agent):
            return False
        if self._alive(agent.id):
            raise OperationError(f'{agent.id} is running an older version; stop it before installing {agent.version}')
        target = installer.install(self.catalog, agent, self.root, progress, cancel)
        self._installed[agent.id] = {
            'version': agent.version,
            'install_dir': str(target),
            'installed_at': datetime.now(UTC).isoformat(timespec='seconds'),
        }
        self._save_registry()
        progress(f'installed {agent.id} {agent.version}')
        return True

    def uninstall(self, agent_id: Any, progress: Progress) -> bool:
        """Stops and removes an agent. Returns whether anything changed."""
        agent = self.catalog.get(agent_id)
        with self._lock(agent.id):
            if agent.id not in self._installed:
                return False
            self._stop_locked(agent, progress)
            installer.uninstall(agent, self.root)
            del self._installed[agent.id]
            self._save_registry()
            progress(f'removed {agent.id}')
            return True

    def ensure(self, agent_id: Any, progress: Progress, cancel: threading.Event) -> None:
        """Makes an agent ready to run: installed and, for a server agent, started and healthy."""
        agent = self.catalog.get(agent_id)
        with self._lock(agent.id):
            self._install_locked(agent, progress, cancel)
            if agent.is_server_process and not self._alive(agent.id):
                self._start_locked(agent, progress)

    def _start_locked(self, agent: AgentSpec, progress: Progress) -> None:
        params = agent.resolve_params(None)
        install_dir = Path(self._installed[agent.id]['install_dir'])
        port = _free_port()
        argv = self.argv(agent, {**params, 'port': port})
        log_path = self.root / 'logs' / f'{agent.id}.log'
        progress(f'starting {agent.id}')
        try:
            with open(log_path, 'ab') as log:
                proc = subprocess.Popen(
                    argv,
                    cwd=install_dir if install_dir.is_dir() else None,
                    stdin=subprocess.DEVNULL,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    **group_options(),
                )
        except OSError as exc:
            raise OperationError(f'{agent.id} could not be started: {exc}') from exc
        try:
            self._wait_healthy(agent, proc, port, log_path)
        except BaseException:
            terminate(proc)
            raise
        self._running[agent.id] = Running(proc, port, params, time.time())
        progress(f'{agent.id} is ready')

    def _wait_healthy(self, agent: AgentSpec, proc: subprocess.Popen[bytes], port: int, log_path: Path) -> None:
        url = f'http://127.0.0.1:{port}{agent.health_path}'
        deadline = time.monotonic() + agent.startup_timeout_sec
        with httpx.Client(trust_env=False, timeout=2.0) as client:
            while True:
                if proc.poll() is not None:
                    raise OperationError(
                        f'{agent.id} exited with code {proc.returncode} during startup: {tail(log_path)}'
                    )
                try:
                    if client.get(url).status_code == 200:
                        return
                except httpx.HTTPError:
                    pass
                if time.monotonic() > deadline:
                    raise OperationError(
                        f'{agent.id} did not pass its health check within {agent.startup_timeout_sec:g}s'
                    )
                time.sleep(0.2)

    def stop(self, agent_id: Any, progress: Progress) -> bool:
        """Stops a server agent. Returns whether it was running."""
        agent = self.catalog.get(agent_id)
        with self._lock(agent.id):
            return self._stop_locked(agent, progress)

    def _stop_locked(self, agent: AgentSpec, progress: Progress) -> bool:
        running = self._running.pop(agent.id, None)
        if not running or running.proc.poll() is not None:
            return False
        progress(f'stopping {agent.id}')
        terminate(running.proc)
        return True

    def stop_all(self) -> None:
        """Stops every agent this host started. Called on shutdown."""
        for running in list(self._running.values()):
            terminate(running.proc)
        self._running.clear()

    # --- running agents -----------------------------------------------------

    def invoke(self, agent_id: Any, prompt: str, params: dict[str, Any] | None) -> Iterator[str]:
        """Sends one prompt to a cli, openai-http or http agent and yields the reply in chunks."""
        agent = self.catalog.get(agent_id)
        check_prompt(prompt)
        values = agent.resolve_params(params)
        if not self.is_installed(agent):
            raise OperationError(f'{agent.id} is not installed on this host')
        if agent.interface == 'openai-http':
            running = self._alive(agent.id)
            if not running:
                raise OperationError(f'{agent.id} is installed but not running')
            return adapters.invoke_openai_http(
                f'http://127.0.0.1:{running.port}',
                agent.chat_path,
                agent.render_model(running.params),
                prompt,
                agent.timeout_sec,
            )
        if agent.interface == 'http':
            if agent.command:
                running = self._alive(agent.id)
                if not running:
                    raise OperationError(f'{agent.id} is installed but not running')
                base_url = f'http://127.0.0.1:{running.port}'
            else:
                base_url = agent.url
            return adapters.invoke_http(
                base_url, agent.request, agent.response_path, {**values, 'prompt': prompt}, agent.timeout_sec
            )
        if agent.interface != 'cli':
            raise OperationError(f'{agent.id} is a {agent.interface} agent, not a one-shot one')
        if agent.prompt_via == 'arg':
            if len(prompt) > MAX_PROMPT_CHARS_AS_ARG:
                raise CatalogError(
                    f'{agent.id} takes the prompt as an argument, limited to {MAX_PROMPT_CHARS_AS_ARG} characters'
                )
            values['prompt'] = prompt
        return adapters.invoke_cli(self.argv(agent, values), prompt, agent.prompt_via, agent.timeout_sec)

    def open_stdio(self, agent_id: Any, params: dict[str, Any] | None, work_dir: Path) -> adapters.StdioAgentSession:
        """Starts one run of a stdio agent in `work_dir`."""
        agent = self.catalog.get(agent_id)
        if agent.interface != 'stdio-agent':
            raise OperationError(f'{agent.id} is not a stdio agent')
        if not self.is_installed(agent):
            raise OperationError(f'{agent.id} is not installed on this host')
        argv = self.argv(agent, agent.resolve_params(params))
        return adapters.StdioAgentSession(
            argv, work_dir, self.root / 'logs' / f'{agent.id}.log', agent.timeout_sec
        )

    def server_command(self, agent_id: Any) -> tuple[list[str], Path]:
        """Command line and working folder of an installed MCP server, with its default parameters."""
        agent = self.catalog.get(agent_id)
        if agent.interface != 'mcp':
            raise OperationError(f'{agent.id} is not an MCP server')
        if not self.is_installed(agent):
            raise OperationError(f'{agent.id} is not installed on this host')
        install_dir = Path(self._installed[agent.id]['install_dir'])
        return self.argv(agent, agent.resolve_params(None)), install_dir

    def argv(self, agent: AgentSpec, values: dict[str, Any]) -> list[str]:
        """The command line for an agent, with the host's own placeholders filled in."""
        install_dir = self._installed[agent.id]['install_dir']
        rendered = agent.render_command({**values, 'install_dir': install_dir, 'python': sys.executable})
        argv: list[str] = []
        for template, arg in zip(agent.command, rendered, strict=True):
            if template == '{python}':
                argv += python_command()
            elif template.startswith('{install_dir}'):
                argv.append(os.path.normpath(arg))  # `{install_dir}/agent.exe` with the platform's separators
            else:
                argv.append(arg)
        return argv

    # --- reporting ----------------------------------------------------------

    def state(self, agent: AgentSpec) -> str:
        """not-installed, outdated, ready, stopped or running."""
        if not self.is_installed(agent):
            return 'outdated' if agent.id in self._installed else 'not-installed'
        if not agent.is_server_process:
            return 'ready'
        return 'running' if self._alive(agent.id) else 'stopped'


def python_command() -> list[str]:
    """How to start Python here: this interpreter, or, in the packaged .exe, the one inside it."""
    if getattr(sys, 'frozen', False):
        return [sys.executable, '--run-python']  # see fleet.launcher
    return [sys.executable]


def check_prompt(prompt: Any) -> None:
    """Rejects an empty or oversized prompt."""
    if not isinstance(prompt, str) or not prompt.strip():
        raise CatalogError('the request needs some text')
    if len(prompt) > MAX_PROMPT_CHARS:
        raise CatalogError(f'the request is longer than {MAX_PROMPT_CHARS} characters')
