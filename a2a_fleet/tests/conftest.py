"""Fixtures: a package repository, a live gateway and a live local runtime on loopback ports."""

from __future__ import annotations

import copy
import hashlib
import secrets
import socket
import threading
import time

from pathlib import Path
from types import SimpleNamespace

import pytest
import uvicorn
import yaml

from demo.publish import DEMO, build_zip
from fleet.capabilities import LocalPolicy
from fleet.catalog import load_catalog
from fleet.gateway import Gateway, Users
from fleet.local_runtime import LocalConfig, LocalRuntime


TESTS = Path(__file__).resolve().parent

PROBE = {
    'id': 'probe',
    'version': '1.0.0',
    'description': 'Test agent that asks for whatever the prompt lists.',
    'runs_on': 'server',
    'package': {'file': 'probe-1.0.0.zip'},
    'install': {'type': 'zip'},
    'interface': {'type': 'stdio-agent', 'command': ['{python}', '{install_dir}/probe.py'], 'timeout_sec': 30},
    # disk_usage is declared here but turned off by the test PC's policy; screenshot is not declared.
    'client_capabilities': ['list_roots', 'disk_usage', 'list_dir', 'read_file'],
}
# A claude agent that never asks the PC, so tests can call it on the gateway directly as any user.
NOTES = {
    'id': 'notes-helper',
    'version': '1.0.0',
    'runs_on': 'server',
    'install': {'type': 'builtin'},
    'interface': {'type': 'claude'},
}


# The demo's question-asking stdio agent, run on the server instead of the PC.
ASKER = {
    'id': 'asker',
    'version': '1.0.0',
    'description': 'Server-run stdio agent that asks the person a question.',
    'runs_on': 'server',
    'package': {'file': 'asker-1.0.0.zip'},
    'install': {'type': 'zip'},
    'interface': {'type': 'stdio-agent', 'command': ['{python}', '{install_dir}/report_builder.py'], 'timeout_sec': 30},
}
# The demo's HTTP FAQ service, run on the PC instead of the server.
FAQ_PC = {
    'id': 'faq-pc',
    'version': '1.0.0',
    'description': 'The FAQ service, run on the PC.',
    'runs_on': 'client',
    'package': {'file': 'faq-pc-1.0.0.zip'},
    'install': {'type': 'zip'},
    'interface': {
        'type': 'http',
        'command': ['{python}', '{install_dir}/faq_service.py', '--port', '{port}'],
        'request': {'method': 'POST', 'path': '/ask', 'body': {'question': '{prompt}'}},
        'response': {'path': 'result'},
        'timeout_sec': 30,
    },
}
# notes-assistant answered by GLM through pi: the PC's MCP tools reach pi through its bridge.
NOTES_GLM = {
    'id': 'notes-assistant-glm',
    'version': '1.0.0',
    'runs_on': 'server',
    'install': {'type': 'builtin'},
    'interface': {'type': 'pi', 'provider': 'zai', 'model': 'glm-5.3', 'timeout_sec': 120},
    'mcp_servers': ['pc-notes'],
}
# Where test-only packages come from.
SOURCES = {'probe': TESTS / 'agents' / 'probe', 'asker': DEMO / 'agents' / 'report-builder', 'faq-pc': DEMO / 'agents' / 'faq-http'}


def free_port() -> int:
    with socket.socket() as sock:
        sock.bind(('127.0.0.1', 0))
        return sock.getsockname()[1]


class Server:
    """A uvicorn server in a background thread."""

    def __init__(self, app, port: int) -> None:
        self.server = uvicorn.Server(uvicorn.Config(app, host='127.0.0.1', port=port, log_level='warning'))
        self.thread = threading.Thread(target=self.server.run, daemon=True)
        self.thread.start()
        deadline = time.monotonic() + 15
        while not self.server.started:
            assert time.monotonic() < deadline, 'server did not start'
            assert self.thread.is_alive(), 'server thread died'
            time.sleep(0.05)

    def stop(self) -> None:
        self.server.should_exit = True
        self.thread.join(timeout=20)


@pytest.fixture
def published(tmp_path):
    """The demo agents plus the probe, packaged into a file:// repository with their hashes."""
    repo = tmp_path / 'repo'
    repo.mkdir()
    source = yaml.safe_load((DEMO / 'catalog.src.yaml').read_text(encoding='utf-8'))
    agents = [*source['agents'], *(copy.deepcopy(extra) for extra in (PROBE, NOTES, ASKER, FAQ_PC, NOTES_GLM))]
    for agent in agents:
        if 'package' in agent:
            folder = SOURCES.get(agent['id'], DEMO / 'agents' / agent['id'])
            agent['package']['sha256'] = build_zip(folder, repo / agent['package']['file'])
    path = tmp_path / 'catalog.yaml'
    path.write_text(yaml.safe_dump({'repo_base': repo.as_uri() + '/', 'agents': agents}), encoding='utf-8')
    return SimpleNamespace(work=tmp_path, catalog_path=path, catalog=load_catalog(path), repo=repo)


@pytest.fixture
def home(tmp_path):
    """The folder the test PC shares, with a big download and a log file in it."""
    root = tmp_path / 'home'
    (root / 'Downloads').mkdir(parents=True)
    (root / 'logs').mkdir()
    (root / 'Downloads' / 'installer.bin').write_bytes(b'\x00\x01' * 150_000)
    (root / 'logs' / 'sync.log').write_text(''.join(f'sync retry {n}\n' for n in range(5000)), encoding='utf-8')
    (tmp_path / 'secret.txt').write_text('not shared', encoding='utf-8')
    return root


@pytest.fixture
def world(published, home, tmp_path):
    """A gateway with users alice and bob, and alice's PC running a local runtime."""
    tokens = {name: secrets.token_urlsafe(32) for name in ('alice', 'bob')}
    users = Users({name: hashlib.sha256(token.encode()).hexdigest() for name, token in tokens.items()})
    gateway_port, local_port = free_port(), free_port()
    gateway_url = f'http://127.0.0.1:{gateway_port}'
    gateway = Gateway(published.catalog, tmp_path / 'gateway', users, gateway_url)
    gateway_server = Server(gateway.app(), gateway_port)

    policy = LocalPolicy.from_config({'allowed_paths': [str(home)], 'capabilities': {'disk_usage': 'deny'}})
    config = LocalConfig(gateway=gateway_url, gateway_token=tokens['alice'], policy=policy, port=local_port)
    runtime = LocalRuntime(config, tmp_path / 'pc')
    local_server = Server(runtime.app(), local_port)

    yield SimpleNamespace(
        gateway=gateway,
        gateway_server=gateway_server,
        gateway_url=gateway_url,
        runtime=runtime,
        local_url=runtime.base_url,
        local_token=runtime.token,
        tokens=tokens,
        home=home,
        work=tmp_path,
    )
    local_server.stop()
    gateway_server.stop()
