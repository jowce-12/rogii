"""Shared fixtures: a published demo repository and a live node agent on a loopback port."""

from __future__ import annotations

import socket
import threading
import time

from types import SimpleNamespace

import pytest
import uvicorn

from demo.publish import publish
from fleet.catalog import load_catalog
from fleet.node_agent import build_agent_card, build_app
from fleet.runtime import NodeRuntime


TOKEN = 'test-token-' + 'x' * 32


@pytest.fixture
def published(tmp_path):
    """Demo packages in a local directory, served to the node through a file:// repository."""
    catalog_path = publish(tmp_path, (tmp_path / 'repo').as_uri() + '/')
    return SimpleNamespace(work=tmp_path, catalog_path=catalog_path, catalog=load_catalog(catalog_path))


@pytest.fixture
def node(published):
    """A node agent served by uvicorn in a background thread."""
    runtime = NodeRuntime(published.catalog, published.work / 'node')
    with socket.socket() as sock:
        sock.bind(('127.0.0.1', 0))
        port = sock.getsockname()[1]
    url = f'http://127.0.0.1:{port}'
    app = build_app(runtime, build_agent_card('test-node', url + '/', runtime.catalog), TOKEN)
    server = uvicorn.Server(uvicorn.Config(app, host='127.0.0.1', port=port, log_level='warning'))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    deadline = time.monotonic() + 10
    while not server.started:
        assert time.monotonic() < deadline, 'node agent did not start'
        time.sleep(0.05)
    handle = SimpleNamespace(url=url, token=TOKEN, runtime=runtime, work=published.work, server=server, thread=thread)
    yield handle
    server.should_exit = True
    thread.join(timeout=15)
