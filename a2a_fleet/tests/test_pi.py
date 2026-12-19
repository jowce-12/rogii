"""pi agents: the real pi CLI in RPC mode, its model endpoint replaced by a scripted OpenAI-compatible server.

The catalog's own settings are used (provider zai, model glm-5.3); only the
zai provider's base URL is pointed at the stand-in, through --pi-models.
Tests that run pi are skipped when it is not installed (set FLEET_TEST_PI to its path, or put pi on PATH).
"""

from __future__ import annotations

import json
import os
import shutil
import sys
import time

from pathlib import Path

import pytest

from fake_openai import FakeOpenAI, text, tools
from test_e2e import ask, audit


PI = os.environ.get('FLEET_TEST_PI') or shutil.which('pi')
needs_pi = pytest.mark.skipif(not PI, reason='pi is not installed')

PC_TOOLS = {'mcp__fleet_pc__list_roots', 'mcp__fleet_pc__list_dir', 'mcp__fleet_pc__read_file'}
DB_TOOLS = {'mcp__incident_db__search_incidents', 'mcp__incident_db__get_incident'}


@pytest.fixture
def glm(world, tmp_path):
    """Points the world's gateway at pi, and pi's zai provider at a scripted endpoint."""
    fakes: list[FakeOpenAI] = []

    def script(*replies):
        fake = FakeOpenAI(*replies)
        fakes.append(fake)
        models = tmp_path / 'pi-models.json'
        models.write_text(json.dumps({'providers': {'zai': {'baseUrl': fake.base_url, 'apiKey': 'test-key'}}}))
        world.gateway.pi_command = PI
        world.gateway.pi_models = models
        return fake

    yield script
    for fake in fakes:
        fake.close()


def tool_messages(request):
    return {message['tool_call_id']: str(message['content']) for message in request['messages'] if message['role'] == 'tool'}


def pi_processes(world) -> list[int]:
    if not sys.platform.startswith('linux'):
        return []
    marker = str(world.work / 'gateway' / 'work')
    found = []
    for entry in Path('/proc').iterdir():
        if entry.name.isdigit():
            try:
                cmdline = (entry / 'cmdline').read_bytes().replace(b'\0', b' ').decode()
            except OSError:
                continue
            if marker in cmdline:
                found.append(int(entry.name))
    return found


def settled(world):
    deadline = time.monotonic() + 15
    while pi_processes(world) or any((world.work / 'gateway' / 'work').iterdir()):
        assert time.monotonic() < deadline, 'pi run was not cleaned up'
        time.sleep(0.1)
    assert world.gateway.waiting == 0


@needs_pi
@pytest.mark.parametrize('approve', [True, False])
def test_glm_through_pi_uses_the_mcp_server_and_the_pc(world, glm, approve):
    log = str(world.home / 'logs' / 'sync.log')
    fake = glm(
        tools(
            ('mcp__incident_db__search_incidents', {'since_days': 7, 'keyword': 'sync'}),
            ('mcp__fleet_pc__read_file', {'path': log, 'max_bytes': 40, 'from_end': True}),
        ),
        text('INC-1037 explains your full disk.'),
    )

    outcome, questions = ask(world, 'db-helper-glm', 'Summarize last week and check my disk', [approve])

    assert outcome.ok, outcome
    assert outcome.output == 'INC-1037 explains your full disk.'
    assert [q['capability'] for q in questions] == ['read_file']

    first, second = fake.requests
    assert first['model'] == 'glm-5.3'
    names = {tool['function']['name'] for tool in first['tools']}
    # Only the catalog's MCP tools and the declared PC capabilities; pi's read/bash/edit/write stay off.
    assert names == DB_TOOLS | PC_TOOLS
    assert first['messages'][0]['content'].startswith('You help the user with questions about their work')
    results = tool_messages(second)
    db, pc = (results[key] for key in sorted(results))
    assert 'INC-1037' in db and 'INC-1042' not in db
    if approve:
        assert 'sync retry 4999' in pc
    else:
        assert 'declined by the user' in pc and 'sync retry' not in pc
    assert audit(world)[-1]['decision'] == ('approved' if approve else 'refused')
    settled(world)


@needs_pi
def test_a_user_gets_only_the_mcp_servers_they_may_use(world, glm):
    import dataclasses

    catalog = world.gateway.catalog
    catalog.agents['incident-db'] = dataclasses.replace(catalog.agents['incident-db'], allowed_users=('bob',))
    fake = glm(text('No incident data for you.'))
    outcome, _ = ask(world, 'db-helper-glm', 'anything')
    assert outcome.ok
    assert {tool['function']['name'] for tool in fake.requests[0]['tools']} == PC_TOOLS
    settled(world)


@needs_pi
def test_a_model_endpoint_failure_fails_the_task(world, glm):
    glm()  # nothing scripted: the endpoint answers 500
    outcome, _ = ask(world, 'db-helper-glm', 'anything')
    assert outcome.state == 'failed'
    assert outcome.detail
    settled(world)


def test_missing_pi_is_reported(world, glm):
    glm(text('unused'))
    world.gateway.pi_command = str(world.work / 'no-such-pi')
    outcome, _ = ask(world, 'db-helper-glm', 'anything')
    assert outcome.state == 'failed' and 'pi is not installed' in outcome.detail


def test_the_bridge_channel_only_answers_its_own_run(published, tmp_path):
    """A process that does not hold this run's token cannot inject capability requests."""
    import asyncio

    from fleet.pi_agent import PiSession

    agent = published.catalog.get('db-helper-glm')

    async def scenario():
        session = PiSession(agent, 'x', [], pi_command='pi', mcp_servers=[], models_file=None,
                            run_dir=tmp_path / 'run', bridge_timeout=5)  # fmt: skip
        listener = await asyncio.start_server(session._serve_bridge, '127.0.0.1', 0)
        port = listener.sockets[0].getsockname()[1]

        async def send(token):
            reader, writer = await asyncio.open_connection('127.0.0.1', port)
            writer.write(json.dumps({'token': token, 'id': 'r1', 'capability': 'list_roots', 'args': {}}).encode() + b'\n')
            await writer.drain()
            return reader, writer

        reader, writer = await send('wrong')
        assert await asyncio.wait_for(reader.readline(), 5) == b''  # closed without an answer
        writer.close()
        assert session._queue.empty()

        reader, writer = await send(session._token)
        kind, request = await asyncio.wait_for(session._queue.get(), 5)
        assert (kind, request['capability'], request['id']) == ('capability', 'list_roots', 'r1')
        await session.provide('r1', {'ok': True, 'result': {'roots': []}}, [])
        assert json.loads(await asyncio.wait_for(reader.readline(), 5)) == {'ok': True, 'result': {'roots': []}, 'files': []}
        writer.close()
        listener.close()

    asyncio.run(scenario())
