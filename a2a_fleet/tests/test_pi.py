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
from fleet import client
from test_e2e import ask, audit
from test_mcp import mcp_pids


PI = os.environ.get('FLEET_TEST_PI') or shutil.which('pi')
needs_pi = pytest.mark.skipif(not PI, reason='pi is not installed')
linux_only_needs_pi = pytest.mark.skipif(not PI or not sys.platform.startswith('linux'),
                                         reason='needs pi, and /proc to count processes')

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


def run_processes(world, only_pi: bool = False) -> list[int]:
    """Processes started for this test's pi conversations: pi and the MCP bridge it starts.

    pi renames its process to "pi", so its command line shows no paths; its
    environment (which its children inherit) still names the agent folder in
    the gateway's conversations folder.
    """
    if not sys.platform.startswith('linux'):
        return []
    marker = f'PI_CODING_AGENT_DIR={world.work / "gateway" / "conversations"}'.encode()
    found = []
    for entry in Path('/proc').iterdir():
        if entry.name.isdigit():
            try:
                environ = (entry / 'environ').read_bytes()
                cmdline = (entry / 'cmdline').read_bytes()
            except OSError:
                continue
            ours = any(item.startswith(marker) for item in environ.split(b'\0'))
            if ours and (not only_pi or cmdline.split(b'\0')[0].strip() == b'pi'):
                found.append(int(entry.name))
    return found


def pi_processes(world) -> list[int]:
    """The pi processes alone."""
    return run_processes(world, only_pi=True)


def settled(world):
    """Closes the open conversations by idling them out, then checks nothing is left behind."""
    world.gateway.conversation_idle = 0
    deadline = time.monotonic() + 15
    while (
        run_processes(world)
        or world.gateway.conversations
        or any((world.work / 'gateway' / 'work').iterdir())
        or any((world.work / 'gateway' / 'conversations').iterdir())
    ):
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
        session = PiSession(agent, pi_command='pi', mcp_urls={}, mcp_token='unused', models_file=None,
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


def ask_in(world, agent, text, context_id):
    import asyncio

    async def decide(_consent, _question):
        return True

    return asyncio.run(client.ask(world.local_url, world.local_token, agent, text, decide=decide, context_id=context_id))


@needs_pi
def test_a_follow_up_goes_to_the_same_pi_session(world, glm):
    fake = glm(text('INC-1037 was the worst.'), text('It is still being monitored.'))
    first, _ = ask(world, 'db-helper-glm', 'Which incident last week was the worst?')
    assert first.ok
    [pid] = pi_processes(world)
    second = ask_in(world, 'db-helper-glm', 'Is it fixed?', first.context_id)
    assert second.ok and second.output == 'It is still being monitored.'
    assert pi_processes(world) == [pid]  # the same pi process answered the follow-up
    contents = [str(message.get('content')) for message in fake.requests[1]['messages']]
    assert any('Which incident last week' in item for item in contents)
    assert any('INC-1037 was the worst.' in item for item in contents)
    settled(world)


@linux_only_needs_pi
def test_pi_conversations_share_one_mcp_server_process(world, glm):
    search = tools(('mcp__incident_db__search_incidents', {'since_days': 30, 'keyword': ''}))
    fake = glm(search, text('first'), search, text('second'))
    assert ask(world, 'db-helper-glm', 'one')[0].ok
    assert ask(world, 'db-helper-glm', 'two')[0].ok  # a second conversation, so a second pi process
    assert len(pi_processes(world)) == 2
    assert len(mcp_pids(world)) == 1  # but both reached the one incident-db the gateway runs
    assert 'INC-1021' in ' '.join(str(m.get('content')) for m in fake.requests[3]['messages'] if m['role'] == 'tool')
    settled(world)
    assert len(mcp_pids(world)) == 1  # the shared server outlives conversations, until the gateway stops


@needs_pi
def test_the_mcp_proxy_opens_only_what_a_conversation_was_granted(world, glm):
    import httpx

    glm(text('ok'))
    assert ask(world, 'db-helper-glm', 'start the proxy')[0].ok
    proxy = world.gateway.mcp_proxy
    url = proxy.url('incident-db')
    body = {'jsonrpc': '2.0', 'id': 1, 'method': 'tools/list'}

    def post(token):
        headers = {'Authorization': f'Bearer {token}'} if token else {}
        return httpx.post(url, json=body, headers=headers, trust_env=False)

    assert post(None).status_code == 401
    assert post('x' * 43).status_code == 401
    assert post(proxy.grant([])).status_code == 403
    granted = proxy.grant(['incident-db'])
    listing = post(granted).json()
    assert {tool['name'] for tool in listing['result']['tools']} == {'search_incidents', 'get_incident'}
    proxy.revoke(granted)
    assert post(granted).status_code == 401
    [conversation_grant] = [c.grant for c in world.gateway._conversations.values()]
    assert post(conversation_grant).status_code == 200
    settled(world)
    assert post(conversation_grant).status_code == 401  # closing the conversation revoked its token


@needs_pi
@pytest.mark.parametrize('approve_call', [True, False])
def test_glm_through_pi_uses_an_mcp_server_on_the_pc(world, glm, approve_call):
    fake = glm(
        tools(('mcp__fleet_pc__pc_notes__add_note', {'text': 'Buy milk'})),
        text('Saved.'),
    )

    outcome, questions = ask(world, 'notes-assistant-glm', 'Remember to buy milk', [True, approve_call])

    assert outcome.ok, outcome
    assert outcome.output == 'Saved.'
    first, second = fake.requests
    names = {tool['function']['name'] for tool in first['tools']}
    assert [(q['kind'], q['agent']) for q in questions] == [('install', 'pc-notes'), ('mcp_call', 'notes-assistant-glm')]
    # pi writes '-' in server and tool names as '_'.
    assert names == {'mcp__fleet_pc__pc_notes__add_note', 'mcp__fleet_pc__pc_notes__list_notes'}
    [result] = tool_messages(second).values()
    notes_file = world.work / 'pc' / 'agents' / 'pc-notes' / 'data' / 'notes.json'
    if approve_call:
        assert '"number":1' in result and 'Buy milk' in notes_file.read_text(encoding='utf-8')
    else:
        assert 'declined by the user' in result and not notes_file.exists()
    settled(world)
