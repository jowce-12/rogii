"""MCP servers next to the gateway, used by a claude agent while it answers, over real A2A and real MCP."""

from __future__ import annotations

import os
import signal
import sys
import time

from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest

from test_e2e import ScriptedClaude, ask


def turn(stop_reason, *blocks):
    return SimpleNamespace(stop_reason=stop_reason, content=list(blocks))


def use(call_id, name, **arguments):
    return SimpleNamespace(type='tool_use', id=call_id, name=name, input=arguments)


def text(value):
    return SimpleNamespace(type='text', text=value)


def result_text(result):
    """All text of a tool_result, which may come as several blocks."""
    return '\n'.join(block['text'] for block in result['content'] if block['type'] == 'text')


def mcp_pids(world) -> list[int]:
    """Processes of the demo MCP server started by this test's gateway (Linux only)."""
    pids = []
    for entry in Path('/proc').iterdir():
        if not entry.name.isdigit():
            continue
        try:
            cmdline = (entry / 'cmdline').read_bytes().replace(b'\0', b' ').decode()
        except OSError:
            continue
        if 'incident_db.py' in cmdline and str(world.work) in cmdline:
            pids.append(int(entry.name))
    return pids


linux_only = pytest.mark.skipif(not sys.platform.startswith('linux'), reason='finds processes through /proc')


def test_mcp_servers_are_tools_not_agents(world):
    alice = {'Authorization': f'Bearer {world.tokens["alice"]}'}
    listing = httpx.get(world.gateway_url + '/agents', headers=alice, trust_env=False).json()['agents']
    ids = {agent['id']: agent for agent in listing}
    assert 'incident-db' not in ids
    assert ids['db-helper']['mcp_servers'] == ['incident-db']
    card = httpx.get(world.gateway_url + '/agents/incident-db/.well-known/agent-card.json', headers=alice, trust_env=False)
    assert card.status_code == 404
    local = httpx.get(world.local_url + '/agents', headers={'Authorization': f'Bearer {world.local_token}'}, trust_env=False)
    assert 'incident-db' not in [agent['id'] for agent in local.json()['agents']]


def test_claude_agent_uses_mcp_tools_and_the_pc_in_one_answer(world):
    log = str(world.home / 'logs' / 'sync.log')
    claude = ScriptedClaude(
        turn(
            'tool_use',
            text('Checking recent incidents and your sync log.'),
            use('tu_1', 'incident-db__search_incidents', since_days=7, keyword='sync'),
            use('tu_2', 'read_file', path=log, max_bytes=40, from_end=True),
        ),
        turn(
            'tool_use',
            use('tu_3', 'incident-db__get_incident', incident_id='INC-1037'),
            use('tu_4', 'incident-db__get_incident', incident_id='INC-0000'),
        ),
        turn('end_turn', text('INC-1037 explains your full disk: the sync client retries without backoff.')),
    )
    world.gateway._claude_client_factory = lambda: claude

    outcome, questions = ask(world, 'db-helper', 'Summarize last week\'s incidents that affect me', [True])

    assert outcome.ok, outcome
    assert outcome.output.startswith('INC-1037 explains your full disk')
    # Only the PC's read_file needed the person; MCP tools run on the server side without a question.
    assert [q['capability'] for q in questions] == ['read_file']

    first, second, third = claude.requests
    tools = {tool['name']: tool for tool in first['tools']}
    assert set(tools) == {
        'incident-db__search_incidents', 'incident-db__get_incident', 'list_roots', 'list_dir', 'read_file',
    }  # fmt: skip
    # MCP tools carry the schema the server published; the PC's tools are strict.
    assert tools['incident-db__get_incident']['input_schema']['required'] == ['incident_id']
    assert 'strict' not in tools['incident-db__get_incident'] and tools['read_file']['strict'] is True

    results = {item['tool_use_id']: item for item in second['messages'][-1]['content']}
    assert set(results) == {'tu_1', 'tu_2'}
    assert 'INC-1037' in result_text(results['tu_1']) and 'INC-1042' not in result_text(results['tu_1'])
    assert 'sync retry 4999' in result_text(results['tu_2'])

    results = {item['tool_use_id']: item for item in third['messages'][-1]['content']}
    assert 'without backoff' in result_text(results['tu_3']) and not results['tu_3'].get('is_error')
    assert results['tu_4']['is_error'] is True and 'no incident INC-0000' in result_text(results['tu_4'])


@linux_only
def test_a_crashed_mcp_server_is_started_again(world):
    def session(call_id):
        return [
            turn('tool_use', use(call_id, 'incident-db__search_incidents', since_days=30, keyword='')),
            turn('end_turn', text(f'done {call_id}')),
        ]

    claude = ScriptedClaude(*session('a'), *session('b'))
    world.gateway._claude_client_factory = lambda: claude
    assert ask(world, 'db-helper', 'first')[0].ok
    [pid] = mcp_pids(world)
    os.kill(pid, signal.SIGKILL)

    outcome, _ = ask(world, 'db-helper', 'second')
    assert outcome.ok and outcome.output == 'done b'
    [result] = claude.requests[3]['messages'][-1]['content']
    assert not result.get('is_error') and 'INC-1021' in result_text(result)
    assert mcp_pids(world) and mcp_pids(world) != [pid]


@linux_only
def test_gateway_shutdown_stops_its_mcp_servers(world):
    claude = ScriptedClaude(
        turn('tool_use', use('a', 'incident-db__search_incidents', since_days=7, keyword='')),
        turn('end_turn', text('ok')),
    )
    world.gateway._claude_client_factory = lambda: claude
    assert ask(world, 'db-helper', 'anything')[0].ok
    assert len(mcp_pids(world)) == 1
    world.gateway_server.stop()
    deadline = time.monotonic() + 10
    while mcp_pids(world):
        assert time.monotonic() < deadline, 'MCP server still running after shutdown'
        time.sleep(0.1)
