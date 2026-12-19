"""A gateway and a PC's local runtime, talking real A2A (JSON-RPC + SSE) on loopback ports."""

from __future__ import annotations

import asyncio
import json
import time

from types import SimpleNamespace

import httpx
import pytest

from a2a.client import A2ACardResolver, ClientConfig, ClientFactory
from a2a.helpers import new_text_part
from a2a.types import CancelTaskRequest, Message, Role, SendMessageRequest, TaskState
from a2a.utils.errors import A2AError

from fleet import client


def ask(world, agent, text, answers=(), *, base=None, token=None, files=(), params=None, delay=0.0):
    """Sends one request through `client.ask`; consent questions are answered from `answers`."""
    pending = list(answers)
    questions: list[dict] = []

    async def decide(consent, _question):
        questions.append(consent)
        await asyncio.sleep(delay)
        return pending.pop(0) if pending else False

    outcome = asyncio.run(
        client.ask(
            base or world.local_url, token or world.local_token, agent, text,
            files=tuple(files), params=params, decide=decide,
        )  # fmt: skip
    )
    return outcome, questions


def audit(world):
    path = world.runtime.audit.path
    return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []


def wait_until(condition, timeout=10.0):
    deadline = time.monotonic() + timeout
    while not condition():
        assert time.monotonic() < deadline, 'condition not reached in time'
        time.sleep(0.05)


@pytest.mark.parametrize('approve', [True, False])
def test_server_agent_reads_the_pc_only_as_far_as_the_person_agrees(world, approve):
    outcome, questions = ask(world, 'pc-doctor', 'Why is my disk full?', [approve])

    assert outcome.ok, outcome
    assert 'Downloads' in outcome.output and 'installer.bin' in outcome.output
    # Only read_file is `ask`; everything else was answered by the PC's policy without a question.
    assert [(q['kind'], q['capability']) for q in questions] == [('capability', 'read_file')]
    assert questions[0]['args']['path'].endswith('sync.log')
    if approve:
        assert 'sync retry 4999' in outcome.output
    else:
        assert 'declined by the user' in outcome.output and 'sync retry' not in outcome.output
    records = audit(world)
    assert records[-1]['capability'] == 'read_file'
    assert records[-1]['decision'] == ('approved' if approve else 'refused')
    # disk_usage is declared by the agent but turned off on this PC.
    assert any(r['capability'] == 'disk_usage' and r['decision'] == 'deny' for r in records)
    assert world.gateway.waiting == 0


def test_the_pc_refuses_what_its_rules_do_not_allow_without_asking(world):
    secret = str(world.work / 'secret.txt')
    requests = [
        ['read_file', {'path': secret, 'max_bytes': 50, 'from_end': False}],
        ['read_file', {'path': str(world.home / '..' / 'secret.txt'), 'max_bytes': 50, 'from_end': False}],
        ['read_file', {'path': 'logs/sync.log', 'max_bytes': 50, 'from_end': False}],
        ['screenshot', {}],
        ['disk_usage', {'path': str(world.home)}],
        ['list_roots', {}],
    ]
    outcome, questions = ask(world, 'probe', json.dumps(requests))

    assert outcome.ok, outcome
    assert questions == []
    answers = [json.loads(line) for line in outcome.output.splitlines() if line.strip()]
    assert [a['ok'] for a in answers] == [False, False, False, False, False, True]
    assert 'outside the folders' in answers[0]['error']
    assert 'outside the folders' in answers[1]['error']
    assert 'not an absolute path' in answers[2]['error']
    assert 'not declared' in answers[3]['error']  # stopped at the gateway, never reached the PC
    assert 'turned off on this PC' in answers[4]['error']
    assert answers[5]['result'] == {'roots': [str(world.home.resolve())]}
    assert 'not shared' not in outcome.output
    capabilities = [r['capability'] for r in audit(world)]
    assert 'screenshot' not in capabilities and capabilities.count('read_file') == 3


def test_agents_that_ask_the_pc_cannot_be_called_around_the_local_runtime(world):
    with pytest.raises(A2AError, match='Required extensions'):
        ask(world, 'probe', '[]', base=world.gateway_url, token=world.tokens['alice'])
    # An agent that never asks the PC can be called on the gateway directly.
    outcome, _ = ask(world, 'mini-llm', 'direct', base=world.gateway_url, token=world.tokens['alice'])
    assert outcome.ok and outcome.output == '[mini-1] You said: direct'


def test_attachments_go_only_to_agents_that_take_them(world, tmp_path):
    report = tmp_path / 'report.txt'
    report.write_text('Quarterly report\nRevenue grew.\nRevenue drivers were renewals.\n', encoding='utf-8')
    outcome, questions = ask(world, 'doc-summarizer', 'Summarize', files=[report])
    assert outcome.ok and questions == []
    assert 'report.txt: 3 lines, 8 words' in outcome.output
    assert 'frequent words: revenue' in outcome.output

    outcome, _ = ask(world, 'mini-llm', 'hello', files=[report])
    assert outcome.state == 'rejected' and 'does not take attachments' in outcome.detail
    wait_until(lambda: not any((world.work / 'gateway' / 'work').iterdir()))


def test_shared_server_agent_streams_its_reply(world):
    outcome, questions = ask(world, 'mini-llm', 'one two three four five')
    assert outcome.ok and questions == []
    assert outcome.output == '[mini-1] You said: one two three four five'


def test_pc_run_agent_is_installed_only_after_the_person_agrees(world):
    outcome, questions = ask(world, 'echo-cli', 'hello', [False])
    assert outcome.state == 'rejected' and [q['kind'] for q in questions] == ['install']
    host = world.runtime.host
    assert host.state(host.catalog.get('echo-cli')) == 'not-installed'

    outcome, questions = ask(world, 'echo-cli', 'hello there', [True], params={'upper': 'true'})
    assert outcome.ok and outcome.output.strip() == 'ECHO-CLI HEARD 2 WORDS: HELLO THERE'
    assert (world.work / 'pc' / 'agents' / 'echo-cli' / '1.0.0' / 'echo_cli.py').is_file()

    outcome, questions = ask(world, 'echo-cli', 'again')
    assert outcome.ok and questions == []
    assert [r['decision'] for r in audit(world)] == ['refused', 'approved']


def test_who_may_use_what(world):
    def get(base, path, token=None):
        headers = {'Authorization': f'Bearer {token}'} if token else {}
        return httpx.get(base + path, headers=headers, trust_env=False)

    bob = world.tokens['bob']
    assert 'mini-llm' not in [a['id'] for a in get(world.gateway_url, '/agents', bob).json()['agents']]
    assert get(world.gateway_url, '/agents/mini-llm/.well-known/agent-card.json', bob).status_code == 403
    assert get(world.gateway_url, '/agents', 'x' * 40).status_code == 401
    assert get(world.gateway_url, '/client-catalog').status_code == 401
    assert get(world.local_url, '/agents').status_code == 401
    assert get(world.local_url, '/agents', world.tokens['alice']).status_code == 401  # the gateway token is not the local one
    local = get(world.local_url, '/agents', world.local_token).json()['agents']
    assert {a['id']: a['runs_on'] for a in local}['echo-cli'] == 'client'
    assert all(a['url'].startswith(world.local_url) for a in local)


def test_a_request_waiting_too_long_on_the_pc_is_stopped(world):
    world.gateway.park_timeout = 0.5
    outcome, questions = ask(world, 'pc-doctor', 'disk?', [True], delay=2.0)
    assert len(questions) == 1
    assert outcome.state == 'failed' and 'waited too long' in outcome.detail
    assert world.gateway.waiting == 0
    wait_until(lambda: not any((world.work / 'gateway' / 'work').iterdir()))


async def _local_client(world, agent):
    http = httpx.AsyncClient(headers={'Authorization': f'Bearer {world.local_token}'}, trust_env=False, timeout=30)
    card = await A2ACardResolver(http, f'{world.local_url}/agents/{agent}').get_agent_card()
    return http, ClientFactory(ClientConfig(httpx_client=http)).create(card)


async def _until_question(a2a, text):
    message = Message(role=Role.ROLE_USER, message_id='m1', parts=[new_text_part(text)])
    task_id, state = '', TaskState.TASK_STATE_UNSPECIFIED
    async for event in a2a.send_message(SendMessageRequest(message=message)):
        if event.HasField('task'):
            task_id, state = event.task.id, event.task.status.state
        elif event.HasField('status_update'):
            task_id, state = event.status_update.task_id, event.status_update.status.state
    assert state == TaskState.TASK_STATE_INPUT_REQUIRED
    return task_id


def test_cancelling_on_the_pc_stops_the_agent_on_the_server(world):
    async def scenario():
        http, a2a = await _local_client(world, 'pc-doctor')
        try:
            task_id = await _until_question(a2a, 'disk?')
            assert world.gateway.waiting == 1
            return (await a2a.cancel_task(CancelTaskRequest(id=task_id))).status.state
        finally:
            await http.aclose()

    assert asyncio.run(scenario()) == TaskState.TASK_STATE_CANCELED
    wait_until(lambda: world.gateway.waiting == 0)
    wait_until(lambda: not any((world.work / 'gateway' / 'work').iterdir()))


def test_gateway_shutdown_stops_agents_waiting_on_a_pc(world):
    async def scenario():
        http, a2a = await _local_client(world, 'pc-doctor')
        try:
            await _until_question(a2a, 'disk?')
        finally:
            await http.aclose()

    asyncio.run(scenario())
    assert world.gateway.waiting == 1
    world.gateway_server.stop()
    assert world.gateway.waiting == 0
    assert not any((world.work / 'gateway' / 'work').iterdir())


class ScriptedClaude:
    """Stands in for the Claude API: returns canned responses and keeps every request."""

    def __init__(self, *responses):
        self._responses = list(responses)
        self.requests: list[dict] = []
        self.beta = SimpleNamespace(messages=SimpleNamespace(create=self._create))

    async def _create(self, **request):
        self.requests.append({**request, 'messages': list(request['messages'])})
        return self._responses.pop(0)


def test_claude_agent_pauses_while_the_pc_decides(world):
    log = str(world.home / 'logs' / 'sync.log')
    claude = ScriptedClaude(
        SimpleNamespace(
            stop_reason='tool_use',
            content=[
                SimpleNamespace(type='text', text='Let me look.'),
                SimpleNamespace(type='tool_use', id='tu_1', name='list_roots', input={}),
                SimpleNamespace(type='tool_use', id='tu_2', name='read_file',
                                input={'path': log, 'max_bytes': 40, 'from_end': True}),  # fmt: skip
            ],
        ),
        SimpleNamespace(stop_reason='end_turn', content=[SimpleNamespace(type='text', text='The sync log keeps growing.')]),
    )
    world.gateway._claude_client_factory = lambda: claude

    outcome, questions = ask(world, 'pc-assistant', 'What is filling my disk?', [True])

    assert outcome.ok and outcome.output == 'The sync log keeps growing.'
    assert [q['capability'] for q in questions] == ['read_file']
    first, second = claude.requests
    assert first['model'] == 'claude-opus-5-5' and first['fallbacks'] == 'default'
    names = [tool['name'] for tool in first['tools']]
    assert names == ['system_info', 'list_roots', 'disk_usage', 'list_dir', 'read_file', 'screenshot']
    assert all(tool['strict'] and tool['input_schema']['additionalProperties'] is False for tool in first['tools'])
    results = second['messages'][-1]
    assert results['role'] == 'user'
    assert [item['tool_use_id'] for item in results['content']] == ['tu_1', 'tu_2']
    assert not any(item.get('is_error') for item in results['content'])
    assert 'sync retry 4999' in results['content'][1]['content'][0]['text']


def test_the_pc_checks_declarations_itself_too(world):
    # Even if a gateway passed an undeclared request along, the PC would refuse it on its own.
    decision, reason = world.runtime.vet('probe', {'capability': 'screenshot', 'args': {}})
    assert decision == 'deny' and 'not declared' in reason
    decision, reason = world.runtime.vet('doc-summarizer', {'capability': 'list_roots', 'args': {}})
    assert decision == 'deny' and 'not declared' in reason
