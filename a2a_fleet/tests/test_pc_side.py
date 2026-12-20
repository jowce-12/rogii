"""Agents on the PC side, whatever form they take: stdio agents that ask the person, MCP servers on the
PC used by server-side agents, and agents with their own HTTP API. Real A2A, MCP and HTTP throughout."""

from __future__ import annotations

import asyncio
import dataclasses
import json

from pathlib import Path

import httpx
import pytest

from fleet import client
from fleet.protocol import MCP_CALL, MCP_TOOLS
from test_e2e import ScriptedClaude, ask, audit, wait_until
from test_mcp import result_text, text, turn, use


NOTES_FILE = Path('pc') / 'agents' / 'pc-notes' / 'data' / 'notes.json'


def converse(world, agent, prompt, consents=(), replies=(), files=(), params=None):
    """client.ask with consent answers and text answers; returns (outcome, consents asked, questions asked)."""
    consents, replies = list(consents), list(replies)
    asked_consent: list[dict] = []
    asked: list[str] = []

    async def decide(consent, _question):
        asked_consent.append(consent)
        return consents.pop(0) if consents else False

    async def answer(question):
        asked.append(question)
        return replies.pop(0) if replies else None

    outcome = asyncio.run(
        client.ask(world.local_url, world.local_token, agent, prompt,
                   files=tuple(files), params=params, decide=decide, answer=answer)  # fmt: skip
    )
    return outcome, asked_consent, asked


def mcp_records(world):
    return [record for record in audit(world) if record.get('mcp_server')]


def no_local_runs_left(world):
    work = world.work / 'pc' / 'work'
    return not world.runtime.pending and (not work.exists() or not any(work.iterdir()))


# --- stdio agents that ask the person ---------------------------------------


def test_a_pc_run_stdio_agent_asks_the_person_and_reads_the_pc_itself(world, tmp_path):
    notes = tmp_path / 'notes.txt'
    notes.write_text('Shipped the installer.\nFixed two bugs.\n', encoding='utf-8')

    outcome, consents, questions = converse(world, 'report-builder', 'Team A', [True], ['week 51'], files=[notes])

    assert outcome.ok, outcome
    assert [c['kind'] for c in consents] == ['install']
    assert questions == ['Which period does the report cover? (for example: this week)']
    assert outcome.output.startswith('# Status report: Team A')
    assert 'Period: week 51' in outcome.output
    assert 'notes.txt: 2 lines, 6 words' in outcome.output
    assert 'Prepared on ' in outcome.output
    wait_until(lambda: no_local_runs_left(world))


def test_an_unanswered_question_stops_the_pc_run_agent(world):
    outcome, _, questions = converse(world, 'report-builder', 'Team A', [True], [])
    assert outcome.state == 'input-required' and len(questions) == 1
    # The client gave up and cancelled: the waiting process and its folder are gone.
    wait_until(lambda: no_local_runs_left(world))


def test_a_server_run_stdio_agent_asks_through_the_pc(world):
    outcome, consents, questions = converse(world, 'asker', 'Team B', [], ['Q4'])
    assert outcome.ok, outcome
    assert consents == [] and len(questions) == 1  # a server agent is installed on the server, with no question
    assert 'Period: Q4' in outcome.output
    assert world.gateway.waiting == 0

    outcome, _, _ = converse(world, 'asker', 'Team B', [], [])
    assert outcome.state == 'input-required'
    wait_until(lambda: world.gateway.waiting == 0)
    wait_until(lambda: not any((world.work / 'gateway' / 'work').iterdir()))


def test_an_empty_answer_reaches_the_agent_as_no_answer(world):
    outcome, _, _ = converse(world, 'asker', 'Team C', [], [''])
    assert outcome.ok and 'Period: this week (no answer given)' in outcome.output


# --- MCP servers on the PC, used by agents on the server --------------------


def test_a_pc_mcp_server_is_installed_on_consent_and_each_call_is_asked(world):
    claude = ScriptedClaude(
        turn('tool_use', text('Saving it.'), use('tu_1', 'pc-notes__add_note', text='Buy milk')),
        turn('tool_use', use('tu_2', 'pc-notes__list_notes', keyword='')),
        turn('end_turn', text('Saved as note 1.')),
    )
    world.gateway._claude_client_factory = lambda: claude

    outcome, consents, _ = converse(world, 'notes-assistant', 'Remember to buy milk', [True, True, False])

    assert outcome.ok, outcome
    assert outcome.output == 'Saved as note 1.'
    install, first_call, second_call = consents
    assert install['kind'] == 'install' and install['agent'] == 'pc-notes' and install['used_by'] == 'notes-assistant'
    assert first_call['kind'] == 'mcp_call' and first_call['agent'] == 'notes-assistant'
    assert first_call['args'] == {'server': 'pc-notes', 'tool': 'add_note', 'arguments': {'text': 'Buy milk'}}
    assert second_call['args']['tool'] == 'list_notes'

    first, second, third = claude.requests
    tools = {tool['name']: tool for tool in first['tools']}
    assert set(tools) == {'pc-notes__add_note', 'pc-notes__list_notes'}
    assert tools['pc-notes__add_note']['input_schema']['required'] == ['text']
    assert tools['pc-notes__add_note']['description'].startswith("[pc-notes, on the user's PC]")
    [saved] = second['messages'][-1]['content']
    assert not saved.get('is_error') and '"number":1' in result_text(saved)
    [refused] = third['messages'][-1]['content']
    assert refused['is_error'] is True and 'declined by the user' in result_text(refused)

    notes = json.loads((world.work / NOTES_FILE).read_text(encoding='utf-8'))
    assert [note['text'] for note in notes] == ['Buy milk']
    records = mcp_records(world)
    assert [(r['request'], r['decision'], r['ok']) for r in records] == [
        (MCP_TOOLS, 'approved', True), (MCP_CALL, 'approved', True), (MCP_CALL, 'refused', False),
    ]  # fmt: skip
    assert records[0]['install'] == '1.0.0' and records[1]['arguments'] == {'text': 'Buy milk'}

    # Next time the server is there: no install question, and the PC's rule can let calls through.
    world.runtime.policy = dataclasses.replace(world.runtime.policy, mcp_rules={'pc-notes': 'allow'})
    claude = ScriptedClaude(
        turn('tool_use', use('tu_3', 'pc-notes__list_notes', keyword='milk')),
        turn('end_turn', text('You have one note.')),
    )
    world.gateway._claude_client, world.gateway._claude_client_factory = None, lambda: claude
    outcome, consents, _ = converse(world, 'notes-assistant', 'What did I note?')
    assert outcome.ok and consents == []
    [found] = claude.requests[1]['messages'][-1]['content']
    assert 'Buy milk' in result_text(found)


def test_without_the_install_the_agent_answers_without_the_pc_tools(world):
    claude = ScriptedClaude(turn('end_turn', text('I cannot reach your notes.')))
    world.gateway._claude_client_factory = lambda: claude

    outcome, consents, _ = converse(world, 'notes-assistant', 'List my notes', [False])

    assert outcome.ok and outcome.output == 'I cannot reach your notes.'
    assert [c['kind'] for c in consents] == ['install']
    assert claude.requests[0].get('tools') in (None, [])
    host = world.runtime.host
    assert host.state(host.catalog.get('pc-notes')) == 'not-installed'
    assert [(r['request'], r['decision']) for r in mcp_records(world)] == [(MCP_TOOLS, 'refused')]


def test_a_server_turned_off_on_the_pc_is_never_installed_or_called(world):
    world.runtime.policy = dataclasses.replace(world.runtime.policy, mcp_rules={'pc-notes': 'deny'})
    claude = ScriptedClaude(turn('end_turn', text('No notes tool here.')))
    world.gateway._claude_client_factory = lambda: claude

    outcome, consents, _ = converse(world, 'notes-assistant', 'List my notes', [True])

    assert outcome.ok and consents == []
    assert claude.requests[0].get('tools') in (None, [])
    assert not (world.work / 'pc' / 'agents' / 'pc-notes').exists()
    [record] = mcp_records(world)
    assert record['decision'] == 'deny' and 'turned off on this PC' in record['error']


def test_the_pc_checks_mcp_requests_itself_too(world):
    runtime = world.runtime
    call = {'request_id': 'r1', 'capability': MCP_CALL,
            'args': {'server': 'pc-notes', 'tool': 'add_note', 'arguments': {'text': 'x'}}}  # fmt: skip
    # Not installed: a call is refused outright, and approving it cannot install anything.
    assert runtime.vet('notes-assistant', call) == ('deny', 'pc-notes is not installed on this PC')
    [part] = asyncio.run(runtime.answer('notes-assistant', call, 'approved', None))
    assert 'not installed' in part.data.struct_value.fields['error'].string_value
    assert runtime.host.state(runtime.host.catalog.get('pc-notes')) == 'not-installed'
    # Declared for one agent only, and only MCP servers count.
    tools = {'capability': MCP_TOOLS, 'args': {'server': 'pc-notes'}}
    assert runtime.vet('pc-assistant', tools)[0] == 'deny'
    assert runtime.vet('notes-assistant', {'capability': MCP_TOOLS, 'args': {'server': 'echo-cli'}})[0] == 'deny'
    assert runtime.vet('notes-assistant', tools) == ('ask', None)


def test_the_gateway_passes_on_mcp_requests_only_for_declared_servers(world):
    requests = [[MCP_TOOLS, {'server': 'pc-notes'}], [MCP_CALL, {'server': 'pc-notes', 'tool': 'list_notes'}]]
    outcome, questions = ask(world, 'probe', json.dumps(requests))
    assert outcome.ok and questions == []
    answers = [json.loads(line) for line in outcome.output.splitlines() if line.strip()]
    assert [a['ok'] for a in answers] == [False, False]
    assert all('not available to probe' in a['error'] for a in answers)
    assert mcp_records(world) == []


def test_a_card_says_which_pc_mcp_servers_an_agent_uses(world):
    alice = {'Authorization': f'Bearer {world.tokens["alice"]}'}
    card = httpx.get(world.gateway_url + '/agents/notes-assistant/.well-known/agent-card.json',
                     headers=alice, trust_env=False).json()  # fmt: skip
    [extension] = card['capabilities']['extensions']
    assert extension['required'] is True and extension['params']['mcp_servers'] == ['pc-notes']
    local = httpx.get(world.local_url + '/agents', headers={'Authorization': f'Bearer {world.local_token}'},
                      trust_env=False).json()['agents']  # fmt: skip
    entry = {agent['id']: agent for agent in local}['notes-assistant']
    assert entry['pc_mcp_servers'] == ['pc-notes']
    assert 'pc-notes' not in {agent['id'] for agent in local}


# --- agents with their own HTTP API ---------------------------------------


def test_an_http_agent_on_the_server_is_called_from_its_template(world, tmp_path):
    outcome, consents, _ = converse(world, 'faq-http', 'My VPN does not connect', params={'lang': 'ko'})
    assert outcome.ok and consents == []
    assert outcome.output == 'VPN 클라이언트를 다시 시작하고 로그인하세요. 인증서는 로그인할 때 갱신됩니다. (IT FAQ 12)'

    outcome, _, _ = converse(world, 'faq-http', 'printer?', params={'lang': 'fr'})
    assert outcome.state == 'rejected' and 'lang' in outcome.detail
    report = tmp_path / 'r.txt'
    report.write_text('x', encoding='utf-8')
    outcome, _, _ = converse(world, 'faq-http', 'printer?', files=[report])
    assert outcome.state == 'rejected' and 'does not take attachments' in outcome.detail


def test_an_http_agent_on_the_pc_is_installed_started_and_called(world, tmp_path):
    report = tmp_path / 'r.txt'
    report.write_text('x', encoding='utf-8')
    outcome, consents, _ = converse(world, 'faq-pc', 'printer?', [True], files=[report])
    assert outcome.state == 'rejected' and 'does not take attachments' in outcome.detail and consents == []

    outcome, consents, _ = converse(world, 'faq-pc', 'How do I add a printer?', [True])
    assert outcome.ok, outcome
    assert [c['kind'] for c in consents] == ['install']
    # The response path names an object, so the answer is that object as JSON.
    assert json.loads(outcome.output) == {
        'answer': 'Add the printer from Settings > Printers with the name on its label. (IT FAQ 7)',
        'source': 'IT FAQ 7',
    }
    host = world.runtime.host
    assert host.state(host.catalog.get('faq-pc')) == 'running'
    outcome, consents, _ = converse(world, 'faq-pc', 'password rules?')
    assert outcome.ok and consents == [] and 'IT FAQ 3' in outcome.output


@pytest.mark.parametrize('agent', ['report-builder', 'faq-pc'])
def test_pc_run_agents_are_listed_with_their_state(world, agent):
    local = httpx.get(world.local_url + '/agents', headers={'Authorization': f'Bearer {world.local_token}'},
                      trust_env=False).json()['agents']  # fmt: skip
    entry = {item['id']: item for item in local}[agent]
    assert entry['runs_on'] == 'client' and entry['state'] == 'not-installed'
