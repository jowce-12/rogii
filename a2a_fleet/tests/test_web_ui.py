"""The local runtime's browser screens: sign-in, the guards against other pages, and a request end to end."""

from __future__ import annotations

import base64
import json
import time

from types import SimpleNamespace

import httpx
import pytest

from fleet import web_ui
from test_e2e import ScriptedClaude, audit


class Page:
    """Talks to /ui the way the page's script does: session cookie, Origin and X-Fleet-UI on writes."""

    def __init__(self, world):
        self.world = world
        self.http = httpx.Client(base_url=world.local_url, trust_env=False, follow_redirects=False, timeout=60)

    def login_url(self):
        response = httpx.post(
            self.world.local_url + '/ui/login-link',
            headers={'Authorization': f'Bearer {self.world.local_token}'},
            trust_env=False,
        )
        assert response.status_code == 200
        return response.json()['url']

    def sign_in(self):
        response = self.http.get(self.login_url())
        assert response.status_code == 303 and response.headers['location'] == '/ui/'
        return self

    def headers(self, **extra):
        return {'Origin': self.world.local_url, 'X-Fleet-UI': '1', **extra}

    def post(self, path, body, headers=None):
        return self.http.post(path, json=body, headers=headers if headers is not None else self.headers())

    def ask(self, body, decide=lambda question: True, stop_at_question=False):
        """Sends a request and answers its questions with `decide`; returns every event."""
        events = []
        with self.http.stream('POST', '/ui/api/ask', json=body, headers=self.headers()) as response:
            assert response.status_code == 200, response.read()
            for line in response.iter_lines():
                if not line.strip():
                    continue
                event = json.loads(line)
                events.append(event)
                if event['type'] == 'question':
                    if stop_at_question:
                        return events
                    reply = decide(event)
                    answer = {'id': event['id'], **({'approve': reply} if isinstance(reply, bool) else {'text': reply})}
                    assert self.post('/ui/api/answer', answer).status_code == 204
        return events


def output(events):
    return ''.join(event['text'] for event in events if event['type'] == 'output')


def end(events):
    [last] = [event for event in events if event['type'] == 'end']
    return last


def test_signing_in_needs_the_local_token_and_a_link_works_once(world):
    page = Page(world)
    bearer = lambda token: {'Authorization': f'Bearer {token}'}  # noqa: E731
    assert httpx.post(world.local_url + '/ui/login-link', trust_env=False).status_code == 401
    assert httpx.post(world.local_url + '/ui/login-link', headers=bearer(world.tokens['alice']), trust_env=False).status_code == 401
    assert page.http.get('/ui/').status_code == 401

    url = page.login_url()
    first = page.http.get(url)
    assert first.status_code == 303
    cookie = first.headers['set-cookie'].lower()
    assert 'httponly' in cookie and 'samesite=strict' in cookie and 'path=/ui' in cookie
    assert page.http.get('/ui/').status_code == 200
    assert Page(world).http.get(url).status_code == 403  # the same link does not sign in a second browser


def test_an_expired_login_link_is_refused(world, monkeypatch):
    monkeypatch.setattr(web_ui, 'LOGIN_TTL', -1.0)
    page = Page(world)
    assert page.http.get(page.login_url()).status_code == 403


def test_other_pages_cannot_use_the_screens(world):
    page = Page(world).sign_in()
    body = {'agent': 'mini-llm', 'text': 'hi'}
    # A DNS-rebinding page reaches 127.0.0.1 under its own host name.
    assert page.http.get('/ui/', headers={'Host': 'evil.example:8800'}).status_code == 421
    assert page.http.get('/ui/health', headers={'Host': f'evil.example:{world.runtime.config.port}'}).status_code == 421
    # A cross-site page cannot send the origin or the header, and a form cannot send JSON.
    assert page.post('/ui/api/ask', body, page.headers(Origin='http://evil.example')).status_code == 403
    assert page.post('/ui/api/ask', body, {'Origin': world.local_url}).status_code == 403
    response = page.http.post('/ui/api/ask', content='x', headers=page.headers(**{'Content-Type': 'text/plain'}))
    assert response.status_code == 415
    stranger = Page(world)
    assert stranger.post('/ui/api/ask', body).status_code == 401
    assert stranger.http.get('/ui/api/agents').status_code == 401
    # The A2A endpoints still want the local token, not the browser session.
    assert page.http.get('/agents').status_code == 401


def test_pages_carry_security_headers_and_serve_only_their_own_files(world):
    page = Page(world).sign_in()
    response = page.http.get('/ui/')
    assert "frame-ancestors 'none'" in response.headers['content-security-policy']
    assert "script-src 'self'" in response.headers['content-security-policy']
    assert response.headers['x-frame-options'] == 'DENY'
    assert response.headers['x-content-type-options'] == 'nosniff'
    assert response.headers['referrer-policy'] == 'no-referrer'
    assert page.http.get('/ui/static/app.js').headers['content-type'].startswith('text/javascript')
    assert page.http.get('/ui/static/web_ui.py').status_code == 404
    assert page.http.get('/ui/static/..%2Fweb_ui.py').status_code == 404


@pytest.mark.parametrize('approve', [True, False])
def test_a_request_streams_progress_the_consent_question_and_the_answer(world, approve):
    page = Page(world).sign_in()
    agents = {agent['id']: agent for agent in page.http.get('/ui/api/agents').json()['agents']}
    assert agents['pc-doctor']['client_capabilities']

    asked = []
    events = page.ask({'agent': 'pc-doctor', 'text': 'Why is my disk full?'},
                      decide=lambda question: asked.append(question) or approve)  # fmt: skip
    assert end(events)['state'] == 'completed' and end(events)['context_id']
    assert any(event['type'] == 'progress' for event in events)
    [question] = asked
    assert question['kind'] == 'consent'
    assert question['detail']['capability'] == 'read_file' and question['detail']['args']['path'].endswith('sync.log')
    if approve:
        assert 'sync retry 4999' in output(events)
    else:
        assert 'declined by the user' in output(events) and 'sync retry' not in output(events)
    assert audit(world)[-1]['decision'] == ('approved' if approve else 'refused')


def test_install_question_and_attachments(world):
    page = Page(world).sign_in()
    events = page.ask({'agent': 'echo-cli', 'text': 'hello from the page'})
    [question] = [event for event in events if event['type'] == 'question']
    assert question['detail']['kind'] == 'install'
    assert output(events).strip() == 'echo-cli heard 4 words: hello from the page'

    report = base64.b64encode(b'Quarterly report\nRevenue grew.\n').decode()
    events = page.ask({'agent': 'doc-summarizer', 'text': 'Summarize',
                       'attachments': [{'name': 'report.txt', 'media_type': 'text/plain', 'data': report}]})  # fmt: skip
    assert 'report.txt: 2 lines' in output(events)
    bad = page.post('/ui/api/ask', {'agent': 'doc-summarizer', 'text': 'x', 'attachments': [{'data': '###'}]})
    assert bad.status_code == 400


def test_the_page_continues_a_conversation(world):
    claude = ScriptedClaude(
        SimpleNamespace(stop_reason='end_turn', content=[SimpleNamespace(type='text', text='Noted: 42.')]),
        SimpleNamespace(stop_reason='end_turn', content=[SimpleNamespace(type='text', text='It was 42.')]),
    )
    world.gateway._claude_client_factory = lambda: claude
    page = Page(world).sign_in()
    first = page.ask({'agent': 'notes-helper', 'text': 'Remember 42.'})
    second = page.ask({'agent': 'notes-helper', 'text': 'Which number?', 'context_id': end(first)['context_id']})
    assert output(second) == 'It was 42.'
    assert [message['role'] for message in claude.requests[1]['messages']] == ['user', 'assistant', 'user']


def test_leaving_the_page_refuses_what_it_was_being_asked(world):
    page = Page(world).sign_in()
    events = page.ask({'agent': 'pc-doctor', 'text': 'disk?'}, stop_at_question=True)
    assert events[-1]['type'] == 'question'
    deadline = time.monotonic() + 15
    while not (audit(world) and audit(world)[-1].get('capability') == 'read_file'):
        assert time.monotonic() < deadline, 'the open question was not refused'
        time.sleep(0.1)
    assert audit(world)[-1]['decision'] == 'refused'
    while world.gateway.waiting:
        assert time.monotonic() < deadline
        time.sleep(0.1)


def test_shutdown_only_for_a_runtime_the_launcher_started(world):
    page = Page(world).sign_in()
    assert page.post('/ui/api/shutdown', {}).status_code == 404
    stopped = []
    world.runtime.shutdown_hook = lambda: stopped.append(True)
    assert page.post('/ui/api/shutdown', {}).status_code == 202
    time.sleep(0.5)
    assert stopped == [True]


def _node_playwright() -> bool:
    import shutil
    import subprocess

    if not shutil.which('node'):
        return False
    probe = subprocess.run(['node', '-e', "require('playwright')"], capture_output=True, check=False)
    return probe.returncode == 0


@pytest.mark.skipif(not _node_playwright(), reason='needs node with playwright')
def test_the_screens_in_a_real_browser(world, tmp_path):
    import subprocess
    from pathlib import Path

    page = Page(world)
    script = Path(__file__).parent / 'browser' / 'ui_check.cjs'
    result = subprocess.run(
        ['node', str(script), page.login_url(), str(tmp_path / 'ui.png')],
        capture_output=True, text=True, timeout=120, check=False,
    )  # fmt: skip
    assert result.returncode == 0, result.stderr
    seen = json.loads(result.stdout.strip().splitlines()[-1])
    assert seen['errors'] == []
    assert '파일 읽기' in seen['cardText'] and 'sync.log' in seen['cardText']
    assert 'sync retry 4999' in seen['output']
    # In order: the question card comes before the text written after it was answered.
    order = seen['order']
    assert order.index('card consent') < len(order) - 1 - order[::-1].index('message-text')
    assert (tmp_path / 'ui.png').stat().st_size > 10_000


def test_the_page_answers_an_agent_question_and_asks_before_pc_tools(world):
    page = Page(world).sign_in()
    events = page.ask({'agent': 'report-builder', 'text': 'Team A'},
                      decide=lambda question: True if question['kind'] == 'consent' else 'week 51')  # fmt: skip
    asked = [event for event in events if event['type'] == 'question']
    assert [question['kind'] for question in asked] == ['consent', 'text']
    assert asked[1]['text'].startswith('Which period')
    assert 'Period: week 51' in output(events) and end(events)['state'] == 'completed'

    claude = ScriptedClaude(
        SimpleNamespace(stop_reason='tool_use', content=[
            SimpleNamespace(type='tool_use', id='tu_1', name='pc-notes__add_note', input={'text': 'milk'})]),
        SimpleNamespace(stop_reason='end_turn', content=[SimpleNamespace(type='text', text='Noted.')]),
    )  # fmt: skip
    world.gateway._claude_client_factory = lambda: claude
    agents = {agent['id']: agent for agent in page.http.get('/ui/api/agents').json()['agents']}
    assert agents['notes-assistant']['pc_mcp_servers'] == ['pc-notes']
    events = page.ask({'agent': 'notes-assistant', 'text': 'Note: milk'})
    details = [event['detail'] for event in events if event['type'] == 'question']
    assert [(d['kind'], d.get('used_by')) for d in details] == [('install', 'notes-assistant'), ('mcp_call', None)]
    assert details[1]['args'] == {'server': 'pc-notes', 'tool': 'add_note', 'arguments': {'text': 'milk'}}
    assert output(events) == 'Noted.'


@pytest.mark.skipif(not _node_playwright(), reason='needs node with playwright')
def test_pc_side_agent_forms_in_a_real_browser(world, tmp_path):
    import subprocess
    from pathlib import Path

    claude = ScriptedClaude(
        SimpleNamespace(stop_reason='tool_use', content=[
            SimpleNamespace(type='tool_use', id='tu_1', name='pc-notes__add_note', input={'text': '우유 사기'})]),
        SimpleNamespace(stop_reason='end_turn', content=[SimpleNamespace(type='text', text='메모했습니다: 우유 사기')]),
    )  # fmt: skip
    world.gateway._claude_client_factory = lambda: claude
    script = Path(__file__).parent / 'browser' / 'ui_pc_tools.cjs'
    result = subprocess.run(
        ['node', str(script), Page(world).login_url(), str(tmp_path / 'pc-tools.png')],
        capture_output=True, text=True, timeout=120, check=False,
    )  # fmt: skip
    assert result.returncode == 0, result.stderr
    seen = json.loads(result.stdout.strip().splitlines()[-1])
    assert seen['errors'] == []
    install, question, tool_install, tool_call = seen['cards']
    assert '설치 요청 · report-builder' in install
    assert 'Which period' in question
    assert '설치 요청 · pc-notes' in tool_install and 'notes-assistant 에이전트가 쓰는 도구' in tool_install
    assert 'PC 도구 실행 · pc-notes' in tool_call and 'pc-notes: add_note' in tool_call and '우유 사기' in tool_call
    assert 'Period: 12월 셋째 주' in seen['reportOutput']
    assert seen['notesOutput'] == '메모했습니다: 우유 사기'
