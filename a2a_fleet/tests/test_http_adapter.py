"""The generic HTTP adapter: a request built from the catalog's template, sent to a real loopback server."""

from __future__ import annotations

import pytest

from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import JSONResponse, PlainTextResponse
from starlette.routing import Route

from conftest import Server, free_port
from fleet.adapters import AdapterError, fill_template, invoke_http


def test_a_whole_placeholder_keeps_its_type_and_text_stays_data():
    template = {'q': '{prompt}', 'k': '{top_k}', 'flag': '{exact}', 'note': 'top {top_k} for {prompt}', 'list': ['{top_k}', 1]}
    values = {'prompt': 'say "hi" {top_k} }{', 'top_k': 5, 'exact': True}
    assert fill_template(template, values) == {
        'q': 'say "hi" {top_k} }{',  # a prompt is never read as a template
        'k': 5,
        'flag': True,
        'note': 'top 5 for say "hi" {top_k} }{',
        'list': [5, 1],
    }


@pytest.fixture
def upstream():
    """A stand-in HTTP API that records what it received."""
    seen: list[dict] = []

    async def answer(request: Request):
        body = await request.body()
        seen.append({
            'method': request.method,
            'path': request.url.path,
            'query': dict(request.query_params),
            'headers': dict(request.headers),
            'json': await request.json() if body else None,
        })  # fmt: skip
        if request.url.path == '/fail':
            return PlainTextResponse('upstream broke', status_code=503)
        if request.url.path == '/text':
            return PlainTextResponse('plain answer')
        return JSONResponse({'output': [{'text': 'first'}, {'text': 'second', 'meta': {'n': 2}}]})

    port = free_port()
    server = Server(Starlette(routes=[Route('/{path:path}', answer, methods=['GET', 'POST', 'PUT'])]), port)
    yield f'http://127.0.0.1:{port}', seen
    server.stop()


def test_the_request_follows_the_template(upstream, monkeypatch):
    base, seen = upstream
    monkeypatch.setenv('FLEET_TEST_API_TOKEN', 's3cret')
    request = {
        'method': 'POST',
        'path': '/v1/answer',
        'headers': {'Authorization': 'Bearer ${FLEET_TEST_API_TOKEN}', 'X-Missing': '${FLEET_TEST_NOT_SET}'},
        'query': {'k': '{top_k}'},
        'body': {'input': {'text': '{prompt}', 'top_k': '{top_k}'}},
    }
    chunks = list(invoke_http(base, request, 'output.1.text', {'prompt': 'why?', 'top_k': 2}, 10))

    assert chunks == ['second']
    [call] = seen
    assert (call['method'], call['path'], call['query']) == ('POST', '/v1/answer', {'k': '2'})
    assert call['headers']['authorization'] == 'Bearer s3cret' and call['headers']['x-missing'] == ''
    assert call['json'] == {'input': {'text': 'why?', 'top_k': 2}}


def test_what_the_response_path_finds_becomes_the_answer(upstream):
    base, _ = upstream
    get = {'method': 'GET', 'path': '/text', 'query': {'q': '{prompt}'}}
    assert list(invoke_http(base, get, '', {'prompt': 'x'}, 10)) == ['plain answer']
    post = {'method': 'POST', 'path': '/json', 'body': {'q': '{prompt}'}}
    assert list(invoke_http(base, post, 'output.1.meta', {'prompt': 'x'}, 10)) == ['{"n": 2}']
    with pytest.raises(AdapterError, match="no 'output.5.text'"):
        list(invoke_http(base, post, 'output.5.text', {'prompt': 'x'}, 10))
    with pytest.raises(AdapterError, match='did not answer with JSON'):
        list(invoke_http(base, {'method': 'GET', 'path': '/text'}, 'answer', {'prompt': 'x'}, 10))


def test_failures_are_reported_as_agent_errors(upstream):
    base, _ = upstream
    with pytest.raises(AdapterError, match='HTTP 503: upstream broke'):
        list(invoke_http(base, {'method': 'POST', 'path': '/fail', 'body': {}}, '', {'prompt': 'x'}, 10))
    with pytest.raises(AdapterError, match='request to agent failed'):
        list(invoke_http(f'http://127.0.0.1:{free_port()}', {'method': 'GET', 'path': '/'}, '', {'prompt': 'x'}, 5))
