"""The catalog is the allowlist of what can be installed and run anywhere, so its checks come first."""

from __future__ import annotations

import copy

import pytest

from fleet.catalog import CatalogError, parse_catalog


SERVER = {
    'id': 'server-agent',
    'version': '1.2.3',
    'runs_on': 'server',
    'package': {'file': 'server-agent-1.2.3.zip', 'sha256': 'a' * 64},
    'install': {'type': 'zip'},
    'interface': {
        'type': 'openai-http',
        'command': ['{install_dir}/agent.exe', '--port', '{port}', '--ctx', '{ctx}', '--model', '{model}'],
        'model': '{model}',
    },
    'params': {
        'ctx': {'type': 'int', 'default': 4096, 'min': 256, 'max': 32768},
        'model': {'type': 'str', 'choices': ['small', 'large'], 'default': 'small'},
    },
}
CLI = {
    'id': 'cli-agent',
    'version': '1.0',
    'runs_on': 'client',
    'package': {'file': 'cli.zip', 'sha256': 'b' * 64},
    'install': {'type': 'zip'},
    'interface': {'type': 'cli', 'command': ['{install_dir}/t.exe', '--level={level}']},
    'params': {'level': {'type': 'int', 'default': 1, 'min': 1, 'max': 3}},
    'allowed_users': ['alice'],
}
ASKER = {
    'id': 'asker',
    'version': '1.0',
    'runs_on': 'server',
    'package': {'file': 'asker.zip', 'sha256': 'c' * 64},
    'install': {'type': 'zip'},
    'interface': {'type': 'stdio-agent', 'command': ['{install_dir}/asker.exe']},
    'client_capabilities': ['list_dir', 'read_file'],
}
MCP = {
    'id': 'kb',
    'version': '1.0',
    'runs_on': 'server',
    'package': {'file': 'kb.zip', 'sha256': 'd' * 64},
    'install': {'type': 'zip'},
    'interface': {'type': 'mcp', 'command': ['{install_dir}/kb-server.exe', '--stdio']},
    'allowed_users': ['alice'],
}
PI = {
    'id': 'glm-helper',
    'version': '1.0',
    'runs_on': 'server',
    'install': {'type': 'builtin'},
    'interface': {'type': 'pi', 'provider': 'zai', 'model': 'glm-5.3', 'thinking': 'medium'},
    'mcp_servers': ['kb'],
    'client_capabilities': ['read_file'],
}
CLAUDE = {
    'id': 'helper',
    'version': '1.0',
    'runs_on': 'server',
    'install': {'type': 'builtin'},
    'interface': {'type': 'claude'},
    'client_capabilities': ['system_info'],
    'mcp_servers': ['kb'],
}

# An agent with its own HTTP API somewhere else: nothing to install, the catalog says how to call it.
HTTP = {
    'id': 'kb-api',
    'version': '1.0',
    'runs_on': 'server',
    'install': {'type': 'builtin'},
    'interface': {
        'type': 'http',
        'url': 'https://kb.example.internal:8443',
        'request': {
            'method': 'POST',
            'path': '/v1/answer',
            'headers': {'Authorization': 'Bearer ${KB_API_TOKEN}'},
            'body': {'input': {'text': '{prompt}', 'top_k': '{top_k}'}, 'mode': 'short'},
        },
        'response': {'path': 'output.0.text'},
    },
    'params': {'top_k': {'type': 'int', 'default': 3, 'min': 1, 'max': 10}},
}
# A packaged program with an HTTP API, started on the PC on a free port.
HTTP_PC = {
    'id': 'local-api',
    'version': '1.0',
    'runs_on': 'client',
    'package': {'file': 'local-api.zip', 'sha256': 'e' * 64},
    'install': {'type': 'zip'},
    'interface': {
        'type': 'http',
        'command': ['{install_dir}/api.exe', '--port', '{port}'],
        'request': {'method': 'GET', 'path': '/ask', 'query': {'q': '{prompt}'}},
    },
}


def catalog(*agents, **overrides):
    raw = {'repo_base': 'https://repo.example.internal/agents/', 'agents': [copy.deepcopy(a) for a in agents]}
    raw.update(overrides)
    return raw


def changed(agent, **changes):
    agent = copy.deepcopy(agent)
    for path, value in changes.items():
        target = agent
        *parents, leaf = path.split('__')
        for key in parents:
            target = target.setdefault(key, {})
        target[leaf] = value
    return agent


def test_valid_catalog_renders_one_argument_per_template_item():
    parsed = parse_catalog(catalog(SERVER, CLI, ASKER, MCP, CLAUDE, PI))
    glm = parsed.get('glm-helper')
    assert (glm.provider, glm.model, glm.thinking, glm.mcp_servers) == ('zai', 'glm-5.3', 'medium', ('kb',))
    server = parsed.get('server-agent')
    values = server.resolve_params(None)
    argv = server.render_command({**values, 'install_dir': 'C:/fleet/agents/x', 'port': 5000})
    assert argv == ['C:/fleet/agents/x/agent.exe', '--port', '5000', '--ctx', '4096', '--model', 'small']
    assert parsed.get('helper').model == 'claude-opus-5-5'
    assert parsed.get('asker').client_capabilities == ('list_dir', 'read_file')
    cli = parsed.get('cli-agent')
    assert cli.resolve_params({'level': 2.0}) == {'level': 2}  # numbers arrive as doubles over A2A


def test_http_agents_are_described_by_a_request_template():
    parsed = parse_catalog(catalog(HTTP, HTTP_PC))
    api = parsed.get('kb-api')
    assert api.url == 'https://kb.example.internal:8443' and not api.needs_install and not api.is_server_process
    assert api.request['body'] == {'input': {'text': '{prompt}', 'top_k': '{top_k}'}, 'mode': 'short'}
    assert api.response_path == 'output.0.text' and api.accepts_params
    local = parsed.get('local-api')
    assert local.is_server_process and local.needs_install and local.request['method'] == 'GET'
    assert local.response_path == ''  # the whole response body is the answer


def test_client_document_holds_only_client_agents_the_user_may_use():
    parsed = parse_catalog(catalog(SERVER, CLI, ASKER))
    assert [a['id'] for a in parsed.client_document('alice')['agents']] == ['cli-agent']
    assert parse_catalog(parsed.client_document('alice')).get('cli-agent').runs_on == 'client'
    assert parsed.client_document('bob')['agents'] == []


@pytest.mark.parametrize(
    ('agent', 'message'),
    [
        (changed(SERVER, interface__command='agent.exe --port {port}'), 'list of strings'),
        (changed(SERVER, interface__command=['{install_dir}/a.exe', '{port}', '{nope}']), 'unknown placeholder'),
        (changed(SERVER, interface__command=['{install_dir}/a.exe']), 'must take {port}'),
        (changed(SERVER, package__sha256='abc'), 'sha256'),
        (changed(SERVER, package__file='../evil.zip'), 'plain file name'),
        (changed(SERVER, install__type='shell'), 'install.type'),
        (changed(SERVER, runs_on='cloud'), 'runs_on'),
        (changed(SERVER, params__model={'type': 'str', 'default': 'small'}), '`pattern` or `choices`'),
        (changed(SERVER, params__port={'type': 'int', 'default': 1}), 'reserved'),
        (changed(ASKER, runs_on='client'), 'only server agents of type'),  # a PC-run agent reads the PC itself
        (changed(CLAUDE, runs_on='client'), 'runs on the client must be'),
        (changed(CLI, client_capabilities=['read_file']), 'only server agents'),
        (changed(ASKER, client_capabilities=['format_disk']), 'unknown client capability'),
        (changed(CLAUDE, install__type='zip'), 'builtin goes with interface claude'),
        (changed(ASKER, install__type='builtin'), 'builtin goes with interface claude'),
        (changed(CLAUDE, interface__command=['x']), 'has no command'),
        (changed(CLI, allowed_users=['alice; drop']), 'allowed_users'),
        (changed(SERVER, id='Bad Id'), 'invalid agent id'),
        (changed(MCP, interface__command=['{install_dir}/kb.exe', '{port}']), 'unknown placeholder'),
        (changed(ASKER, mcp_servers=['kb']), 'only claude and pi agents can use mcp_servers'),
        (changed(PI, interface__provider=''), 'needs interface.provider'),
        (changed(PI, interface__model='glm 5.3 --tools bash'), 'needs interface.model'),
        (changed(PI, interface__thinking='extreme'), 'interface.thinking must be one of'),
        (changed(PI, interface__command=['pi']), 'has no command'),
        (changed(PI, install__type='zip'), 'builtin goes with interface'),
        (changed(HTTP, interface__url='https://kb.example.internal/v1'), 'no path'),
        (changed(HTTP, interface__url='ftp://kb.example.internal'), 'no path'),
        (changed(HTTP, interface__command=['{install_dir}/a.exe', '{port}']), 'exactly one of'),
        (changed(HTTP_PC, interface__command=[]), 'exactly one of'),
        (changed(HTTP_PC, interface__command=[], interface__url='http://10.0.0.5:80', install={'type': 'builtin'},
                 package=None), 'only call a program on the PC itself'),  # fmt: skip
        (changed(HTTP, interface__request__method='DELETE'), 'request.method'),
        (changed(HTTP, interface__request__path='/v1/{top_k}'), 'fixed path'),
        (changed(HTTP, interface__request__path='/v1/../admin'), 'fixed path'),
        (changed(HTTP, interface__request__headers={'X-User': '{prompt}'}), 'take no {placeholders}'),
        (changed(HTTP, interface__request__method='GET'), 'GET request has no body'),
        (changed(HTTP, interface__request__body={'text': '{prompt}', 'user': '{who}'}), 'unknown placeholder {who}'),
        (changed(HTTP, interface__request__body={'text': 'fixed'}), 'must use {prompt}'),
        (changed(HTTP, interface__response={'path': 'output..text'}), 'response.path'),
        (changed(HTTP_PC, interface__command=['{install_dir}/api.exe']), 'must take {port}'),
        (changed(HTTP_PC, install={'type': 'builtin'}), 'builtin goes with interface'),
    ],
)
def test_malformed_catalog_is_rejected(agent, message):
    with pytest.raises(CatalogError, match=message):
        parse_catalog(catalog(agent, MCP))


@pytest.mark.parametrize('servers', [['nowhere'], ['server-agent']])
def test_mcp_servers_must_name_mcp_entries(servers):
    with pytest.raises(CatalogError, match='is not an mcp entry'):
        parse_catalog(catalog(SERVER, MCP, changed(CLAUDE, mcp_servers=servers)))


def test_an_mcp_server_is_a_tool_source_with_its_own_access_list():
    parsed = parse_catalog(catalog(MCP, CLAUDE))
    assert parsed.get('kb').is_agent is False and parsed.get('helper').is_agent is True
    helper = parsed.get('helper')
    assert parsed.mcp_servers_for(helper, 'alice') == ['kb']
    # bob may use the helper, but not with the tools of a server he is not allowed to use.
    assert parsed.mcp_servers_for(helper, 'bob') == []


@pytest.mark.parametrize(
    ('given', 'message'),
    [
        ({'level': 9}, 'above'),
        ({'level': 1.5}, 'expected int'),
        ({'level': True}, 'expected int'),
        ({'cmd': 'calc.exe'}, 'no parameter'),
    ],
)
def test_request_parameters_outside_the_spec_are_rejected(given, message):
    with pytest.raises(CatalogError, match=message):
        parse_catalog(catalog(CLI)).get('cli-agent').resolve_params(given)


def test_a_shared_server_process_takes_no_parameters_per_request():
    with pytest.raises(CatalogError, match='no parameters per request'):
        parse_catalog(catalog(SERVER)).get('server-agent').resolve_params({'model': 'large'})


def test_unknown_agent_is_rejected():
    with pytest.raises(CatalogError, match='not in the catalog'):
        parse_catalog(catalog(SERVER)).get('notepad')


def test_prompt_as_argument_must_stand_alone():
    agent = changed(CLI, interface={'type': 'cli', 'prompt_via': 'arg', 'command': ['{install_dir}/t.exe', '--p={prompt}']})
    agent.pop('params')
    with pytest.raises(CatalogError, match='just {prompt}'):
        parse_catalog(catalog(agent))
    agent['interface']['command'] = ['{install_dir}/t.exe', '-p', '{prompt}']
    spec = parse_catalog(catalog(agent)).get('cli-agent')
    assert spec.render_command({'install_dir': '/x', 'prompt': '--help; rm -rf /'}) == ['/x/t.exe', '-p', '--help; rm -rf /']
