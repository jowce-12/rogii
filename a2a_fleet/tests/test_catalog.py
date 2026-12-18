"""The catalog is the allowlist, so its validation is the first line of defence."""

from __future__ import annotations

import copy

import pytest

from fleet.catalog import CatalogError, parse_catalog


BASE = {
    'repo_base': 'https://repo.example.internal/tools/',
    'tools': [
        {
            'id': 'server-tool',
            'version': '1.2.3',
            'package': {'file': 'server-tool-1.2.3.zip', 'sha256': 'a' * 64},
            'install': {'type': 'zip'},
            'interface': {
                'type': 'openai-http',
                'command': ['{install_dir}/tool.exe', '--port', '{port}', '--ctx', '{ctx}', '--model', '{model}'],
                'model': '{model}',
            },
            'params': {
                'ctx': {'type': 'int', 'default': 4096, 'min': 256, 'max': 32768},
                'model': {'type': 'str', 'choices': ['small', 'large'], 'default': 'small'},
            },
        }
    ],
}


def variant(**changes):
    raw = copy.deepcopy(BASE)
    tool = raw['tools'][0]
    for path, value in changes.items():
        target = tool
        *parents, leaf = path.split('__')
        for key in parents:
            target = target[key]
        target[leaf] = value
    return raw


def test_valid_catalog_renders_one_argument_per_template_item():
    tool = parse_catalog(BASE).get('server-tool')
    values = tool.resolve_params({'ctx': 8192.0, 'model': 'large'})  # numbers arrive as doubles over A2A
    assert values == {'ctx': 8192, 'model': 'large'}
    argv = tool.render_command({**values, 'install_dir': 'C:/fleet/tools/x', 'port': 5000})
    assert argv == ['C:/fleet/tools/x/tool.exe', '--port', '5000', '--ctx', '8192', '--model', 'large']
    assert tool.render_model(values) == 'large'


@pytest.mark.parametrize(
    ('changes', 'message'),
    [
        ({'interface__command': 'tool.exe --port {port}'}, 'list of strings'),
        ({'interface__command': ['{install_dir}/tool.exe', '{port}', '{nope}']}, 'unknown placeholder'),
        ({'interface__command': ['{install_dir}/tool.exe']}, 'must take {port}'),
        ({'package__sha256': 'abc'}, 'sha256'),
        ({'package__file': '../evil.zip'}, 'plain file name'),
        ({'package__file': 'https://evil.example/x.zip'}, 'plain file name'),
        ({'install__type': 'shell'}, 'install.type'),
        ({'params__model': {'type': 'str', 'default': 'small'}}, '`pattern` or `choices`'),
        ({'params__port': {'type': 'int', 'default': 1}}, 'reserved'),
        ({'id': 'Bad Id'}, 'invalid tool id'),
    ],
)
def test_malformed_catalog_is_rejected(changes, message):
    with pytest.raises(CatalogError, match=message):
        parse_catalog(variant(**changes))


@pytest.mark.parametrize(
    ('given', 'message'),
    [
        ({'model': 'huge'}, 'not one of'),
        ({'ctx': 64}, 'below'),
        ({'ctx': 4096.5}, 'expected int'),
        ({'ctx': True}, 'expected int'),
        ({'cmd': 'calc.exe'}, 'no parameter'),
    ],
)
def test_request_parameters_outside_the_spec_are_rejected(given, message):
    tool = parse_catalog(BASE).get('server-tool')
    with pytest.raises(CatalogError, match=message):
        tool.resolve_params(given)


def test_unknown_tool_is_rejected():
    with pytest.raises(CatalogError, match='not in the catalog'):
        parse_catalog(BASE).get('notepad')


def test_prompt_as_argument_must_stand_alone():
    cli = {
        'id': 'cli-tool',
        'version': '1.0',
        'package': {'file': 'cli.zip', 'sha256': 'b' * 64},
        'install': {'type': 'zip'},
        'interface': {'type': 'cli', 'prompt_via': 'arg', 'command': ['{install_dir}/t.exe', '--prompt={prompt}']},
    }
    with pytest.raises(CatalogError, match='just {prompt}'):
        parse_catalog({'repo_base': 'file:///srv/repo/', 'tools': [cli]})
    cli['interface']['command'] = ['{install_dir}/t.exe', '-p', '{prompt}']
    tool = parse_catalog({'repo_base': 'file:///srv/repo/', 'tools': [cli]}).get('cli-tool')
    argv = tool.render_command({'install_dir': '/x', 'prompt': '--help; rm -rf /'})
    assert argv == ['/x/t.exe', '-p', '--help; rm -rf /']
