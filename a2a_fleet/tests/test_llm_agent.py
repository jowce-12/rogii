"""The agent loop, driven by a scripted stand-in for the Claude API against a live node."""

from __future__ import annotations

import asyncio
import json

from types import SimpleNamespace

from fleet.central import Fleet, NodeConfig
from fleet.llm_agent import MODEL, run_agent


def tool_use(call_id, name, **arguments):
    return SimpleNamespace(type='tool_use', id=call_id, name=name, input=arguments)


def turn(stop_reason, *blocks):
    return SimpleNamespace(stop_reason=stop_reason, content=list(blocks))


class ScriptedClaude:
    """Returns canned responses and records what each request contained."""

    def __init__(self, *responses):
        self._responses = iter(responses)
        self.requests: list[dict] = []
        self.beta = SimpleNamespace(messages=SimpleNamespace(create=self._create))

    async def _create(self, **request):
        self.requests.append({**request, 'messages': list(request['messages'])})
        return next(self._responses)


def test_agent_runs_parallel_calls_and_cannot_approve_its_own_install(node):
    claude = ScriptedClaude(
        turn(
            'tool_use',
            SimpleNamespace(type='text', text='Checking, then preparing both tools.'),
            tool_use('tu_1', 'get_status', node='all'),
            tool_use('tu_2', 'ensure_tool', node='n1', tool='echo-cli', params=[]),
            tool_use('tu_3', 'ensure_tool', node='n1', tool='mini-llm', params=[]),
        ),
        turn(
            'tool_use',
            tool_use('tu_4', 'invoke_tool', node='n1', tool='echo-cli', prompt='ping',
                     params=[{'name': 'upper', 'value': 'true'}]),
            tool_use('tu_5', 'ensure_tool', node='n1', tool='notepad', params=[]),
        ),  # fmt: skip
        turn('end_turn', SimpleNamespace(type='text', text='echo-cli is ready; mini-llm was refused.')),
    )
    asked: list[str] = []
    steps: list[str] = []

    async def operator_says_no(_node, question):
        asked.append(question)
        return False

    async def main():
        async with Fleet({'n1': NodeConfig('n1', node.url, node.token)}) as fleet:
            return await run_agent(
                fleet, 'get echo-cli and mini-llm going on n1',
                approver=operator_says_no, on_step=steps.append, client=claude,
            )  # fmt: skip

    assert asyncio.run(main()) == 'echo-cli is ready; mini-llm was refused.'

    first = claude.requests[0]
    assert first['model'] == MODEL and first['fallbacks'] == 'default'
    assert all(tool['strict'] and tool['input_schema']['additionalProperties'] is False for tool in first['tools'])
    assert 'n1' in first['system']

    # All three results of the first turn come back together, in one user message.
    results = claude.requests[1]['messages'][-1]
    assert results['role'] == 'user'
    assert [item['tool_use_id'] for item in results['content']] == ['tu_1', 'tu_2', 'tu_3']
    status, echo, mini = (json.loads(item['content'])['n1'] for item in results['content'])
    assert {tool['tool'] for tool in status['tools']} == {'echo-cli', 'mini-llm'}
    assert echo['state'] == 'ready'
    # The approval question went to the operator, who refused; the model only sees the outcome.
    assert len(asked) == 1 and 'not approved' in mini['error']

    invoke, unknown = claude.requests[2]['messages'][-1]['content']
    assert json.loads(invoke['content'])['reply'].strip() == 'ECHO-CLI HEARD 1 WORDS: PING'
    assert 'not in the catalog' in json.loads(unknown['content'])['n1']['error']
    assert len(steps) == 5 and steps[0].startswith('-> get_status')
