"""Central client against a live node agent, over real A2A (JSON-RPC + SSE on loopback)."""

from __future__ import annotations

import asyncio

import httpx
import pytest

from a2a.client import A2AClientError
from a2a.helpers import new_data_message
from a2a.types import CancelTaskRequest, Role, SendMessageRequest, TaskState
from fleet.central import Fleet, NodeConfig, NodeFailure


def run(node, scenario, token=None):
    async def main():
        config = NodeConfig(name='n1', url=node.url, token=token or node.token)
        async with Fleet({'n1': config}) as fleet:
            return await scenario(fleet.node('n1'))

    return asyncio.run(main())


async def yes(_node, _question):
    return True


async def no(_node, _question):
    return False


def test_card_is_public_and_everything_else_needs_the_token(node):
    card = httpx.get(node.url + '/.well-known/agent-card.json', trust_env=False)
    assert card.status_code == 200
    skills = {skill['id'] for skill in card.json()['skills']}
    assert {'ensure', 'invoke', 'tool/mini-llm', 'tool/echo-cli'} <= skills
    assert 'bearer' in card.json()['securitySchemes']
    assert httpx.post(node.url + '/', json={}, trust_env=False).status_code == 401

    async def scenario(n):
        await n.call({'action': 'status'})

    with pytest.raises((A2AClientError, httpx.HTTPError)):
        run(node, scenario, token='wrong-token-' + 'y' * 32)


def test_server_tool_goes_from_nothing_to_streaming_replies(node):
    progress: list[str] = []
    chunks: list[str] = []
    questions: list[str] = []

    async def approve(_node, question):
        questions.append(question)
        return True

    async def scenario(n):
        started = await n.call(
            {'action': 'ensure', 'tool': 'mini-llm', 'params': {'model': 'mini-9'}},
            on_status=lambda _node, text: progress.append(text),
            approver=approve,
        )
        again = await n.call({'action': 'ensure', 'tool': 'mini-llm', 'params': {'model': 'mini-9'}}, approver=no)
        reply = await n.call(
            {'action': 'invoke', 'tool': 'mini-llm', 'prompt': 'one two three four'},
            on_output=lambda _node, text: chunks.append(text),
        )
        stopped = await n.call({'action': 'stop', 'tool': 'mini-llm'})
        return started, again, reply, stopped

    started, again, reply, stopped = run(node, scenario)
    assert len(questions) == 1 and 'mini-llm 0.2.0' in questions[0]
    assert started['state'] == 'running' and started['changed'] is True
    assert isinstance(started['port'], int) and started['params'] == {'model': 'mini-9'}
    assert any('verified sha256' in line for line in progress)
    assert progress[-1] == 'mini-llm is healthy'
    # Already installed and running: no second approval question, nothing changes.
    assert again['changed'] is False and again['pid'] == started['pid']
    assert ''.join(chunks) == '[mini-9] You said: one two three four'
    assert len(chunks) > 1, 'the reply should arrive as a stream, not one block'
    assert reply == {'tool': 'mini-llm', 'output_chars': len(''.join(chunks))}
    assert stopped['state'] == 'stopped'


def test_refused_approval_installs_nothing(node):
    async def scenario(n):
        with pytest.raises(NodeFailure) as failure:
            await n.call({'action': 'ensure', 'tool': 'mini-llm'}, approver=no)
        return failure.value, await n.call({'action': 'status'})

    failure, status = run(node, scenario)
    assert failure.state == 'rejected' and 'not approved' in failure.detail
    assert {tool['tool']: tool['state'] for tool in status['tools']}['mini-llm'] == 'not-installed'
    assert not (node.work / 'node' / 'tools').exists()


def test_cli_tool_is_installed_then_invoked_with_validated_parameters(node):
    chunks: list[str] = []

    async def scenario(n):
        ready = await n.call({'action': 'ensure', 'tool': 'echo-cli'})
        await n.call(
            {'action': 'invoke', 'tool': 'echo-cli', 'prompt': 'hello fleet', 'params': {'upper': True}},
            on_output=lambda _node, text: chunks.append(text),
        )
        return ready

    assert run(node, scenario)['state'] == 'ready'
    assert ''.join(chunks).strip() == 'ECHO-CLI HEARD 2 WORDS: HELLO FLEET'


@pytest.mark.parametrize(
    ('request_', 'state', 'message'),
    [
        ({'action': 'install', 'tool': 'notepad'}, 'rejected', 'not in the catalog'),
        ({'action': 'format-disk'}, 'rejected', 'unknown action'),
        ({'action': 'ensure', 'tool': 'echo-cli', 'command': ['cmd', '/c', 'calc']}, None, None),
        ({'action': 'start', 'tool': 'mini-llm', 'params': {'model': 'x --port 1'}}, 'rejected', 'does not match'),
        ({'action': 'start', 'tool': 'mini-llm', 'params': {'extra': '1'}}, 'rejected', 'no parameter'),
        ({'action': 'invoke', 'tool': 'echo-cli', 'prompt': 'x'}, 'failed', 'not installed'),
        ({'action': 'invoke', 'tool': 'echo-cli', 'prompt': ''}, 'rejected', 'non-empty'),
        ({'action': 'start', 'tool': 'echo-cli'}, 'rejected', 'needs no start'),
    ],
)
def test_requests_outside_the_catalog_are_refused(node, request_, state, message):
    async def scenario(n):
        return await n.call(request_, approver=yes)

    if state is None:
        # A smuggled `command` field is simply ignored: the catalog's own command is used.
        assert run(node, scenario)['state'] == 'ready'
        return
    with pytest.raises(NodeFailure) as failure:
        run(node, scenario)
    assert failure.value.state == state
    assert message in failure.value.detail


def test_node_shutdown_stops_the_tools_it_started(node):
    async def scenario(n):
        return await n.call({'action': 'ensure', 'tool': 'mini-llm'}, approver=yes)

    port = run(node, scenario)['port']
    assert httpx.get(f'http://127.0.0.1:{port}/health', trust_env=False).status_code == 200
    node.server.should_exit = True
    node.thread.join(timeout=20)
    assert not node.thread.is_alive()
    with pytest.raises(httpx.HTTPError):
        httpx.get(f'http://127.0.0.1:{port}/health', trust_env=False, timeout=2)


def test_cancelling_a_task_that_waits_for_approval_installs_nothing(node):
    async def scenario(n):
        await n.connect()
        message = new_data_message({'action': 'install', 'tool': 'mini-llm'}, role=Role.ROLE_USER)
        task_id, state = '', TaskState.TASK_STATE_UNSPECIFIED
        async for event in n._client.send_message(SendMessageRequest(message=message)):
            if event.HasField('task'):
                task_id, state = event.task.id, event.task.status.state
            elif event.HasField('status_update'):
                task_id, state = event.status_update.task_id, event.status_update.status.state
        assert state == TaskState.TASK_STATE_INPUT_REQUIRED
        cancelled = await n._client.cancel_task(CancelTaskRequest(id=task_id))
        return cancelled.status.state, await n.call({'action': 'status'})

    state, status = run(node, scenario)
    assert state == TaskState.TASK_STATE_CANCELED
    assert all(tool['state'] == 'not-installed' for tool in status['tools'])
