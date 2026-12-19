"""Conversations: follow-ups in the same A2A context reuse the agent's session, for that user only."""

from __future__ import annotations

import asyncio
import time

from types import SimpleNamespace

from a2a.types import CancelTaskRequest, GetTaskRequest, TaskState

from fleet import client
from test_e2e import ScriptedClaude, _local_client, _until_question, ask


def answer(value):
    return SimpleNamespace(stop_reason='end_turn', content=[SimpleNamespace(type='text', text=value)])


def texts(message):
    """The text of a request message: user turns are dicts, replayed assistant turns are SDK-like objects."""
    return ' '.join(block['text'] if isinstance(block, dict) else block.text for block in message['content'])


def wait_until(condition, timeout=10.0):
    deadline = time.monotonic() + timeout
    while not condition():
        assert time.monotonic() < deadline, 'condition not reached in time'
        time.sleep(0.05)


def direct(world, user, agent, text, context_id=None):
    """A request straight to the gateway, as `user`."""
    async def decide(_consent, _question):
        return False

    return asyncio.run(
        client.ask(world.gateway_url, world.tokens[user], agent, text, decide=decide, context_id=context_id)
    )


def ask_in(world, agent, text, context_id):
    async def decide(_consent, _question):
        return True

    outcome = asyncio.run(
        client.ask(world.local_url, world.local_token, agent, text, decide=decide, context_id=context_id)
    )
    return outcome, None


def test_a_follow_up_in_the_same_conversation_sees_the_earlier_turns(world):
    claude = ScriptedClaude(answer('INC-1037 was the worst.'), answer('It is still being monitored.'), answer('Hello.'))
    world.gateway._claude_client_factory = lambda: claude

    first, _ = ask(world, 'db-helper', 'Which incident last week was the worst?')
    assert first.ok and first.context_id
    second, _ = ask_in(world, 'db-helper', 'Is it fixed?', first.context_id)
    assert second.ok and second.output == 'It is still being monitored.'
    history = claude.requests[1]['messages']
    assert [message['role'] for message in history] == ['user', 'assistant', 'user']
    assert 'Which incident last week' in texts(history[0]) and 'INC-1037 was the worst.' in texts(history[1])
    assert world.gateway.conversations == 1

    # A request without a context starts a conversation of its own.
    third, _ = ask(world, 'db-helper', 'Hi')
    assert third.context_id != first.context_id
    assert len(claude.requests[2]['messages']) == 1
    assert world.gateway.conversations == 2


def test_another_user_cannot_continue_someone_elses_conversation(world):
    claude = ScriptedClaude(answer('Noted: 42.'), answer('I have no number from you.'), answer('Your number is 42.'))
    world.gateway._claude_client_factory = lambda: claude

    alice = direct(world, 'alice', 'notes-helper', 'Remember the number 42.')
    assert alice.ok
    bob = direct(world, 'bob', 'notes-helper', 'What number did I give you?', context_id=alice.context_id)
    assert bob.ok
    assert len(claude.requests[1]['messages']) == 1  # bob's turn carries none of alice's history
    again = direct(world, 'alice', 'notes-helper', 'What number?', context_id=alice.context_id)
    assert again.output == 'Your number is 42.'
    assert [message['role'] for message in claude.requests[2]['messages']] == ['user', 'assistant', 'user']
    assert world.gateway.conversations == 2


def test_a_conversation_answers_one_request_at_a_time(world):
    log = str(world.home / 'logs' / 'sync.log')
    claude = ScriptedClaude(
        SimpleNamespace(stop_reason='tool_use', content=[
            SimpleNamespace(type='tool_use', id='t1', name='read_file', input={'path': log, 'max_bytes': 10, 'from_end': True}),
        ]),
    )  # fmt: skip
    world.gateway._claude_client_factory = lambda: claude

    async def scenario():
        http, a2a = await _local_client(world, 'db-helper')
        try:
            task_id = await _until_question(a2a, 'read my log')  # waiting for consent on the PC
            context_id = (await a2a.get_task(GetTaskRequest(id=task_id))).context_id

            async def decide(_consent, _question):
                return True

            busy = await client.ask(world.local_url, world.local_token, 'db-helper', 'and now?', decide=decide,
                                    context_id=context_id)  # fmt: skip
            cancelled = await a2a.cancel_task(CancelTaskRequest(id=task_id))
            return busy, cancelled.status.state
        finally:
            await http.aclose()

    busy, state = asyncio.run(scenario())
    assert busy.state == 'rejected' and 'still answering' in busy.detail
    assert state == TaskState.TASK_STATE_CANCELED
    wait_until(lambda: world.gateway.conversations == 0)  # a cancelled turn ends its conversation


def test_idle_conversations_close_and_each_user_has_a_limit(world):
    claude = ScriptedClaude(*(answer(f'answer {n}') for n in range(5)))
    world.gateway._claude_client_factory = lambda: claude
    world.gateway.conversations_per_user = 2

    for n in range(3):
        assert direct(world, 'alice', 'notes-helper', f'question {n}').ok
    assert world.gateway.conversations == 2  # the oldest idle one made room

    world.gateway.conversation_idle = 0.3
    wait_until(lambda: world.gateway.conversations == 0)
    assert not any((world.work / 'gateway' / 'conversations').iterdir())


def test_a_failed_turn_ends_the_conversation(world):
    claude = ScriptedClaude(SimpleNamespace(stop_reason='refusal', content=[]))
    world.gateway._claude_client_factory = lambda: claude
    outcome = direct(world, 'alice', 'notes-helper', 'anything')
    assert outcome.state == 'failed'
    assert world.gateway.conversations == 0
