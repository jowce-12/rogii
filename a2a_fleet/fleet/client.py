"""The user's side: a small command line that talks to the PC's local runtime.

    python -m fleet.client --token-file <root>/local-token.txt agents
    python -m fleet.client --token-file ... ask pc-doctor "Why is my disk full?"
    python -m fleet.client --token-file ... ask doc-summarizer "Summarize this" --file report.txt
    python -m fleet.client --token-file ... ask echo-cli "hello" -p upper=true --yes
    python -m fleet.client --token-file ... ask report-builder "Team A" --yes --answer "week 51"
    python -m fleet.client --token-file ... ask db-helper "Which of those was the worst?" --continue
    python -m fleet.client --token-file ... ui      # open the browser screens of the local runtime

When an agent wants something from this PC that needs consent, or a PC-run
agent has to be installed first, the question is shown here: answer y/n, or
pass --yes / --no to answer in advance. When the agent itself asks something,
type the answer, or give it in advance with --answer (once per question).

Every request starts a conversation. --continue sends the next request into
the last conversation with that agent, --context <id> into a given one; claude
and pi agents then remember the earlier turns.
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import json
import mimetypes
import os
import sys
import uuid

from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx

from a2a.client import A2ACardResolver, ClientConfig, ClientFactory
from a2a.helpers import get_message_text, get_text_parts, new_raw_part, new_text_part
from a2a.types import CancelTaskRequest, Message, Role, SendMessageRequest, TaskState
from a2a.utils.errors import A2AError

from fleet.protocol import CONSENT_ANSWER, CONSENT_REQUEST, PARAMS, data_part, find_data


DEFAULT_RUNTIME = 'http://127.0.0.1:8800'

Decide = Callable[[dict[str, Any], str], Awaitable[bool]]  # consent request, question text
Answer = Callable[[str], Awaitable[str | None]]  # the agent's question -> reply, or None to give up


@dataclass
class Outcome:
    """How a request ended."""

    state: str
    detail: str
    output: str
    context_id: str = ''

    @property
    def ok(self) -> bool:
        """Whether the agent completed the request."""
        return self.state == 'completed'


def _state_name(state: int) -> str:
    return TaskState.Name(state).removeprefix('TASK_STATE_').lower().replace('_', '-')


async def ask(
    base_url: str,
    token: str,
    agent_id: str,
    text: str,
    *,
    files: tuple[Path, ...] = (),
    blobs: tuple[tuple[str, bytes, str], ...] = (),
    params: dict[str, Any] | None = None,
    decide: Decide,
    answer: Answer | None = None,
    on_output: Callable[[str], None] | None = None,
    on_progress: Callable[[str], None] | None = None,
    context_id: str | None = None,
) -> Outcome:
    """Sends one request to an agent through the local runtime and follows it to the end."""
    async with httpx.AsyncClient(
        headers={'Authorization': f'Bearer {token}'},
        timeout=httpx.Timeout(30.0, read=600.0),
        trust_env=False,  # the runtime is on loopback; never send this through a proxy
    ) as http:
        card = await A2ACardResolver(http, f'{base_url.rstrip("/")}/agents/{agent_id}').get_agent_card()
        client = ClientFactory(ClientConfig(httpx_client=http)).create(card)
        parts = [new_text_part(text)]
        for path in files:
            media_type = mimetypes.guess_type(path.name)[0] or 'application/octet-stream'
            parts.append(new_raw_part(path.read_bytes(), media_type=media_type, filename=path.name))
        for name, data, media_type in blobs:  # attachments already in memory: (file name, bytes, media type)
            parts.append(new_raw_part(data, media_type=media_type or 'application/octet-stream', filename=name))
        if params:
            parts.append(data_part(params, PARAMS))
        message = Message(role=Role.ROLE_USER, message_id=str(uuid.uuid4()), parts=parts, context_id=context_id or '')
        output: list[str] = []
        while True:
            state = TaskState.TASK_STATE_UNSPECIFIED
            status: Message | None = None
            task_id = context_id = ''
            async for event in client.send_message(SendMessageRequest(message=message)):
                kind = event.WhichOneof('payload')
                if kind == 'task':
                    task_id, context_id = event.task.id, event.task.context_id
                    state = event.task.status.state
                    if event.task.status.HasField('message'):
                        status = event.task.status.message
                elif kind == 'status_update':
                    update = event.status_update
                    task_id, context_id = update.task_id, update.context_id
                    state = update.status.state
                    if update.status.HasField('message'):
                        status = update.status.message
                        if state == TaskState.TASK_STATE_WORKING and on_progress:
                            line = get_message_text(status)
                            if line:
                                on_progress(line)
                elif kind == 'artifact_update':
                    for chunk in get_text_parts(event.artifact_update.artifact.parts):
                        output.append(chunk)
                        if on_output:
                            on_output(chunk)
                elif kind == 'message':
                    output.append(get_message_text(event.message))
                    state = TaskState.TASK_STATE_COMPLETED

            detail = get_message_text(status) if status else ''
            if state != TaskState.TASK_STATE_INPUT_REQUIRED:
                return Outcome(_state_name(state), detail, ''.join(output), context_id)
            consent = find_data(list(status.parts), CONSENT_REQUEST) if status else None
            if consent is not None:
                reply = [data_part({'approve': await decide(consent, detail)}, CONSENT_ANSWER)]
            else:
                text_reply = await answer(detail) if answer else None
                if text_reply is None:
                    # Nobody will answer: stop the agent instead of leaving it waiting.
                    with contextlib.suppress(A2AError, httpx.HTTPError):
                        await client.cancel_task(CancelTaskRequest(id=task_id))
                    return Outcome('input-required', detail, ''.join(output), context_id)
                reply = [new_text_part(text_reply)]
            message = Message(
                role=Role.ROLE_USER, message_id=str(uuid.uuid4()), parts=reply, task_id=task_id, context_id=context_id
            )


def make_decider(assume: bool | None) -> Decide:
    """Answers consent questions from --yes/--no, else asks on the terminal, else refuses."""

    async def decide(_: dict[str, Any], question: str) -> bool:
        print(f'? {question}', file=sys.stderr, flush=True)
        if assume is not None:
            print(f'  -> {"yes" if assume else "no"} (given on the command line)', file=sys.stderr, flush=True)
            return assume
        if not sys.stdin.isatty():
            print('  -> no (no terminal to ask on; pass --yes to agree)', file=sys.stderr, flush=True)
            return False
        reply = await asyncio.to_thread(input, '  allow? [y/N] ')
        return reply.strip().lower() in ('y', 'yes')

    return decide


def make_answerer(given: list[str]) -> Answer:
    """Answers an agent's questions with the --answer values in order, then on the terminal, else not at all."""
    pending = list(given)

    async def answer(question: str) -> str | None:
        print(f'? {question}', file=sys.stderr, flush=True)
        if pending:
            reply = pending.pop(0)
            print(f'  -> {reply} (given on the command line)', file=sys.stderr, flush=True)
            return reply
        if not sys.stdin.isatty():
            print('  -> no answer (no terminal to ask on; pass --answer)', file=sys.stderr, flush=True)
            return None
        return (await asyncio.to_thread(input, '  > ')) or None

    return answer


def _params(pairs: list[str]) -> dict[str, str]:
    result = {}
    for pair in pairs:
        key, sep, value = pair.partition('=')
        if not sep or not key:
            raise SystemExit(f'-p expects key=value, got {pair!r}')
        result[key] = value
    return result


async def _open_ui(base_url: str, token: str) -> int:
    import webbrowser  # noqa: PLC0415

    async with httpx.AsyncClient(headers={'Authorization': f'Bearer {token}'}, trust_env=False) as http:
        response = await http.post(f'{base_url.rstrip("/")}/ui/login-link')
    if response.status_code != 200:
        print(f'FAILED {response.status_code}: {response.text}', file=sys.stderr)
        return 1
    url = response.json()['url']
    if not webbrowser.open(url):
        print(f'open this link within a minute: {url}')
    return 0


async def _list(base_url: str, token: str) -> int:
    async with httpx.AsyncClient(headers={'Authorization': f'Bearer {token}'}, trust_env=False) as http:
        response = await http.get(f'{base_url.rstrip("/")}/agents')
    if response.status_code != 200:
        print(f'FAILED {response.status_code}: {response.text}', file=sys.stderr)
        return 1
    for agent in response.json()['agents']:
        where = agent['runs_on'] + (f' ({agent["state"]})' if 'state' in agent else '')
        uses = ', '.join(agent.get('client_capabilities') or [])
        on_pc = agent.get('pc_mcp_servers') or []
        servers = ', '.join(server for server in agent.get('mcp_servers') or [] if server not in on_pc)
        print(f'{agent["id"]:<16} {where:<26} {agent["description"]}')
        if servers:
            print(f'{"":<16} uses MCP servers: {servers}')
        if on_pc:
            print(f'{"":<16} uses tools on this PC: {", ".join(on_pc)}')
        if uses:
            print(f'{"":<16} may ask this PC for: {uses}')
    return 0


def main(argv: list[str] | None = None) -> None:
    """Command-line entry point."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--runtime', default=os.environ.get('FLEET_RUNTIME', DEFAULT_RUNTIME))
    parser.add_argument('--token-file', type=Path, default=os.environ.get('FLEET_TOKEN_FILE'),
                        help="the local runtime's local-token.txt (or set FLEET_TOKEN_FILE)")  # fmt: skip
    commands = parser.add_subparsers(dest='command', required=True)
    commands.add_parser('agents', help='list the agents this PC can use')
    commands.add_parser('ui', help='open the browser screens of the local runtime')
    sub = commands.add_parser('ask', help='send a request to an agent')
    sub.add_argument('agent')
    sub.add_argument('text')
    sub.add_argument('--file', action='append', default=[], type=Path, help='attach a file (repeatable)')
    sub.add_argument('-p', '--param', action='append', default=[], metavar='KEY=VALUE')
    thread = sub.add_mutually_exclusive_group()
    thread.add_argument('--continue', action='store_true', dest='resume',
                        help='continue the last conversation with this agent')  # fmt: skip
    thread.add_argument('--context', help='continue the conversation with this id')
    choice = sub.add_mutually_exclusive_group()
    choice.add_argument('--yes', action='store_const', const=True, dest='assume', help='agree to every question')
    choice.add_argument('--no', action='store_const', const=False, dest='assume', help='refuse every question')
    sub.add_argument('--answer', action='append', default=[], metavar='TEXT',
                     help="answer to the agent's next question (repeatable, in order)")  # fmt: skip
    args = parser.parse_args(argv)
    if not args.token_file:
        parser.error('--token-file (or FLEET_TOKEN_FILE) is required')
    token = Path(args.token_file).read_text(encoding='utf-8').strip()
    # Remembers each agent's last conversation, next to the token file.
    state_path = Path(args.token_file).with_name('client-conversations.json')
    try:
        last = json.loads(state_path.read_text(encoding='utf-8'))
    except (OSError, ValueError):
        last = {}

    try:
        if args.command == 'agents':
            sys.exit(asyncio.run(_list(args.runtime, token)))
        if args.command == 'ui':
            sys.exit(asyncio.run(_open_ui(args.runtime, token)))
        context_id = args.context or (last.get(args.agent) if args.resume else None)
        if args.resume and not context_id:
            parser.error(f'no earlier conversation with {args.agent} to continue')
        outcome = asyncio.run(
            ask(
                args.runtime,
                token,
                args.agent,
                args.text,
                files=tuple(args.file),
                params=_params(args.param),
                decide=make_decider(args.assume),
                answer=make_answerer(args.answer),
                on_output=lambda chunk: print(chunk, end='', flush=True),
                on_progress=lambda line: print(f'  [{args.agent}] {line}', file=sys.stderr, flush=True),
                context_id=context_id,
            )
        )
    except (A2AError, httpx.HTTPError, OSError) as exc:
        print(f'FAILED {exc}', file=sys.stderr)
        sys.exit(1)
    if outcome.output and not outcome.output.endswith('\n'):
        print()
    if outcome.context_id:
        last[args.agent] = outcome.context_id
        with contextlib.suppress(OSError):
            state_path.write_text(json.dumps(last, indent=2), encoding='utf-8')
        print(f'  (conversation {outcome.context_id}: --continue to follow up)', file=sys.stderr)
    if not outcome.ok:
        print(f'FAILED {outcome.state}: {outcome.detail}', file=sys.stderr)
        sys.exit(1)


if __name__ == '__main__':
    main()

