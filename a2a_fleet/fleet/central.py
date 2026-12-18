"""The central side: an A2A client that drives node agents, plus a command line for it.

    python -m fleet.central --nodes nodes.yaml nodes
    python -m fleet.central --nodes nodes.yaml status
    python -m fleet.central --nodes nodes.yaml run pc-01 mini-llm -p model=mini-1 --yes
    python -m fleet.central --nodes nodes.yaml invoke pc-01 mini-llm "hello"
    python -m fleet.central --nodes nodes.yaml stop all mini-llm
    python -m fleet.central --nodes nodes.yaml ask "start mini-llm on every node"

A node name of `all` fans the request out to every node in parallel.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys

from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx
import yaml

from a2a.client import (
    A2ACardResolver,
    A2AClientError,
    AuthInterceptor,
    Client,
    ClientCallContext,
    ClientConfig,
    ClientFactory,
    CredentialService,
)
from a2a.helpers import get_data_parts, get_message_text, get_text_parts, new_data_message
from a2a.types import AgentCard, Artifact, Role, SendMessageRequest, TaskState


StatusHandler = Callable[[str, str], None]  # node, progress text
OutputHandler = Callable[[str, str], None]  # node, text chunk
Approver = Callable[[str, str], Awaitable[bool]]  # node, question -> approved


class NodeFailure(RuntimeError):
    """A node ended a request in any state other than completed."""

    def __init__(self, node: str, state: str, detail: str) -> None:
        super().__init__(f'{node}: {state}: {detail}' if detail else f'{node}: {state}')
        self.node = node
        self.state = state
        self.detail = detail


@dataclass(frozen=True)
class NodeConfig:
    """Where a node agent lives and the token that opens it."""

    name: str
    url: str
    token: str


def load_nodes(path: str | Path) -> dict[str, NodeConfig]:
    """Reads the node list. Tokens come from a file or an environment variable, never inline."""
    path = Path(path)
    with open(path, encoding='utf-8') as handle:
        raw = yaml.safe_load(handle) or {}
    nodes: dict[str, NodeConfig] = {}
    for name, entry in (raw.get('nodes') or {}).items():
        if name == 'all':
            raise ValueError('"all" is reserved and cannot be a node name')
        if 'token_env' in entry:
            token = os.environ.get(entry['token_env'], '')
            if not token:
                raise ValueError(f'node {name}: environment variable {entry["token_env"]} is not set')
        elif 'token_file' in entry:
            token = (path.parent / entry['token_file']).read_text(encoding='utf-8').strip()
        else:
            raise ValueError(f'node {name}: needs token_file or token_env')
        nodes[name] = NodeConfig(name=name, url=entry['url'], token=token)
    if not nodes:
        raise ValueError(f'{path} lists no nodes')
    return nodes


class _StaticToken(CredentialService):
    def __init__(self, scheme: str, token: str) -> None:
        self._scheme = scheme
        self._token = token

    async def get_credentials(
        self, security_scheme_name: str, context: ClientCallContext | None
    ) -> str | None:
        return self._token if security_scheme_name == self._scheme else None


class Node:
    """One node agent, reached over A2A."""

    def __init__(self, config: NodeConfig) -> None:
        self.name = config.name
        self._config = config
        self._http: httpx.AsyncClient | None = None
        self._client: Client | None = None
        self.card: AgentCard | None = None

    async def connect(self) -> AgentCard:
        """Fetches the agent card and builds a client that authenticates as the card requires."""
        if self._client is None or self.card is None:
            # Requests can sit quiet for a while (large downloads); the server's
            # SSE keep-alives arrive well inside the read timeout.
            self._http = httpx.AsyncClient(timeout=httpx.Timeout(30.0, read=300.0))
            self.card = await A2ACardResolver(self._http, self._config.url).get_agent_card()
            scheme = next(iter(self.card.security_schemes), 'bearer')
            self._client = ClientFactory(ClientConfig(httpx_client=self._http)).create(
                self.card, [AuthInterceptor(_StaticToken(scheme, self._config.token))]
            )
        return self.card

    async def close(self) -> None:
        """Releases the connection."""
        if self._client is not None:
            await self._client.close()
        if self._http is not None:
            await self._http.aclose()
        self._client = self._http = None

    async def call(
        self,
        request: dict[str, Any],
        *,
        on_status: StatusHandler | None = None,
        on_output: OutputHandler | None = None,
        approver: Approver | None = None,
    ) -> dict[str, Any]:
        """Sends one request and follows its task to the end.

        Returns the task's `result` artifact. If the node pauses the task to ask
        for approval, `approver` decides and the answer goes back on the same task.
        """
        await self.connect()
        assert self._client is not None
        message = new_data_message(request, role=Role.ROLE_USER)
        while True:
            state = TaskState.TASK_STATE_UNSPECIFIED
            detail = ''
            result: dict[str, Any] | None = None
            task_id = context_id = ''

            def take(artifact: Artifact) -> None:
                nonlocal result
                if artifact.name == 'result':
                    data = get_data_parts(artifact.parts)
                    result = _narrow(data[0]) if data else {}
                elif on_output:
                    for text in get_text_parts(artifact.parts):
                        on_output(self.name, text)

            async for event in self._client.send_message(SendMessageRequest(message=message)):
                kind = event.WhichOneof('payload')
                if kind == 'task':
                    task_id, context_id = event.task.id, event.task.context_id
                    state = event.task.status.state
                    detail = get_message_text(event.task.status.message) or detail
                    for artifact in event.task.artifacts:
                        take(artifact)
                elif kind == 'status_update':
                    update = event.status_update
                    task_id, context_id = update.task_id, update.context_id
                    state = update.status.state
                    text = get_message_text(update.status.message)
                    detail = text or detail
                    # Only progress is reported here: a question goes to the
                    # approver and a failure is raised, each exactly once.
                    if on_status and text and state == TaskState.TASK_STATE_WORKING:
                        on_status(self.name, text)
                elif kind == 'artifact_update':
                    take(event.artifact_update.artifact)
                elif kind == 'message':
                    detail = get_message_text(event.message)

            if state == TaskState.TASK_STATE_INPUT_REQUIRED:
                approved = bool(approver and await approver(self.name, detail))
                message = new_data_message(
                    {'approve': approved},
                    task_id=task_id,
                    context_id=context_id,
                    role=Role.ROLE_USER,
                )
                continue
            if state == TaskState.TASK_STATE_COMPLETED and result is not None:
                return result
            raise NodeFailure(self.name, _state_name(state), detail)


def _narrow(value: Any) -> Any:
    """Undoes the wire format's habit of turning every integer into a float (8801 -> 8801.0)."""
    if isinstance(value, float) and value.is_integer():
        return int(value)
    if isinstance(value, dict):
        return {key: _narrow(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_narrow(item) for item in value]
    return value


def _state_name(state: int) -> str:
    return TaskState.Name(state).removeprefix('TASK_STATE_').lower().replace('_', '-')


class Fleet:
    """All configured nodes. Use as an async context manager."""

    def __init__(self, nodes: dict[str, NodeConfig]) -> None:
        self._nodes = {name: Node(config) for name, config in nodes.items()}

    async def __aenter__(self) -> Fleet:
        return self

    async def __aexit__(self, *_: object) -> None:
        await asyncio.gather(*(node.close() for node in self._nodes.values()))

    @property
    def names(self) -> list[str]:
        """Configured node names."""
        return list(self._nodes)

    def node(self, name: str) -> Node:
        """Looks a node up by name."""
        if name not in self._nodes:
            raise KeyError(f'unknown node {name!r} (configured: {", ".join(self._nodes)})')
        return self._nodes[name]

    def select(self, name: str) -> list[Node]:
        """`all` means every node; anything else is one node."""
        return list(self._nodes.values()) if name == 'all' else [self.node(name)]

    async def fan_out(
        self, target: str, request: dict[str, Any], **handlers: Any
    ) -> dict[str, dict[str, Any] | Exception]:
        """Sends the same request to the selected nodes in parallel."""
        nodes = self.select(target)
        outcomes = await asyncio.gather(
            *(node.call(request, **handlers) for node in nodes), return_exceptions=True
        )
        for outcome in outcomes:
            if isinstance(outcome, BaseException) and not isinstance(outcome, Exception):
                raise outcome
        return {node.name: outcome for node, outcome in zip(nodes, outcomes, strict=True)}


# --- command line -----------------------------------------------------------


def _print_status(node: str, text: str) -> None:
    print(f'[{node}] {text}', flush=True)


def _print_output(_: str, text: str) -> None:
    print(text, end='', flush=True)


def make_approver(assume_yes: bool) -> Approver:
    """Approves on `--yes`, asks on a terminal, and refuses when it can do neither."""

    async def approve(node: str, question: str) -> bool:
        print(f'[{node}] approval needed: {question}', flush=True)
        if assume_yes:
            print(f'[{node}] approved (--yes)', flush=True)
            return True
        if not sys.stdin.isatty():
            print(f'[{node}] refused: no terminal to ask on; re-run with --yes', flush=True)
            return False
        answer = await asyncio.to_thread(input, f'[{node}] approve? [y/N] ')
        return answer.strip().lower() in ('y', 'yes')

    return approve


def _parse_params(pairs: list[str]) -> dict[str, str]:
    params: dict[str, str] = {}
    for pair in pairs:
        key, sep, value = pair.partition('=')
        if not sep or not key:
            raise SystemExit(f'-p expects key=value, got {pair!r}')
        params[key] = value
    return params


def _tool_line(node: str, tool: dict[str, Any]) -> str:
    extras = [f'port {tool["port"]}', f'pid {tool["pid"]}'] if tool['state'] == 'running' else []
    extras += [f'{key}={value}' for key, value in (tool.get('params') or {}).items()]
    version = tool['installed_version'] or '-'
    return f'{node:<12} {tool["tool"]:<16} {tool["state"]:<14} {version:<10} {", ".join(extras)}'.rstrip()


def _report(outcomes: dict[str, dict[str, Any] | Exception]) -> int:
    """Prints each node's outcome and returns the process exit code."""
    failed = False
    for node, outcome in outcomes.items():
        if isinstance(outcome, Exception):
            failed = True
            text = str(outcome) if isinstance(outcome, NodeFailure) else f'{node}: {outcome}'
            print(f'FAILED {text}', file=sys.stderr, flush=True)
        elif 'state' in outcome:
            print(_tool_line(node, outcome), flush=True)
        elif all('state' in tool for tool in outcome.get('tools', [{}])):
            for tool in outcome['tools']:
                print(_tool_line(node, tool), flush=True)
        else:
            print(f'[{node}] {json.dumps(outcome, ensure_ascii=False, sort_keys=True)}', flush=True)
    return 1 if failed else 0


async def _ask(fleet: Fleet, instruction: str, approver: Approver) -> int:
    try:
        import anthropic  # noqa: PLC0415
    except ImportError:
        print('FAILED `ask` needs the Anthropic SDK: pip install anthropic', file=sys.stderr)
        return 1
    from fleet.llm_agent import run_agent  # noqa: PLC0415

    try:
        print(await run_agent(fleet, instruction, approver=approver, on_step=print))
    except anthropic.AuthenticationError:
        print('FAILED no valid Claude credentials: run `ant auth login` or set ANTHROPIC_API_KEY', file=sys.stderr)
    except anthropic.RateLimitError:
        print('FAILED Claude API rate limit reached; try again later', file=sys.stderr)
    except anthropic.APIStatusError as exc:
        print(f'FAILED Claude API error {exc.status_code}: {exc.message}', file=sys.stderr)
    except anthropic.APIConnectionError as exc:
        print(f'FAILED cannot reach the Claude API: {exc}', file=sys.stderr)
    except anthropic.AnthropicError as exc:
        print(f'FAILED {exc}', file=sys.stderr)
    except TypeError as exc:
        # The SDK raises a bare TypeError when it finds no credentials at all.
        if 'authentication method' not in str(exc):
            raise
        print('FAILED no Claude credentials found: run `ant auth login` or set ANTHROPIC_API_KEY', file=sys.stderr)
    else:
        return 0
    return 1


async def _run(args: argparse.Namespace) -> int:
    approver = make_approver(getattr(args, 'yes', False))
    async with Fleet(load_nodes(args.nodes)) as fleet:
        command = args.command
        if command == 'nodes':
            code = 0
            for name in fleet.names:
                try:
                    card = await fleet.node(name).connect()
                except (A2AClientError, httpx.HTTPError) as exc:
                    code = 1
                    print(f'{name}: unreachable ({exc})', file=sys.stderr)
                    continue
                tools = [skill.name for skill in card.skills if 'tool' in skill.tags]
                print(f'{name}: {card.name} at {card.supported_interfaces[0].url}  tools: {", ".join(tools)}')
            return code
        if command == 'ask':
            return await _ask(fleet, args.instruction, approver)
        if command == 'invoke':
            result = await fleet.node(args.node).call(
                {
                    'action': 'invoke',
                    'tool': args.tool,
                    'prompt': args.prompt,
                    'params': _parse_params(args.param),
                },
                on_output=_print_output,
            )
            print(f'\n[{args.node}] {result["output_chars"]} characters from {result["tool"]}', flush=True)
            return 0

        request: dict[str, Any] = {'action': {'run': 'ensure'}.get(command, command)}
        if command in ('install', 'uninstall', 'run', 'start', 'stop'):
            request['tool'] = args.tool
        if command in ('run', 'start'):
            request['params'] = _parse_params(args.param)
        return _report(
            await fleet.fan_out(args.node, request, on_status=_print_status, approver=approver)
        )


def main(argv: list[str] | None = None) -> None:
    """Command-line entry point."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--nodes', required=True, type=Path, help='YAML file listing node agents')
    commands = parser.add_subparsers(dest='command', required=True)

    commands.add_parser('nodes', help='fetch every agent card')
    for name, text in (('status', 'installed and running tools'), ('catalog', 'tools a node may install')):
        sub = commands.add_parser(name, help=text)
        sub.add_argument('node', nargs='?', default='all')
    for name, text in (
        ('install', 'install a tool'),
        ('uninstall', 'stop and remove a tool'),
        ('run', 'install if needed, then start (server tools)'),
        ('start', 'start an installed server tool'),
        ('stop', 'stop a running server tool'),
    ):
        sub = commands.add_parser(name, help=text)
        sub.add_argument('node', help='node name, or "all"')
        sub.add_argument('tool')
        if name in ('run', 'start'):
            sub.add_argument('-p', '--param', action='append', default=[], metavar='KEY=VALUE')
        if name in ('install', 'run'):
            sub.add_argument('--yes', action='store_true', help='approve installs that ask for it')
    sub = commands.add_parser('invoke', help='send a prompt to a tool')
    sub.add_argument('node')
    sub.add_argument('tool')
    sub.add_argument('prompt')
    sub.add_argument('-p', '--param', action='append', default=[], metavar='KEY=VALUE')
    sub = commands.add_parser('ask', help='let an LLM plan and carry out a request (needs ANTHROPIC_API_KEY)')
    sub.add_argument('instruction')
    sub.add_argument('--yes', action='store_true', help='approve installs that ask for it')

    args = parser.parse_args(argv)
    try:
        code = asyncio.run(_run(args))
    except (NodeFailure, KeyError, ValueError) as exc:
        print(f'FAILED {exc.args[0] if isinstance(exc, KeyError) else exc}', file=sys.stderr)
        code = 1
    except (A2AClientError, httpx.HTTPError) as exc:
        print(f'FAILED cannot reach node: {exc}', file=sys.stderr)
        code = 1
    sys.exit(code)


if __name__ == '__main__':
    main()
