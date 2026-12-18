"""Optional natural-language front end: Claude plans, the fleet's A2A client acts.

The model only ever picks a node, a catalog tool id and declared parameters.
Nodes validate all three against their own catalog, and install approvals go to
the human operator through `approver`, never to the model.

Needs `pip install anthropic` and credentials (`ant auth login`, or ANTHROPIC_API_KEY).
"""

from __future__ import annotations

import asyncio
import json

from collections.abc import Callable
from typing import Any

from fleet.central import Approver, Fleet


MODEL = 'claude-opus-5-5'
MAX_TURNS = 20

SYSTEM = """\
You operate a fleet of machines called nodes. Each node runs an agent that can \
install, start, stop and invoke tools from its own catalog of approved LLM tools. \
You act only through the functions provided; a node rejects anything that is not \
in its catalog.

Nodes: {nodes}. Pass "all" as the node to address every node at once.

Look at the catalog or the status first when you do not know a tool's id, its \
parameters or its current state. Installs that need approval are put to the human \
operator by the system, not by you; if one is refused, report that instead of \
retrying. When you are done, say briefly what you did on which node and what, if \
anything, failed."""


def _tools(node_names: list[str]) -> list[dict[str, Any]]:
    node = {
        'type': 'string',
        'enum': [*node_names, 'all'],
        'description': 'A node name, or "all" for every node.',
    }
    one_node = {'type': 'string', 'enum': node_names, 'description': 'A node name.'}
    tool = {'type': 'string', 'description': 'A tool id from the node catalog.'}
    params = {
        'type': 'array',
        'description': 'Tool parameters as name/value pairs; empty for the defaults.',
        'items': {
            'type': 'object',
            'properties': {'name': {'type': 'string'}, 'value': {'type': 'string'}},
            'required': ['name', 'value'],
            'additionalProperties': False,
        },
    }

    def define(name: str, description: str, properties: dict[str, Any]) -> dict[str, Any]:
        return {
            'name': name,
            'description': description,
            'strict': True,
            'input_schema': {
                'type': 'object',
                'properties': properties,
                'required': list(properties),
                'additionalProperties': False,
            },
        }

    return [
        define(
            'get_catalog',
            'List the tools a node is allowed to install: id, version, interface '
            '(cli or openai-http), parameters, and whether installing needs approval.',
            {'node': node},
        ),
        define(
            'get_status',
            'Report every catalog tool on a node as not-installed, outdated, ready '
            '(command-line tool, can be invoked), stopped or running.',
            {'node': node},
        ),
        define(
            'ensure_tool',
            'Make a tool usable on a node: install it if it is missing and, for a '
            'server tool, start it and wait until it is healthy. Safe to repeat.',
            {'node': node, 'tool': tool, 'params': params},
        ),
        define(
            'stop_tool',
            'Stop a running server tool on a node. It stays installed.',
            {'node': node, 'tool': tool},
        ),
        define(
            'invoke_tool',
            'Send a prompt to a tool on one node and return its reply. A server '
            'tool must be running; pass params only for command-line tools.',
            {'node': one_node, 'tool': tool, 'prompt': {'type': 'string'}, 'params': params},
        ),
    ]


async def _execute(fleet: Fleet, name: str, args: dict[str, Any], approver: Approver | None) -> str:
    """Runs one tool call against the fleet and returns the JSON the model will read."""
    params = {pair['name']: pair['value'] for pair in args.get('params', [])}
    if name == 'invoke_tool':
        chunks: list[str] = []
        await fleet.node(args['node']).call(
            {'action': 'invoke', 'tool': args['tool'], 'prompt': args['prompt'], 'params': params},
            on_output=lambda _node, text: chunks.append(text),
        )
        return json.dumps({'reply': ''.join(chunks)}, ensure_ascii=False)

    request: dict[str, Any] = {
        'get_catalog': {'action': 'catalog'},
        'get_status': {'action': 'status'},
        'ensure_tool': {'action': 'ensure', 'tool': args.get('tool'), 'params': params},
        'stop_tool': {'action': 'stop', 'tool': args.get('tool')},
    }[name]
    outcomes = await fleet.fan_out(args['node'], request, approver=approver)
    return json.dumps(
        {
            node: {'error': str(outcome)} if isinstance(outcome, Exception) else outcome
            for node, outcome in outcomes.items()
        },
        ensure_ascii=False,
    )


async def run_agent(
    fleet: Fleet,
    instruction: str,
    *,
    approver: Approver | None = None,
    on_step: Callable[[str], None] | None = None,
    client: Any = None,
) -> str:
    """Carries out a natural-language instruction and returns the model's closing report."""
    if client is None:
        import anthropic  # noqa: PLC0415

        client = anthropic.AsyncAnthropic()

    tools = _tools(fleet.names)
    messages: list[dict[str, Any]] = [{'role': 'user', 'content': instruction}]
    for _ in range(MAX_TURNS):
        response = await client.beta.messages.create(
            model=MODEL,
            max_tokens=16000,
            system=SYSTEM.format(nodes=', '.join(fleet.names)),
            thinking={'type': 'adaptive'},
            output_config={'effort': 'medium'},
            # If a safety classifier declines the request, the API retries it on
            # the fallback model Anthropic recommends instead of returning a refusal.
            betas=['server-side-fallback-2026-07-01'],
            fallbacks='default',
            tools=tools,
            messages=messages,
        )
        if response.stop_reason == 'refusal':
            return 'The model declined this request.'
        if response.stop_reason == 'max_tokens':
            raise RuntimeError('the model ran out of output tokens mid-turn')

        messages.append({'role': 'assistant', 'content': response.content})
        if response.stop_reason == 'pause_turn':
            continue
        calls = [block for block in response.content if block.type == 'tool_use']
        if response.stop_reason != 'tool_use' or not calls:
            return '\n'.join(block.text for block in response.content if block.type == 'text')

        async def run(call: Any) -> dict[str, Any]:
            if on_step:
                on_step(f'-> {call.name} {json.dumps(call.input, ensure_ascii=False)}')
            try:
                content = await _execute(fleet, call.name, call.input, approver)
                return {'type': 'tool_result', 'tool_use_id': call.id, 'content': content}
            except Exception as exc:  # noqa: BLE001 - the model should see why a call failed
                return {
                    'type': 'tool_result',
                    'tool_use_id': call.id,
                    'content': f'Error: {exc}',
                    'is_error': True,
                }

        # Parallel calls run together, and all results go back in one message.
        results = await asyncio.gather(*(run(call) for call in calls))
        messages.append({'role': 'user', 'content': list(results)})
    raise RuntimeError(f'the model did not finish within {MAX_TURNS} turns')
