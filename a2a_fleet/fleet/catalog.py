"""Agent catalog: the one list of agents there are, where each runs, and how it is launched.

The gateway owns the catalog. It runs the `runs_on: server` agents itself and
hands the `runs_on: client` entries to each PC's local runtime, which installs
those on the PC. A request arriving over A2A can only name an agent and fill
declared parameters; it can never supply a URL, a file path or a command line.
"""

from __future__ import annotations

import copy
import re

from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

import yaml

from fleet.protocol import CAPABILITIES


ID_RE = re.compile(r'^[a-z0-9][a-z0-9._-]{0,63}$')
VERSION_RE = re.compile(r'^[0-9A-Za-z][0-9A-Za-z._+-]{0,31}$')
FILE_RE = re.compile(r'^[A-Za-z0-9][A-Za-z0-9._+-]{0,127}$')
SHA_RE = re.compile(r'^[0-9a-f]{64}$')
USER_RE = re.compile(r'^[A-Za-z0-9][A-Za-z0-9._@-]{0,63}$')
PLACEHOLDER_RE = re.compile(r'\{([a-z_][a-z0-9_]*)\}')

RUNS_ON = ('server', 'client')
INSTALL_TYPES = ('zip', 'file', 'msi', 'inno', 'nsis', 'winget', 'builtin')
# cli:         one process per request; prompt on stdin or as an argument; stdout is the reply.
# openai-http: a long-running server with an OpenAI-compatible chat endpoint.
# stdio-agent: one process per request speaking JSON lines; may ask the caller's PC for information.
# claude:      an agent built into the gateway: Claude with the declared client capabilities
#              and the tools of its MCP servers.
# pi:          an agent built into the gateway: the pi coding agent (any model pi supports, such
#              as GLM-5.3) with the same tools as `claude`, its own shell and file tools turned off.
# mcp:         an MCP server (stdio). Not an agent anyone calls: a tool source for claude and pi agents,
#              on the server or on the PC.
# http:        any HTTP API: a request built from a template, the answer taken from the response.
INTERFACE_TYPES = ('cli', 'openai-http', 'stdio-agent', 'claude', 'pi', 'mcp', 'http')
CLIENT_INTERFACES = ('cli', 'openai-http', 'stdio-agent', 'mcp', 'http')
HTTP_METHODS = ('GET', 'POST', 'PUT')
ENV_RE = re.compile(r'\$\{([A-Z_][A-Z0-9_]*)\}')
ASKING_INTERFACES = ('stdio-agent', 'claude', 'pi')
MODEL_INTERFACES = ('claude', 'pi')
PI_THINKING = ('off', 'minimal', 'low', 'medium', 'high', 'xhigh', 'max')
PI_NAME_RE = re.compile(r'^[A-Za-z0-9][A-Za-z0-9._:/@-]{0,127}$')
PARAM_TYPES = ('str', 'int', 'float', 'bool')
DEFAULT_CLAUDE_MODEL = 'claude-opus-5-5'

# Placeholders the host fills in itself. `python` is the interpreter running the
# gateway or the local runtime (in the packaged .exe, the one inside it); it exists
# so the demo agents (plain scripts) run on any OS. A real Windows agent launches
# as `{install_dir}/agent.exe`.
BUILTINS = ('install_dir', 'port', 'python', 'prompt')

MAX_PROMPT_CHARS_AS_ARG = 8000  # Windows caps a command line at ~32k chars.


class CatalogError(ValueError):
    """The catalog file is malformed, or a request does not fit the catalog."""


@dataclass(frozen=True)
class ParamSpec:
    """One user-settable parameter of an agent, with the rule its value must pass."""

    name: str
    type: str
    default: Any = None
    required: bool = False
    pattern: re.Pattern[str] | None = None
    choices: tuple[Any, ...] | None = None
    min: float | None = None
    max: float | None = None

    def coerce(self, value: Any) -> Any:
        """Validates `value` and returns it in the declared type."""
        value = self._typed(value)
        if self.choices is not None and value not in self.choices:
            raise CatalogError(
                f'parameter {self.name!r}: {value!r} is not one of {list(self.choices)}'
            )
        if self.pattern is not None and not self.pattern.fullmatch(value):
            raise CatalogError(
                f'parameter {self.name!r}: {value!r} does not match {self.pattern.pattern!r}'
            )
        if self.min is not None and value < self.min:
            raise CatalogError(f'parameter {self.name!r}: {value} is below {self.min}')
        if self.max is not None and value > self.max:
            raise CatalogError(f'parameter {self.name!r}: {value} is above {self.max}')
        return value

    def _typed(self, value: Any) -> Any:
        bad = CatalogError(f'parameter {self.name!r}: expected {self.type}, got {value!r}')
        if self.type == 'bool':
            if isinstance(value, bool):
                return value
            if isinstance(value, str) and value.lower() in ('true', 'false'):
                return value.lower() == 'true'
            raise bad
        if self.type == 'str':
            if isinstance(value, str):
                return value
            raise bad
        if isinstance(value, bool):
            raise bad
        if self.type == 'int':
            # A2A data parts carry every number as a double, so 4 arrives as 4.0.
            if isinstance(value, int) or (isinstance(value, float) and value.is_integer()):
                return int(value)
            if isinstance(value, str) and re.fullmatch(r'-?\d+', value):
                return int(value)
            raise bad
        if isinstance(value, (int, float)):
            return float(value)
        if isinstance(value, str):
            try:
                return float(value)
            except ValueError:
                raise bad from None
        raise bad


@dataclass(frozen=True)
class AgentSpec:
    """One catalog entry: where the agent runs, where its package comes from, how it is launched."""

    id: str
    version: str
    description: str
    runs_on: str
    install_type: str
    interface: str
    command: tuple[str, ...] = ()
    package_file: str | None = None
    sha256: str | None = None
    signer: str | None = None
    verify_file: str | None = None
    install_args: tuple[str, ...] = ()
    winget_id: str | None = None
    prompt_via: str = 'stdin'
    timeout_sec: float = 120.0
    health_path: str = '/health'
    chat_path: str = '/v1/chat/completions'
    model: str = ''
    provider: str = ''
    thinking: str = ''
    system: str = ''
    startup_timeout_sec: float = 30.0
    params: dict[str, ParamSpec] = field(default_factory=dict)
    client_capabilities: tuple[str, ...] = ()
    mcp_servers: tuple[str, ...] = ()
    allowed_users: tuple[str, ...] | None = None
    # http agents: where to send the request, how to build it, where the answer is.
    url: str = ''
    request: dict[str, Any] = field(default_factory=dict)
    response_path: str = ''

    @property
    def is_agent(self) -> bool:
        """Whether callers can use this entry directly (an MCP server is only a tool source)."""
        return self.interface != 'mcp'

    @property
    def is_server_process(self) -> bool:
        """Whether the agent is a long-running process that must be started before use."""
        return self.interface == 'openai-http' or (self.interface == 'http' and bool(self.command))

    @property
    def needs_install(self) -> bool:
        """Whether the agent comes from a package (everything except built-in agents)."""
        return self.install_type != 'builtin'

    @property
    def accepts_params(self) -> bool:
        """Whether a request may set parameters (a shared server process takes only its defaults)."""
        return self.interface in ('cli', 'stdio-agent', 'http')

    def allows(self, user: str) -> bool:
        """Whether `user` may call this agent."""
        return self.allowed_users is None or user in self.allowed_users

    def resolve_params(self, given: dict[str, Any] | None) -> dict[str, Any]:
        """Checks request parameters against the specs and fills in defaults."""
        given = dict(given or {})
        if given and not self.accepts_params:
            raise CatalogError(f'{self.id} takes no parameters per request')
        unknown = sorted(set(given) - set(self.params))
        if unknown:
            raise CatalogError(
                f'agent {self.id!r} has no parameter {unknown[0]!r} (declared: {sorted(self.params)})'
            )
        resolved: dict[str, Any] = {}
        for name, spec in self.params.items():
            if name in given:
                resolved[name] = spec.coerce(given[name])
            elif spec.required:
                raise CatalogError(f'agent {self.id!r} requires parameter {name!r}')
            else:
                resolved[name] = spec.default
        return resolved

    def render_command(self, values: dict[str, Any]) -> list[str]:
        """Builds the argv. Each template item stays one argument; nothing reaches a shell."""
        return [_substitute(arg, values) for arg in self.command]

    def render_model(self, values: dict[str, Any]) -> str:
        """The model name sent to an OpenAI-compatible server."""
        return _substitute(self.model, values)

    def summary(self) -> dict[str, Any]:
        """What a caller is allowed to know about this agent."""
        return {
            'id': self.id,
            'version': self.version,
            'description': self.description,
            'runs_on': self.runs_on,
            'interface': self.interface,
            'client_capabilities': list(self.client_capabilities),
            'mcp_servers': list(self.mcp_servers),
            'params': {
                name: {
                    'type': spec.type,
                    'default': spec.default,
                    'required': spec.required,
                    **({'choices': list(spec.choices)} if spec.choices else {}),
                    **({'pattern': spec.pattern.pattern} if spec.pattern else {}),
                }
                for name, spec in self.params.items()
                if self.accepts_params
            },
        }


@dataclass(frozen=True)
class Catalog:
    """The set of agents, and the one repository their packages come from."""

    repo_base: str
    agents: dict[str, AgentSpec]
    raw: dict[str, dict[str, Any]] = field(default_factory=dict)

    def get(self, agent_id: Any) -> AgentSpec:
        """Returns the agent, or raises `CatalogError` for anything not in the catalog."""
        if not isinstance(agent_id, str) or agent_id not in self.agents:
            raise CatalogError(
                f'agent {agent_id!r} is not in the catalog (available: {sorted(self.agents)})'
            )
        return self.agents[agent_id]

    def on(self, runs_on: str) -> list[AgentSpec]:
        """The agents that run on the server, or on the client."""
        return [agent for agent in self.agents.values() if agent.runs_on == runs_on]

    def mcp_servers_for(self, agent: AgentSpec, user: str, runs_on: str | None = None) -> list[str]:
        """The MCP servers whose tools `agent` may use while working for `user` (on the server, or the PC)."""
        return [
            server
            for server in agent.mcp_servers
            if self.agents[server].allows(user) and runs_on in (None, self.agents[server].runs_on)
        ]

    def asks_pc(self, agent: AgentSpec) -> bool:
        """Whether the agent may stop to ask the caller's PC (capabilities or MCP servers there)."""
        return bool(agent.client_capabilities) or any(
            self.agents[server].runs_on == 'client' for server in agent.mcp_servers
        )

    def client_document(self, user: str) -> dict[str, Any]:
        """The catalog a PC's local runtime receives: the client-run agents this user may use."""
        return {
            'repo_base': self.repo_base,
            'agents': [
                copy.deepcopy(self.raw[agent.id])
                for agent in self.on('client')
                if agent.allows(user)
            ],
        }


def _substitute(template: str, values: dict[str, Any]) -> str:
    def replace_one(match: re.Match[str]) -> str:
        value = values[match.group(1)]
        if isinstance(value, bool):
            return 'true' if value else 'false'
        return str(value)

    return PLACEHOLDER_RE.sub(replace_one, template)


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise CatalogError(message)


def _parse_param(agent_id: str, name: str, raw: Any) -> ParamSpec:
    where = f'agent {agent_id!r} parameter {name!r}'
    _require(isinstance(raw, dict), f'{where}: must be a mapping')
    _require(
        re.fullmatch(r'[a-z_][a-z0-9_]*', name) is not None and name not in BUILTINS,
        f'{where}: invalid or reserved name',
    )
    ptype = raw.get('type')
    _require(ptype in PARAM_TYPES, f'{where}: type must be one of {PARAM_TYPES}')
    pattern = raw.get('pattern')
    choices = raw.get('choices')
    if ptype == 'str':
        # An unconstrained string would let a request smuggle extra flags into argv.
        _require(bool(pattern) or bool(choices), f'{where}: a str parameter needs `pattern` or `choices`')
        _require(
            raw.get('min') is None and raw.get('max') is None,
            f'{where}: `min`/`max` only apply to int and float',
        )
    else:
        _require(pattern is None, f'{where}: `pattern` only applies to str')
    spec = ParamSpec(
        name=name,
        type=ptype,
        required=bool(raw.get('required', False)),
        pattern=re.compile(pattern) if pattern else None,
        choices=tuple(choices) if choices else None,
        min=raw.get('min'),
        max=raw.get('max'),
    )
    if 'default' in raw:
        spec = replace(spec, default=spec.coerce(raw['default']))
    else:
        _require(spec.required, f'{where}: needs a `default` or `required: true`')
    return spec


def _parse_agent(raw: Any) -> AgentSpec:
    _require(isinstance(raw, dict), 'each agent must be a mapping')
    agent_id = raw.get('id')
    _require(
        isinstance(agent_id, str) and ID_RE.fullmatch(agent_id) is not None,
        f'invalid agent id {agent_id!r}',
    )
    where = f'agent {agent_id!r}'
    version = str(raw.get('version', ''))
    _require(VERSION_RE.fullmatch(version) is not None, f'{where}: invalid version')
    runs_on = raw.get('runs_on')
    _require(runs_on in RUNS_ON, f'{where}: runs_on must be one of {RUNS_ON}')

    iface = raw.get('interface') or {}
    interface = iface.get('type')
    _require(interface in INTERFACE_TYPES, f'{where}: interface.type must be one of {INTERFACE_TYPES}')
    if runs_on == 'client':
        _require(
            interface in CLIENT_INTERFACES,
            f'{where}: an agent that runs on the client must be one of {CLIENT_INTERFACES}',
        )
    mcp_servers = raw.get('mcp_servers') or []
    _require(
        isinstance(mcp_servers, list) and all(isinstance(m, str) for m in mcp_servers),
        f'{where}: mcp_servers must be a list of catalog ids',
    )
    _require(
        not mcp_servers or interface in MODEL_INTERFACES,
        f'{where}: only {" and ".join(MODEL_INTERFACES)} agents can use mcp_servers',
    )

    install = raw.get('install') or {}
    install_type = install.get('type')
    _require(install_type in INSTALL_TYPES, f'{where}: install.type must be one of {INSTALL_TYPES}')
    # Nothing to install: agents built into the gateway, and http agents that call a service already running.
    nothing_to_install = interface in MODEL_INTERFACES or (interface == 'http' and bool(iface.get('url')))
    _require(
        (install_type == 'builtin') == nothing_to_install,
        f'{where}: install.type builtin goes with interface {" or ".join(MODEL_INTERFACES)} '
        'or an http agent with a url, and only with them',
    )
    package = raw.get('package') or {}
    package_file = package.get('file')
    sha256 = package.get('sha256')
    winget_id = install.get('winget_id')
    if install_type == 'winget':
        _require(
            isinstance(winget_id, str)
            and re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9.+_-]*', winget_id) is not None,
            f'{where}: winget install needs a valid install.winget_id',
        )
    elif install_type != 'builtin':
        _require(
            isinstance(package_file, str) and FILE_RE.fullmatch(package_file) is not None,
            f'{where}: package.file must be a plain file name',
        )
        _require(
            isinstance(sha256, str) and SHA_RE.fullmatch(sha256) is not None,
            f'{where}: package.sha256 must be 64 lowercase hex characters',
        )

    params_raw = raw.get('params') or {}
    _require(isinstance(params_raw, dict), f'{where}: params must be a mapping')
    params = {name: _parse_param(agent_id, name, spec) for name, spec in params_raw.items()}

    capabilities = raw.get('client_capabilities') or []
    _require(
        isinstance(capabilities, list) and all(isinstance(c, str) for c in capabilities),
        f'{where}: client_capabilities must be a list of names',
    )
    for name in capabilities:
        _require(name in CAPABILITIES, f'{where}: unknown client capability {name!r} (known: {sorted(CAPABILITIES)})')
    if capabilities:
        _require(
            runs_on == 'server' and interface in ASKING_INTERFACES,
            f'{where}: only server agents of type {ASKING_INTERFACES} can ask for client capabilities',
        )

    users = raw.get('allowed_users')
    if users is not None:
        _require(
            isinstance(users, list) and all(isinstance(u, str) and USER_RE.fullmatch(u) for u in users),
            f'{where}: allowed_users must be a list of user names',
        )

    command = iface.get('command') or []
    prompt_via = iface.get('prompt_via', 'stdin')
    model = str(iface.get('model', ''))
    if interface == 'mcp':
        _require(not params or all(spec.default is not None for spec in params.values()),
                 f'{where}: an MCP server is shared, so its parameters need defaults')  # fmt: skip
    provider = str(iface.get('provider', ''))
    thinking = str(iface.get('thinking', ''))
    if interface in MODEL_INTERFACES:
        _require(not command, f'{where}: a {interface} agent has no command')
        _require(not params, f'{where}: a {interface} agent takes no parameters')
    if interface == 'claude':
        model = model or DEFAULT_CLAUDE_MODEL
    if interface == 'pi':
        # These end up as pi command-line arguments, so they are held to a plain shape.
        _require(PI_NAME_RE.fullmatch(provider) is not None, f'{where}: a pi agent needs interface.provider')
        _require(PI_NAME_RE.fullmatch(model) is not None, f'{where}: a pi agent needs interface.model')
        _require(not thinking or thinking in PI_THINKING, f'{where}: interface.thinking must be one of {PI_THINKING}')
    http = _parse_http(where, iface, runs_on, set(params)) if interface == 'http' else {}
    if interface not in MODEL_INTERFACES and not (interface == 'http' and http.get('url')):
        _require(
            isinstance(command, list) and command and all(isinstance(a, str) for a in command),
            f'{where}: interface.command must be a non-empty list of strings (argv, not a shell line)',
        )
    allowed = set(params) | {'install_dir', 'python'}
    if interface == 'openai-http' or (interface == 'http' and command):
        allowed.add('port')
        _require(any('{port}' in arg for arg in command), f'{where}: a server command must take {{port}}')
    elif interface == 'cli':
        _require(prompt_via in ('stdin', 'arg'), f'{where}: prompt_via must be stdin or arg')
        if prompt_via == 'arg':
            allowed.add('prompt')
            # The prompt must be an argument of its own, never glued onto a flag.
            _require(
                command.count('{prompt}') == 1,
                f'{where}: prompt_via=arg needs exactly one argument that is just {{prompt}}',
            )
        _require(
            not any('{prompt}' in arg and arg != '{prompt}' for arg in command),
            f'{where}: {{prompt}} must be a whole argument',
        )
    for template in [*command, model]:
        for name in PLACEHOLDER_RE.findall(template):
            _require(name in allowed, f'{where}: unknown placeholder {{{name}}}')
    install_args = install.get('args') or []
    _require(
        isinstance(install_args, list) and all(isinstance(a, str) for a in install_args),
        f'{where}: install.args must be a list of strings',
    )
    for template in install_args:
        for name in PLACEHOLDER_RE.findall(template):
            _require(name == 'install_dir', f'{where}: install.args may only use {{install_dir}}')

    return AgentSpec(
        id=agent_id,
        version=version,
        description=str(raw.get('description', '')),
        runs_on=runs_on,
        install_type=install_type,
        interface=interface,
        command=tuple(command),
        package_file=package_file,
        sha256=sha256,
        signer=package.get('signer'),
        verify_file=install.get('verify_file'),
        install_args=tuple(install_args),
        winget_id=winget_id,
        prompt_via=prompt_via,
        timeout_sec=float(iface.get('timeout_sec', 120.0)),
        health_path=str(iface.get('health_path', '/health')),
        chat_path=str(iface.get('chat_path', '/v1/chat/completions')),
        model=model,
        provider=provider,
        thinking=thinking,
        system=str(iface.get('system', '')),
        startup_timeout_sec=float(iface.get('startup_timeout_sec', 30.0)),
        params=params,
        client_capabilities=tuple(capabilities),
        mcp_servers=tuple(mcp_servers),
        allowed_users=tuple(users) if users is not None else None,
        url=http.get('url', ''),
        request=http.get('request', {}),
        response_path=http.get('response_path', ''),
    )


def _template_names(value: Any) -> set[str]:
    """Placeholders used anywhere in a JSON-like template."""
    if isinstance(value, str):
        return set(PLACEHOLDER_RE.findall(value))
    if isinstance(value, dict):
        return set().union(*(_template_names(item) for item in value.values())) if value else set()
    if isinstance(value, list):
        return set().union(*(_template_names(item) for item in value)) if value else set()
    return set()


def _parse_http(where: str, iface: dict[str, Any], runs_on: str, params: set[str]) -> dict[str, Any]:
    """Checks an http agent's request template; returns url, request and response_path."""
    url = str(iface.get('url', ''))
    command = iface.get('command') or []
    _require(bool(url) != bool(command), f'{where}: an http agent needs exactly one of interface.url or interface.command')
    if url:
        _require(re.fullmatch(r'https?://[A-Za-z0-9.\-\[\]:]+', url) is not None,
                 f'{where}: interface.url must be scheme://host[:port] with no path')  # fmt: skip
        if runs_on == 'client':
            host = re.sub(r'^https?://', '', url).split(':')[0].strip('[]')
            _require(host in ('127.0.0.1', 'localhost', '::1'),
                     f'{where}: an http agent on the PC may only call a program on the PC itself')  # fmt: skip
    raw = iface.get('request') or {}
    _require(isinstance(raw, dict), f'{where}: interface.request must be a mapping')
    method = str(raw.get('method', 'POST')).upper()
    _require(method in HTTP_METHODS, f'{where}: request.method must be one of {HTTP_METHODS}')
    path = str(raw.get('path', '/'))
    _require(path.startswith('/') and not PLACEHOLDER_RE.search(path) and '..' not in path,
             f'{where}: request.path must be a fixed path starting with /')  # fmt: skip
    headers = raw.get('headers') or {}
    _require(isinstance(headers, dict) and all(isinstance(k, str) and isinstance(v, str) for k, v in headers.items()),
             f'{where}: request.headers must map names to strings')  # fmt: skip
    for value in headers.values():
        _require(not PLACEHOLDER_RE.search(value), f'{where}: request.headers take no {{placeholders}}; use ${{ENV}}')
    query = raw.get('query') or {}
    _require(isinstance(query, dict), f'{where}: request.query must be a mapping')
    body = raw.get('body')
    _require(method != 'GET' or body is None, f'{where}: a GET request has no body; use request.query')
    names = _template_names(query) | _template_names(body)
    unknown = names - params - {'prompt'}
    if unknown:
        raise CatalogError(f'{where}: unknown placeholder {{{min(unknown)}}} in the request template')
    _require('prompt' in names, f'{where}: the request template must use {{prompt}} somewhere')
    response = iface.get('response') or {}
    response_path = str(response.get('path', ''))
    _require(re.fullmatch(r'([A-Za-z0-9_-]+(\.[A-Za-z0-9_-]+)*)?', response_path) is not None,
             f'{where}: response.path must look like result.answer or choices.0.text')  # fmt: skip
    return {
        'url': url,
        'request': {'method': method, 'path': path, 'headers': headers, 'query': query, 'body': body},
        'response_path': response_path,
    }


def parse_catalog(raw: Any) -> Catalog:
    """Validates a parsed catalog document."""
    _require(isinstance(raw, dict), 'catalog must be a mapping')
    repo_base = raw.get('repo_base', '')
    agents_raw = raw.get('agents')
    _require(isinstance(agents_raw, list), 'catalog needs an `agents` list')
    agents: dict[str, AgentSpec] = {}
    raws: dict[str, dict[str, Any]] = {}
    for item in agents_raw:
        agent = _parse_agent(item)
        _require(agent.id not in agents, f'duplicate agent id {agent.id!r}')
        agents[agent.id] = agent
        raws[agent.id] = copy.deepcopy(item)
    for agent in agents.values():
        for server in agent.mcp_servers:
            _require(
                server in agents and agents[server].interface == 'mcp',
                f'agent {agent.id!r}: mcp_servers entry {server!r} is not an mcp entry of this catalog',
            )
    if any(agent.package_file for agent in agents.values()):
        _require(
            isinstance(repo_base, str)
            and repo_base.startswith(('https://', 'http://', 'file://'))
            and repo_base.endswith('/'),
            'repo_base must be an http(s):// or file:// URL ending in "/"',
        )
    return Catalog(repo_base=repo_base, agents=agents, raw=raws)


def load_catalog(path: str | Path) -> Catalog:
    """Reads and validates a catalog YAML file."""
    with open(path, encoding='utf-8') as handle:
        return parse_catalog(yaml.safe_load(handle))
