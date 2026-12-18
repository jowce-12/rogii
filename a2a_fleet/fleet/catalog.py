"""Tool catalog: the node agent's allowlist of what may be installed and how it is launched.

The catalog is trusted, admin-authored content that lives on the node. A request
arriving over A2A can only name a tool id and fill declared parameters; it can
never supply a URL, a file path or a command line.
"""

from __future__ import annotations

import re

from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

import yaml


ID_RE = re.compile(r'^[a-z0-9][a-z0-9._-]{0,63}$')
VERSION_RE = re.compile(r'^[0-9A-Za-z][0-9A-Za-z._+-]{0,31}$')
FILE_RE = re.compile(r'^[A-Za-z0-9][A-Za-z0-9._+-]{0,127}$')
SHA_RE = re.compile(r'^[0-9a-f]{64}$')
PLACEHOLDER_RE = re.compile(r'\{([a-z_][a-z0-9_]*)\}')

INSTALL_TYPES = ('zip', 'file', 'msi', 'inno', 'nsis', 'winget')
INTERFACE_TYPES = ('cli', 'openai-http')
PARAM_TYPES = ('str', 'int', 'float', 'bool')

# Placeholders the node fills in itself. `python` is the interpreter running the
# node agent; it exists so the demo tools (plain scripts) run on any OS. A real
# Windows tool launches as `{install_dir}/tool.exe`.
BUILTINS = ('install_dir', 'port', 'python', 'prompt')

MAX_PROMPT_CHARS_AS_ARG = 8000  # Windows caps a command line at ~32k chars.


class CatalogError(ValueError):
    """The catalog file is malformed, or a request does not fit the catalog."""


@dataclass(frozen=True)
class ParamSpec:
    """One user-settable parameter of a tool, with the rule its value must pass."""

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
        bad = CatalogError(
            f'parameter {self.name!r}: expected {self.type}, got {value!r}'
        )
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
            if isinstance(value, int) or (
                isinstance(value, float) and value.is_integer()
            ):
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
class Tool:
    """One catalog entry: where the package comes from and how the tool is run."""

    id: str
    version: str
    description: str
    install_type: str
    interface: str
    command: tuple[str, ...]
    package_file: str | None = None
    sha256: str | None = None
    signer: str | None = None
    verify_file: str | None = None
    install_args: tuple[str, ...] = ()
    winget_id: str | None = None
    requires_approval: bool = False
    prompt_via: str = 'stdin'
    timeout_sec: float = 120.0
    health_path: str = '/health'
    chat_path: str = '/v1/chat/completions'
    model: str = ''
    startup_timeout_sec: float = 30.0
    params: dict[str, ParamSpec] = field(default_factory=dict)

    @property
    def is_server(self) -> bool:
        """Whether the tool is a long-running process that must be started."""
        return self.interface == 'openai-http'

    def resolve_params(self, given: dict[str, Any] | None) -> dict[str, Any]:
        """Checks request parameters against the specs and fills in defaults."""
        given = dict(given or {})
        unknown = sorted(set(given) - set(self.params))
        if unknown:
            raise CatalogError(
                f'tool {self.id!r} has no parameter {unknown[0]!r} '
                f'(declared: {sorted(self.params)})'
            )
        resolved: dict[str, Any] = {}
        for name, spec in self.params.items():
            if name in given:
                resolved[name] = spec.coerce(given[name])
            elif spec.required:
                raise CatalogError(f'tool {self.id!r} requires parameter {name!r}')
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
        """What a client is allowed to know about this tool."""
        return {
            'id': self.id,
            'version': self.version,
            'description': self.description,
            'interface': self.interface,
            'requires_approval': self.requires_approval,
            'params': {
                name: {
                    'type': spec.type,
                    'default': spec.default,
                    'required': spec.required,
                    **({'choices': list(spec.choices)} if spec.choices else {}),
                    **({'pattern': spec.pattern.pattern} if spec.pattern else {}),
                }
                for name, spec in self.params.items()
            },
        }


@dataclass(frozen=True)
class Catalog:
    """The set of tools a node may install, and the one place packages come from."""

    repo_base: str
    tools: dict[str, Tool]

    def get(self, tool_id: Any) -> Tool:
        """Returns the tool, or raises `CatalogError` for anything not in the catalog."""
        if not isinstance(tool_id, str) or tool_id not in self.tools:
            raise CatalogError(
                f'tool {tool_id!r} is not in the catalog (available: {sorted(self.tools)})'
            )
        return self.tools[tool_id]


def _substitute(template: str, values: dict[str, Any]) -> str:
    def replace(match: re.Match[str]) -> str:
        value = values[match.group(1)]
        if isinstance(value, bool):
            return 'true' if value else 'false'
        return str(value)

    return PLACEHOLDER_RE.sub(replace, template)


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise CatalogError(message)


def _parse_param(tool_id: str, name: str, raw: Any) -> ParamSpec:
    where = f'tool {tool_id!r} parameter {name!r}'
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
        _require(
            bool(pattern) or bool(choices),
            f'{where}: a str parameter needs `pattern` or `choices`',
        )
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


def _parse_tool(raw: Any) -> Tool:
    _require(isinstance(raw, dict), 'each tool must be a mapping')
    tool_id = raw.get('id')
    _require(
        isinstance(tool_id, str) and ID_RE.fullmatch(tool_id) is not None,
        f'invalid tool id {tool_id!r}',
    )
    where = f'tool {tool_id!r}'
    version = str(raw.get('version', ''))
    _require(VERSION_RE.fullmatch(version) is not None, f'{where}: invalid version')

    install = raw.get('install') or {}
    install_type = install.get('type')
    _require(
        install_type in INSTALL_TYPES,
        f'{where}: install.type must be one of {INSTALL_TYPES}',
    )
    package = raw.get('package') or {}
    package_file = package.get('file')
    sha256 = package.get('sha256')
    winget_id = install.get('winget_id')
    if install_type == 'winget':
        _require(
            isinstance(winget_id, str) and re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9.+_-]*', winget_id) is not None,
            f'{where}: winget install needs a valid install.winget_id',
        )
    else:
        _require(
            isinstance(package_file, str) and FILE_RE.fullmatch(package_file) is not None,
            f'{where}: package.file must be a plain file name',
        )
        _require(
            isinstance(sha256, str) and SHA_RE.fullmatch(sha256) is not None,
            f'{where}: package.sha256 must be 64 lowercase hex characters',
        )

    iface = raw.get('interface') or {}
    interface = iface.get('type')
    _require(
        interface in INTERFACE_TYPES,
        f'{where}: interface.type must be one of {INTERFACE_TYPES}',
    )
    command = iface.get('command')
    _require(
        isinstance(command, list) and command and all(isinstance(a, str) for a in command),
        f'{where}: interface.command must be a non-empty list of strings (argv, not a shell line)',
    )

    params_raw = raw.get('params') or {}
    _require(isinstance(params_raw, dict), f'{where}: params must be a mapping')
    params = {name: _parse_param(tool_id, name, spec) for name, spec in params_raw.items()}

    prompt_via = iface.get('prompt_via', 'stdin')
    model = str(iface.get('model', ''))
    allowed = set(params) | {'install_dir', 'python'}
    if interface == 'openai-http':
        allowed.add('port')
        _require(
            any('{port}' in arg for arg in command),
            f'{where}: an openai-http command must take {{port}}',
        )
    else:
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

    return Tool(
        id=tool_id,
        version=version,
        description=str(raw.get('description', '')),
        install_type=install_type,
        interface=interface,
        command=tuple(command),
        package_file=package_file,
        sha256=sha256,
        signer=package.get('signer'),
        verify_file=install.get('verify_file'),
        install_args=tuple(install_args),
        winget_id=winget_id,
        requires_approval=bool(raw.get('requires_approval', False)),
        prompt_via=prompt_via,
        timeout_sec=float(iface.get('timeout_sec', 120.0)),
        health_path=str(iface.get('health_path', '/health')),
        chat_path=str(iface.get('chat_path', '/v1/chat/completions')),
        model=model,
        startup_timeout_sec=float(iface.get('startup_timeout_sec', 30.0)),
        params=params,
    )


def parse_catalog(raw: Any) -> Catalog:
    """Validates a parsed catalog document."""
    _require(isinstance(raw, dict), 'catalog must be a mapping')
    repo_base = raw.get('repo_base')
    _require(
        isinstance(repo_base, str)
        and repo_base.startswith(('https://', 'http://', 'file://'))
        and repo_base.endswith('/'),
        'repo_base must be an http(s):// or file:// URL ending in "/"',
    )
    tools_raw = raw.get('tools')
    _require(isinstance(tools_raw, list) and bool(tools_raw), 'catalog needs a non-empty `tools` list')
    tools: dict[str, Tool] = {}
    for item in tools_raw:
        tool = _parse_tool(item)
        _require(tool.id not in tools, f'duplicate tool id {tool.id!r}')
        tools[tool.id] = tool
    return Catalog(repo_base=repo_base, tools=tools)


def load_catalog(path: str | Path) -> Catalog:
    """Reads and validates a catalog YAML file."""
    with open(path, encoding='utf-8') as handle:
        return parse_catalog(yaml.safe_load(handle))
