"""The PC side of client capabilities: what an agent may learn about this PC, and the rules.

The rules live here, on the PC, and nowhere else: whatever a server-side agent
asks for, it gets only what this PC's policy allows, only inside the allowed
folders, and, for capabilities set to `ask`, only after the person at the PC
agrees.
"""

from __future__ import annotations

import os
import platform
import shutil
import subprocess
import tempfile
import time

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from fleet.protocol import CAPABILITIES, DEFAULT_MCP_POLICY, POLICIES


MAX_READ_BYTES = 1024 * 1024
MAX_LIST_ENTRIES = 200
SIZE_SCAN_FILES = 200_000
SIZE_SCAN_SECONDS = 10.0


class CapabilityDenied(Exception):
    """The request falls outside what this PC allows."""


class CapabilityError(Exception):
    """The request was allowed but could not be carried out."""


@dataclass(frozen=True)
class LocalFile:
    """A file a capability produced, sent back next to its JSON result."""

    name: str
    data: bytes
    media_type: str


@dataclass(frozen=True)
class LocalPolicy:
    """Per-capability rules, the folders agents may look into, and per-MCP-server rules."""

    rules: dict[str, str] = field(default_factory=dict)
    roots: tuple[Path, ...] = ()
    # Tool calls to MCP servers on this PC, by server id; unlisted servers get DEFAULT_MCP_POLICY.
    mcp_rules: dict[str, str] = field(default_factory=dict)

    @classmethod
    def from_config(cls, raw: dict[str, Any] | None) -> LocalPolicy:
        """Builds a policy from the `capabilities`, `allowed_paths` and `mcp_servers` of a local config."""
        raw = raw or {}
        rules = {name: spec.default_policy for name, spec in CAPABILITIES.items()}
        for name, rule in (raw.get('capabilities') or {}).items():
            if name not in CAPABILITIES:
                raise ValueError(f'unknown capability {name!r} in local config')
            if rule not in POLICIES:
                raise ValueError(f'capability {name!r}: policy must be one of {POLICIES}')
            rules[name] = rule
        roots = []
        for entry in raw.get('allowed_paths') or []:
            path = Path(entry).expanduser()
            if not path.is_absolute():
                raise ValueError(f'allowed path {entry!r} must be absolute')
            if not path.is_dir():
                raise ValueError(f'allowed path {entry!r} is not an existing folder')
            roots.append(path.resolve())
        mcp_rules = {}
        for server, rule in (raw.get('mcp_servers') or {}).items():
            if not isinstance(server, str) or not server:
                raise ValueError('mcp_servers in local config: keys must be MCP server ids')
            if rule not in POLICIES:
                raise ValueError(f'MCP server {server!r}: policy must be one of {POLICIES}')
            mcp_rules[server] = rule
        return cls(rules=rules, roots=tuple(roots), mcp_rules=mcp_rules)

    def decision(self, capability: str) -> str:
        """allow, ask or deny. Anything this PC does not know is denied."""
        return self.rules.get(capability, 'deny') if capability in CAPABILITIES else 'deny'

    def mcp_decision(self, server: str) -> str:
        """allow, ask or deny for a tool call to an MCP server on this PC."""
        return self.mcp_rules.get(server, DEFAULT_MCP_POLICY)

    def check_path(self, raw: Any) -> Path:
        """Resolves a requested path and refuses it unless it lies inside an allowed folder."""
        if not isinstance(raw, str) or not raw:
            raise CapabilityDenied('a path is required')
        path = Path(raw)
        if not path.is_absolute():
            raise CapabilityDenied(f'{raw!r} is not an absolute path')
        try:
            # Resolving first means `..` and symbolic links cannot step outside a root.
            resolved = path.resolve(strict=True)
        except OSError:
            raise CapabilityDenied(f'{raw!r} does not exist or is not inside an allowed folder') from None
        for root in self.roots:
            if resolved == root or root in resolved.parents:
                return resolved
        raise CapabilityDenied(f'{raw!r} is outside the folders this PC shares')


def run_capability(name: str, args: Any, policy: LocalPolicy) -> tuple[dict[str, Any], list[LocalFile]]:
    """Carries out one capability the policy has already allowed. Paths are still checked here."""
    if name not in CAPABILITIES:
        raise CapabilityDenied(f'unknown capability {name!r}')
    if not isinstance(args, dict):
        raise CapabilityError('arguments must be an object')
    if name == 'system_info':
        return _system_info(), []
    if name == 'list_roots':
        return {'roots': [str(root) for root in policy.roots]}, []
    if name == 'disk_usage':
        usage = shutil.disk_usage(policy.check_path(args.get('path')))
        return {'total': usage.total, 'used': usage.used, 'free': usage.free}, []
    if name == 'list_dir':
        return _list_dir(policy.check_path(args.get('path')), _int(args, 'limit', 20, 1, MAX_LIST_ENTRIES)), []
    if name == 'read_file':
        path = policy.check_path(args.get('path'))
        max_bytes = _int(args, 'max_bytes', 64 * 1024, 1, MAX_READ_BYTES)
        return _read_file(path, max_bytes, bool(args.get('from_end', False))), []
    if name == 'screenshot':
        return {'format': 'png'}, [LocalFile('screen.png', _screenshot(), 'image/png')]
    raise CapabilityError(f'{name} is not implemented')


def _int(args: dict[str, Any], key: str, default: int, low: int, high: int) -> int:
    value = args.get(key, default)
    if isinstance(value, float) and value.is_integer():
        value = int(value)
    if isinstance(value, bool) or not isinstance(value, int):
        raise CapabilityError(f'{key} must be an integer')
    return max(low, min(high, value))


def _system_info() -> dict[str, Any]:
    return {
        'os': platform.system(),
        'release': platform.release(),
        'version': platform.version(),
        'machine': platform.machine(),
        'cpu_count': os.cpu_count(),
        'hostname': platform.node(),
    }


def _tree_size(path: Path, budget: dict[str, float]) -> tuple[int, bool]:
    """Total size of a folder, without following links. Stops early when the budget runs out."""
    total = 0
    stack = [path]
    while stack:
        current = stack.pop()
        try:
            with os.scandir(current) as entries:
                for entry in entries:
                    budget['files'] -= 1
                    if budget['files'] < 0 or time.monotonic() > budget['deadline']:
                        return total, False
                    try:
                        if entry.is_dir(follow_symlinks=False):
                            stack.append(Path(entry.path))
                        elif entry.is_file(follow_symlinks=False):
                            total += entry.stat(follow_symlinks=False).st_size
                    except OSError:
                        continue
        except OSError:
            continue
    return total, True


def _list_dir(path: Path, limit: int) -> dict[str, Any]:
    if not path.is_dir():
        raise CapabilityError(f'{path} is not a folder')
    budget = {'files': SIZE_SCAN_FILES, 'deadline': time.monotonic() + SIZE_SCAN_SECONDS}
    complete = True
    entries = []
    with os.scandir(path) as listing:
        for entry in listing:
            try:
                if entry.is_symlink():
                    kind, size = 'link', 0
                elif entry.is_dir():
                    kind = 'dir'
                    size, done = _tree_size(Path(entry.path), budget)
                    complete = complete and done
                else:
                    kind, size = 'file', entry.stat().st_size
            except OSError:
                continue
            entries.append({'name': entry.name, 'path': entry.path, 'type': kind, 'size': size})
    entries.sort(key=lambda item: item['size'], reverse=True)
    return {
        'path': str(path),
        'entries': entries[:limit],
        'total_entries': len(entries),
        # False when folder sizes were cut short by the scan budget, so they are lower bounds.
        'sizes_complete': complete,
    }


def _read_file(path: Path, max_bytes: int, from_end: bool) -> dict[str, Any]:
    if not path.is_file():
        raise CapabilityError(f'{path} is not a file')
    size = path.stat().st_size
    with open(path, 'rb') as handle:
        if from_end and size > max_bytes:
            handle.seek(size - max_bytes)
        data = handle.read(max_bytes)
    if b'\x00' in data:
        raise CapabilityError(f'{path.name} looks like a binary file')
    return {
        'path': str(path),
        'size': size,
        'truncated': size > len(data),
        'from_end': from_end,
        'text': data.decode('utf-8', 'replace'),
    }


def _screenshot() -> bytes:
    """Captures the whole desktop. Has to run in the user's own session, not as a Windows service."""
    if os.name != 'nt':
        raise CapabilityError('screenshot is only implemented on Windows')
    script = (
        'Add-Type -AssemblyName System.Windows.Forms, System.Drawing; '
        '$b = [System.Windows.Forms.SystemInformation]::VirtualScreen; '
        '$bmp = New-Object System.Drawing.Bitmap $b.Width, $b.Height; '
        '$g = [System.Drawing.Graphics]::FromImage($bmp); '
        '$g.CopyFromScreen($b.Left, $b.Top, 0, 0, $bmp.Size); '
        '$bmp.Save($env:FLEET_SHOT_PATH, [System.Drawing.Imaging.ImageFormat]::Png)'
    )
    with tempfile.TemporaryDirectory() as tmp:
        target = Path(tmp) / 'screen.png'
        try:
            result = subprocess.run(
                ['powershell', '-NoProfile', '-NonInteractive', '-Command', script],
                env={**os.environ, 'FLEET_SHOT_PATH': str(target)},
                capture_output=True,
                text=True,
                timeout=30,
                check=False,
            )
        except (OSError, subprocess.TimeoutExpired) as exc:
            raise CapabilityError(f'screenshot failed: {exc}') from exc
        if result.returncode != 0 or not target.is_file():
            raise CapabilityError(f'screenshot failed: {(result.stderr or "").strip()[-300:]}')
        return target.read_bytes()
