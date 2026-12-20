"""What the gateway and a PC's local runtime agree on beyond plain A2A.

Client capabilities extension
-----------------------------
A server-side agent that needs information from the caller's PC pauses its
task in `input-required`. The status message carries one data part of media
type CAPABILITY_REQUEST:

    {"request_id": "...", "agent": "pc-doctor", "capability": "list_dir",
     "args": {"path": "C:\\\\Users\\\\me\\\\Downloads", "limit": 5}}

The local runtime decides on the PC itself whether to answer (its own policy,
folder scope and, where the policy says so, the user's consent), then replies
on the same task with a data part of media type CAPABILITY_RESULT:

    {"request_id": "...", "ok": true, "result": {...}}
    {"request_id": "...", "ok": false, "error": "declined by the user"}

plus raw parts for any file the capability produced (a screenshot, say).

An agent that may ask declares EXTENSION_URI in its card as a required
extension, so the gateway rejects calls that do not come through a runtime
able to answer. The request travels on the connection the PC opened, so the
PC never has to accept an incoming connection.

The same channel carries the tools of MCP servers that run on the PC, with
two more request names (not capabilities of the policy table):

    MCP_TOOLS  {"server": "pc-notes"}          -> {"tools": [...as the server lists them]}
    MCP_CALL   {"server": ..., "tool": ..., "arguments": {...}}
                                               -> {"result": CallToolResult as JSON}

The PC installs the server on first use (with the person's consent), and runs
each call by its own rule for that server (allow, ask or deny; ask by default).
"""

from __future__ import annotations

import hashlib
import re

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from a2a.helpers import new_data_part
from a2a.types import Part
from google.protobuf.json_format import MessageToDict


EXTENSION_URI = 'urn:a2a-fleet:client-capabilities:v1'

CAPABILITY_REQUEST = 'application/vnd.a2a-fleet.capability-request+json'
CAPABILITY_RESULT = 'application/vnd.a2a-fleet.capability-result+json'
# The local runtime asks the person at the PC with this; the answer is {"approve": true|false}.
CONSENT_REQUEST = 'application/vnd.a2a-fleet.consent-request+json'
CONSENT_ANSWER = 'application/vnd.a2a-fleet.consent-answer+json'
# Optional catalog parameters for a request: {"upper": true}.
PARAMS = 'application/vnd.a2a-fleet.params+json'

POLICIES = ('allow', 'ask', 'deny')

# Name of the MCP server that carries client capabilities to pi agents (fleet.pi_bridge).
PI_BRIDGE_SERVER = 'fleet-pc'

# Requests for MCP servers that run on the PC (see the module docstring).
MCP_TOOLS = 'mcp_tools'
MCP_CALL = 'mcp_call'
MCP_REQUESTS = (MCP_TOOLS, MCP_CALL)
DEFAULT_MCP_POLICY = 'ask'


@dataclass(frozen=True)
class CapabilitySpec:
    """A piece of local information an agent may ask a PC for."""

    name: str
    description: str
    properties: dict[str, Any]
    default_policy: str

    def input_schema(self) -> dict[str, Any]:
        """A strict JSON schema of the arguments, usable as a Claude tool schema."""
        return {
            'type': 'object',
            'properties': self.properties,
            'required': list(self.properties),
            'additionalProperties': False,
        }


_PATH = {'type': 'string', 'description': 'An absolute path inside one of the allowed folders.'}

CAPABILITIES: dict[str, CapabilitySpec] = {
    spec.name: spec
    for spec in (
        CapabilitySpec(
            'system_info',
            'Operating system, its version, machine type, CPU count and host name of the PC.',
            {},
            'allow',
        ),
        CapabilitySpec(
            'list_roots',
            'The folders on the PC that agents are allowed to look into.',
            {},
            'allow',
        ),
        CapabilitySpec(
            'disk_usage',
            'Total, used and free bytes of the disk that holds a path.',
            {'path': _PATH},
            'allow',
        ),
        CapabilitySpec(
            'list_dir',
            'Entries of a folder, largest first. A folder entry counts everything inside it.',
            {
                'path': _PATH,
                'limit': {'type': 'integer', 'description': 'How many entries to return, 1 to 200.'},
            },
            'allow',
        ),
        CapabilitySpec(
            'read_file',
            'Text of a file, at most max_bytes, read from the start or from the end.',
            {
                'path': _PATH,
                'max_bytes': {'type': 'integer', 'description': 'At most 1048576.'},
                'from_end': {'type': 'boolean', 'description': 'Read the last bytes instead of the first.'},
            },
            'ask',
        ),
        CapabilitySpec(
            'screenshot',
            'A PNG image of the whole screen. Windows only.',
            {},
            'ask',
        ),
    )
}


def mcp_tool_name(server: str, tool: str) -> str:
    """How an MCP tool is named to a model: server__tool, within the usual tool-name rules (64 characters)."""
    name = re.sub(r'[^A-Za-z0-9_-]', '_', f'{server}__{tool}')
    if len(name) > 64:
        name = name[:55] + '_' + hashlib.sha256(name.encode()).hexdigest()[:8]
    return name


def find_data(parts: Sequence[Part], media_type: str) -> dict[str, Any] | None:
    """The first data part of a media type, as a dict with whole numbers back as ints."""
    for part in parts:
        if part.HasField('data') and part.media_type == media_type:
            value = narrow(MessageToDict(part.data))
            return value if isinstance(value, dict) else None
    return None


def data_part(value: dict[str, Any], media_type: str) -> Part:
    """A data part tagged with one of this module's media types."""
    return new_data_part(value, media_type=media_type)


def narrow(value: Any) -> Any:
    """Undoes the wire format's habit of turning every integer into a float (8801 -> 8801.0)."""
    if isinstance(value, float) and value.is_integer():
        return int(value)
    if isinstance(value, dict):
        return {key: narrow(item) for key, item in value.items()}
    if isinstance(value, list):
        return [narrow(item) for item in value]
    return value
