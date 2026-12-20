"""Stand-in for an MCP server that runs on the user's PC (a local app's MCP server).

Server-side agents (notes-assistant) use its tools; every call goes through the
PC's local runtime, which applies the PC's rule for this server (ask by default)
and logs the call. The notes stay in a file on the PC, next to the installed
versions, so an update keeps them.
"""

import argparse
import json

from datetime import UTC, datetime
from pathlib import Path

from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError


MAX_NOTE = 2000

parser = argparse.ArgumentParser()
parser.add_argument('--data', required=True, type=Path, help='folder for the notes file')
DATA = parser.parse_args().data
NOTES = DATA / 'notes.json'

server = MCPServer('pc-notes', instructions="Notes kept on the user's own PC.")


def _load() -> list[dict]:
    return json.loads(NOTES.read_text(encoding='utf-8')) if NOTES.exists() else []


@server.tool()
def add_note(text: str) -> dict:
    """Saves a note on the user's PC and returns it with its number."""
    text = text.strip()
    if not text:
        raise ToolError('a note needs some text')
    if len(text) > MAX_NOTE:
        raise ToolError(f'a note holds at most {MAX_NOTE} characters')
    notes = _load()
    note = {'number': len(notes) + 1, 'time': datetime.now(UTC).isoformat(timespec='seconds'), 'text': text}
    DATA.mkdir(parents=True, exist_ok=True)
    NOTES.write_text(json.dumps([*notes, note], ensure_ascii=False, indent=1), encoding='utf-8')
    return note


@server.tool()
def list_notes(keyword: str = '') -> list[dict]:
    """The notes saved on the user's PC, oldest first, optionally only those containing a keyword."""
    keyword = keyword.lower()
    return [note for note in _load() if keyword in note['text'].lower()]


if __name__ == '__main__':
    server.run()
