"""Stand-in for an .exe agent that runs on the user's PC and asks them a question.

It speaks the stdio agent protocol (JSON lines; see docs/AGENT_GUIDE.md). Running
on the PC, it reads the PC itself (here: the machine name and the attached
files), and asks the person for what it cannot know: the period the report covers.
"""

import getpass
import json
import platform
import sys

from pathlib import Path


def send(message: dict) -> None:
    sys.stdout.write(json.dumps(message) + '\n')
    sys.stdout.flush()


def receive() -> dict:
    line = sys.stdin.readline()
    if not line:
        raise SystemExit(0)
    return json.loads(line)


def ask_person(question_id: str, text: str) -> str | None:
    """Puts a question to the person at the PC; None if they gave no answer."""
    send({'type': 'question', 'id': question_id, 'text': text})
    reply = receive()
    if reply.get('type') != 'answer' or reply.get('id') != question_id:
        raise SystemExit(f'unexpected reply: {reply}')
    return reply.get('text') or None


def main() -> None:
    start = receive()
    send({'type': 'progress', 'text': 'reading the attached files'})
    lines = []
    for item in start.get('files') or []:
        data = Path(item['path']).read_bytes()
        text = data.decode('utf-8', 'replace')
        lines.append(f'- {item["name"]}: {len(text.splitlines())} lines, {len(text.split())} words')

    period = ask_person('period', 'Which period does the report cover? (for example: this week)')
    period = period or 'this week (no answer given)'
    send({'type': 'output', 'text': f'# Status report: {start["prompt"]}\n\n'})
    send({'type': 'output', 'text': f'Period: {period}\n'})
    send({'type': 'output', 'text': f'Prepared on {platform.node() or "this PC"} by {getpass.getuser()}\n\n'})
    send({'type': 'output', 'text': 'Attachments:\n' + ('\n'.join(lines) if lines else '- none') + '\n'})
    send({'type': 'done'})


if __name__ == '__main__':
    main()
