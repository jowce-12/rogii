"""Stand-in for an .exe agent that runs on the server but looks at the caller's PC.

It speaks the stdio agent protocol (JSON lines; see fleet/adapters.py): every
piece of PC information is a capability request that the caller's local
runtime answers, refuses, or puts to the person at the PC first.
"""

import json
import sys


def send(message: dict) -> None:
    sys.stdout.write(json.dumps(message) + '\n')
    sys.stdout.flush()


def receive() -> dict:
    line = sys.stdin.readline()
    if not line:
        raise SystemExit(0)
    return json.loads(line)


def ask(capability: str, **args) -> tuple[bool, object]:
    """Asks the caller's PC for something; returns (ok, result or error text)."""
    request_id = f'{capability}-{ask.counter}'
    ask.counter += 1
    send({'type': 'capability_request', 'id': request_id, 'capability': capability, 'args': args})
    reply = receive()
    if reply.get('type') != 'capability_result' or reply.get('id') != request_id:
        raise SystemExit(f'unexpected reply: {reply}')
    return (True, reply['result']) if reply.get('ok') else (False, reply.get('error'))


ask.counter = 1


def size(value: float) -> str:
    for unit in ('B', 'KB', 'MB', 'GB', 'TB'):
        if value < 1024 or unit == 'TB':
            return f'{value:.0f} {unit}' if unit == 'B' else f'{value:.1f} {unit}'
        value /= 1024
    return str(value)


def main() -> None:
    start = receive()
    say = lambda text: send({'type': 'output', 'text': text})  # noqa: E731
    send({'type': 'progress', 'text': 'looking at which folders this PC shares'})

    ok, info = ask('system_info')
    machine = f'{info["os"]} {info["release"]}' if ok else 'unknown system'
    ok, roots = ask('list_roots')
    if not ok or not roots['roots']:
        say(f'I cannot look at any folder on this PC ({roots if not ok else "none are shared"}).\n')
        send({'type': 'done'})
        return

    say(f'Request: {start["prompt"]}\nPC: {machine}\n')
    candidate = None
    for root in roots['roots']:
        send({'type': 'progress', 'text': f'measuring {root}'})
        ok, usage = ask('disk_usage', path=root)
        if ok:
            say(f'\nDisk holding {root}: {size(usage["used"])} used of {size(usage["total"])} '
                f'({usage["used"] / usage["total"]:.0%}), {size(usage["free"])} free\n')  # fmt: skip
        ok, listing = ask('list_dir', path=root, limit=5)
        if not ok:
            say(f'Could not list {root}: {listing}\n')
            continue
        say(f'Largest items in {root}:\n')
        entries = listing['entries']
        for entry in entries:
            say(f'  {size(entry["size"]):>10}  {entry["type"]:<4}  {entry["name"]}\n')
        # Look one level into the two biggest folders for the files behind the numbers.
        for folder in [entry for entry in entries if entry['type'] == 'dir'][:2]:
            ok, inner = ask('list_dir', path=folder['path'], limit=3)
            if ok:
                entries += inner['entries']
                say(f'  in {folder["name"]}: ' + ', '.join(
                    f'{item["name"]} ({size(item["size"])})' for item in inner['entries']) + '\n')  # fmt: skip
        for entry in entries:
            if candidate is None and entry['type'] == 'file' and entry['name'].endswith(('.log', '.txt')):
                candidate = entry['path']

    if candidate:
        send({'type': 'progress', 'text': f'checking what keeps writing to {candidate}'})
        ok, tail = ask('read_file', path=candidate, max_bytes=300, from_end=True)
        if ok:
            last = [line for line in tail['text'].splitlines() if line.strip()][-3:]
            say(f'\n{candidate} is {size(tail["size"])}; its last lines:\n')
            say(''.join(f'  | {line}\n' for line in last))
        else:
            say(f'\nI wanted to look inside {candidate} but could not: {tail}\n')
    send({'type': 'done'})


if __name__ == '__main__':
    main()
