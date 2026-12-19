"""Stand-in for a server-side .exe agent that works on files the caller attaches.

It speaks the stdio agent protocol; it never asks the PC for anything, so it
only ever sees what the user chose to send.
"""

import json
import sys

from collections import Counter
from pathlib import Path


def main() -> None:
    start = json.loads(sys.stdin.readline())
    out = lambda text: print(json.dumps({'type': 'output', 'text': text}), flush=True)  # noqa: E731
    if not start['files']:
        print(json.dumps({'type': 'error', 'message': 'attach at least one file'}), flush=True)
        return
    out(f'Request: {start["prompt"]}\n')
    for item in start['files']:
        data = Path(item['path']).read_bytes()
        if b'\x00' in data[:4096]:
            out(f'\n{item["name"]}: binary, {len(data)} bytes\n')
            continue
        text = data.decode('utf-8', 'replace')
        words = [word.strip('.,:;!?()"\'').lower() for word in text.split()]
        common = Counter(word for word in words if len(word) > 3).most_common(3)
        first = next((line.strip() for line in text.splitlines() if line.strip()), '')
        out(f'\n{item["name"]}: {len(text.splitlines())} lines, {len(words)} words\n')
        out(f'  first line: {first[:120]}\n')
        out(f'  frequent words: {", ".join(word for word, _ in common)}\n')
    print(json.dumps({'type': 'done'}), flush=True)


if __name__ == '__main__':
    main()
