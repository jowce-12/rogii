"""Test agent: asks the caller's PC for whatever the prompt lists, and prints every answer.

The prompt is JSON: [["capability", {args}], ...]. Each answer is printed as
one output line: {"capability": ..., "ok": ..., "result" | "error": ...}.
"""

import json
import sys


def main() -> None:
    start = json.loads(sys.stdin.readline())
    for number, (capability, args) in enumerate(json.loads(start['prompt'])):
        request = {'type': 'capability_request', 'id': f'r{number}', 'capability': capability, 'args': args}
        print(json.dumps(request), flush=True)
        reply = json.loads(sys.stdin.readline())
        assert reply['id'] == f'r{number}', reply
        answer = {'capability': capability, 'ok': reply['ok']}
        answer.update({'result': reply['result']} if reply['ok'] else {'error': reply['error']})
        answer['files'] = [item['name'] for item in reply.get('files', [])]
        print(json.dumps({'type': 'output', 'text': json.dumps(answer) + '\n'}), flush=True)
    print(json.dumps({'type': 'done'}), flush=True)


if __name__ == '__main__':
    main()
