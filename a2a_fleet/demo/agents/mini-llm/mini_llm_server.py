"""Stand-in for a local LLM server: speaks just enough of the OpenAI chat API to be driven.

GET  /health               -> 200 once the "model" has loaded
POST /v1/chat/completions  -> a canned reply, streamed word by word when asked
"""

import argparse
import json
import time

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer


class Handler(BaseHTTPRequestHandler):
    model = 'mini-1'
    ready_at = 0.0

    def log_message(self, fmt: str, *args: object) -> None:
        print(f'{self.address_string()} {fmt % args}', flush=True)

    def _json(self, status: int, body: dict) -> None:
        payload = json.dumps(body).encode()
        self.send_response(status)
        self.send_header('Content-Type', 'application/json')
        self.send_header('Content-Length', str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def do_GET(self) -> None:
        if self.path != '/health':
            self._json(404, {'error': 'not found'})
        elif time.monotonic() < self.ready_at:
            self._json(503, {'status': 'loading model'})
        else:
            self._json(200, {'status': 'ok', 'model': self.model})

    def do_POST(self) -> None:
        if self.path != '/v1/chat/completions':
            self._json(404, {'error': 'not found'})
            return
        request = json.loads(self.rfile.read(int(self.headers.get('Content-Length', 0))))
        prompt = request['messages'][-1]['content']
        words = f'[{self.model}] You said: {prompt}'.split(' ')
        if not request.get('stream'):
            message = {'role': 'assistant', 'content': ' '.join(words)}
            self._json(200, {'model': self.model, 'choices': [{'index': 0, 'message': message}]})
            return
        self.send_response(200)
        self.send_header('Content-Type', 'text/event-stream')
        self.send_header('Connection', 'close')
        self.end_headers()
        for index, word in enumerate(words):
            delta = {'content': word if index == 0 else ' ' + word}
            chunk = {'model': self.model, 'choices': [{'index': 0, 'delta': delta}]}
            self.wfile.write(f'data: {json.dumps(chunk)}\n\n'.encode())
            self.wfile.flush()
            time.sleep(0.05)
        self.wfile.write(b'data: [DONE]\n\n')
        self.close_connection = True


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--port', type=int, required=True)
    parser.add_argument('--model', default='mini-1')
    parser.add_argument('--load-seconds', type=float, default=1.0)
    args = parser.parse_args()
    Handler.model = args.model
    Handler.ready_at = time.monotonic() + args.load_seconds
    print(f'mini-llm {args.model} listening on 127.0.0.1:{args.port}', flush=True)
    ThreadingHTTPServer(('127.0.0.1', args.port), Handler).serve_forever()


if __name__ == '__main__':
    main()
