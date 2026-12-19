"""A scripted OpenAI-compatible chat server, standing in for a GLM endpoint in tests.

Each request takes the next scripted reply: text, or tool calls. Every request
body is kept, so a test can check what the agent sent (tools, tool results).
"""

from __future__ import annotations

import json
import threading

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any


def text(content: str) -> dict[str, Any]:
    """A scripted reply that is plain text."""
    return {'text': content}


def tools(*calls: tuple[str, dict[str, Any]]) -> dict[str, Any]:
    """A scripted reply that calls tools: (name, arguments) pairs."""
    return {'tool_calls': [{'name': name, 'arguments': arguments} for name, arguments in calls]}


class FakeOpenAI:
    """Serves /v1/chat/completions on a loopback port until `close()`."""

    def __init__(self, *replies: dict[str, Any]) -> None:
        self.replies = list(replies)
        self.requests: list[dict[str, Any]] = []
        owner = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *_: Any) -> None:
                pass

            def do_GET(self) -> None:
                self._json(200, {'data': [{'id': 'fake-glm', 'object': 'model'}]})

            def do_POST(self) -> None:
                body = json.loads(self.rfile.read(int(self.headers.get('Content-Length', 0))))
                owner.requests.append(body)
                if not owner.replies:
                    self._json(500, {'error': {'message': 'script exhausted'}})
                    return
                reply = owner.replies.pop(0)
                if body.get('stream'):
                    self._stream(reply, len(owner.requests))
                else:
                    self._json(200, self._whole(reply, len(owner.requests)))

            def _json(self, status: int, payload: dict[str, Any]) -> None:
                data = json.dumps(payload).encode()
                self.send_response(status)
                self.send_header('Content-Type', 'application/json')
                self.send_header('Content-Length', str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def _calls(self, reply: dict[str, Any], number: int) -> list[dict[str, Any]]:
                return [
                    {
                        'index': index,
                        'id': f'call_{number}_{index}',
                        'type': 'function',
                        'function': {'name': call['name'], 'arguments': json.dumps(call['arguments'])},
                    }
                    for index, call in enumerate(reply.get('tool_calls', []))
                ]

            def _whole(self, reply: dict[str, Any], number: int) -> dict[str, Any]:
                message: dict[str, Any] = {'role': 'assistant', 'content': reply.get('text')}
                if reply.get('tool_calls'):
                    message['tool_calls'] = self._calls(reply, number)
                return {
                    'id': f'chatcmpl-{number}',
                    'object': 'chat.completion',
                    'model': 'fake-glm',
                    'choices': [{'index': 0, 'message': message,
                                 'finish_reason': 'tool_calls' if reply.get('tool_calls') else 'stop'}],
                    'usage': {'prompt_tokens': 10, 'completion_tokens': 5, 'total_tokens': 15},
                }  # fmt: skip

            def _stream(self, reply: dict[str, Any], number: int) -> None:
                self.send_response(200)
                self.send_header('Content-Type', 'text/event-stream')
                self.send_header('Connection', 'close')
                self.end_headers()

                def chunk(delta: dict[str, Any], finish: str | None = None, **extra: Any) -> None:
                    payload = {
                        'id': f'chatcmpl-{number}',
                        'object': 'chat.completion.chunk',
                        'model': 'fake-glm',
                        'choices': [{'index': 0, 'delta': delta, 'finish_reason': finish}],
                        **extra,
                    }
                    self.wfile.write(f'data: {json.dumps(payload)}\n\n'.encode())
                    self.wfile.flush()

                chunk({'role': 'assistant'})
                if reply.get('text'):
                    for index, word in enumerate(reply['text'].split(' ')):
                        chunk({'content': word if index == 0 else ' ' + word})
                if reply.get('tool_calls'):
                    chunk({'tool_calls': self._calls(reply, number)})
                usage = {'prompt_tokens': 10, 'completion_tokens': 5, 'total_tokens': 15}
                chunk({}, 'tool_calls' if reply.get('tool_calls') else 'stop', usage=usage)
                self.wfile.write(b'data: [DONE]\n\n')
                self.close_connection = True

        self._server = ThreadingHTTPServer(('127.0.0.1', 0), Handler)
        self.base_url = f'http://127.0.0.1:{self._server.server_address[1]}/v1'
        threading.Thread(target=self._server.serve_forever, daemon=True).start()

    def close(self) -> None:
        """Stops serving."""
        self._server.shutdown()
        self._server.server_close()
