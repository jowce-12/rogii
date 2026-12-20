"""Stand-in for an agent that already has its own HTTP API (here: a tiny FAQ service).

The catalog's `http` interface describes how to call it (method, path, a JSON
body template and where the answer is in the response), so the gateway needs
no adapter code for it. It is started by the gateway on a free port:
    POST /ask     {"question": "...", "lang": "en"}  ->  {"result": {"answer": "...", "source": "..."}}
    GET  /health  -> 200
"""

import argparse
import json

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer


FAQ = {
    'vpn': ('Restart the VPN client and sign in again; certificates renew at sign-in.', 'IT FAQ 12'),
    'printer': ('Add the printer from Settings > Printers with the name on its label.', 'IT FAQ 7'),
    'password': ('Change it at the self-service portal; it must have 12 characters.', 'IT FAQ 3'),
}
KO = {
    'vpn': 'VPN 클라이언트를 다시 시작하고 로그인하세요. 인증서는 로그인할 때 갱신됩니다.',
    'printer': '설정 > 프린터에서 라벨에 적힌 이름으로 프린터를 추가하세요.',
    'password': '셀프서비스 포털에서 바꾸세요. 12자 이상이어야 합니다.',
}


class Handler(BaseHTTPRequestHandler):
    def _reply(self, status: int, body: dict) -> None:
        data = json.dumps(body, ensure_ascii=False).encode('utf-8')
        self.send_response(status)
        self.send_header('Content-Type', 'application/json; charset=utf-8')
        self.send_header('Content-Length', str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self) -> None:
        self._reply(200, {'ok': True}) if self.path == '/health' else self._reply(404, {'error': 'not found'})

    def do_POST(self) -> None:
        if self.path != '/ask':
            self._reply(404, {'error': 'not found'})
            return
        try:
            body = json.loads(self.rfile.read(int(self.headers.get('Content-Length') or 0)))
            question = str(body['question']).lower()
        except (ValueError, KeyError, TypeError):
            self._reply(400, {'error': 'send {"question": "..."}'})
            return
        for topic, (answer, source) in FAQ.items():
            if topic in question:
                text = KO[topic] if body.get('lang') == 'ko' else answer
                self._reply(200, {'result': {'answer': f'{text} ({source})', 'source': source}})
                return
        self._reply(200, {'result': {'answer': 'No FAQ entry matches; please open a ticket.', 'source': None}})

    def log_message(self, *_args) -> None:
        pass


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--port', type=int, required=True)
    port = parser.parse_args().port
    ThreadingHTTPServer(('127.0.0.1', port), Handler).serve_forever()


if __name__ == '__main__':
    main()
