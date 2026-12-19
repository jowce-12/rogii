"""Adapters that run an agent which knows nothing about A2A.

`invoke_cli` and `invoke_openai_http` are blocking generators of text chunks.
`StdioAgentSession` is a running process that can stop halfway to ask for
something and continue once it has the answer. Callers run all of them in
worker threads and forward what they produce as A2A events.
"""

from __future__ import annotations

import contextlib
import json
import queue
import subprocess
import threading

from collections.abc import Iterator
from pathlib import Path
from typing import Any

import httpx

from fleet.procs import group_options, tail, terminate


class AdapterError(RuntimeError):
    """The agent ran but did not produce a usable answer."""


def invoke_cli(
    argv: list[str], prompt: str, prompt_via: str, timeout: float
) -> Iterator[str]:
    """Runs a one-shot command-line agent and yields its standard output."""
    try:
        result = subprocess.run(
            argv,
            input=prompt if prompt_via == 'stdin' else None,
            stdin=None if prompt_via == 'stdin' else subprocess.DEVNULL,
            capture_output=True,
            text=True,
            encoding='utf-8',
            errors='replace',
            timeout=timeout,
            check=False,
        )
    except subprocess.TimeoutExpired:
        raise AdapterError(f'agent did not finish within {timeout:g}s') from None
    except OSError as exc:
        raise AdapterError(f'agent could not be started: {exc}') from exc
    if result.returncode != 0:
        detail = (result.stderr or '').strip()[-400:]
        raise AdapterError(f'agent exited with {result.returncode}: {detail}')
    yield result.stdout


def invoke_openai_http(
    base_url: str, chat_path: str, model: str, prompt: str, timeout: float
) -> Iterator[str]:
    """Calls an OpenAI-compatible chat endpoint and yields the reply as it streams."""
    body = {
        'model': model,
        'messages': [{'role': 'user', 'content': prompt}],
        'stream': True,
    }
    try:
        # Loopback traffic must never be routed through a system proxy.
        with (
            httpx.Client(trust_env=False, timeout=httpx.Timeout(timeout, connect=5.0)) as client,
            client.stream('POST', base_url + chat_path, json=body) as response,
        ):
            if response.status_code != 200:
                detail = response.read().decode('utf-8', 'replace')[:400]
                raise AdapterError(f'agent answered HTTP {response.status_code}: {detail}')
            if 'text/event-stream' not in response.headers.get('content-type', ''):
                # A server that ignores `stream` answers with one JSON document.
                payload = json.loads(response.read())
                yield payload['choices'][0]['message']['content']
                return
            for line in response.iter_lines():
                if not line.startswith('data:'):
                    continue
                data = line[5:].strip()
                if data == '[DONE]':
                    return
                choices = json.loads(data).get('choices') or [{}]
                delta = (choices[0].get('delta') or {}).get('content')
                if delta:
                    yield delta
    except httpx.HTTPError as exc:
        raise AdapterError(f'request to agent failed: {exc}') from exc
    except (KeyError, IndexError, TypeError, json.JSONDecodeError) as exc:
        raise AdapterError(f'agent sent an unexpected response: {exc!r}') from exc


class StdioAgentSession:
    """One run of a stdio agent: a process that talks JSON lines on stdin and stdout.

    Host to agent, one line each:
        {"type": "start", "prompt": "...", "params": {...}, "work_dir": "...",
         "files": [{"name": "...", "path": "...", "media_type": "..."}],
         "capabilities": ["list_dir", ...]}
        {"type": "capability_result", "id": "...", "ok": true, "result": {...}, "files": [...]}
        {"type": "capability_result", "id": "...", "ok": false, "error": "..."}

    Agent to host:
        {"type": "output", "text": "..."}       part of the reply, streamed to the caller
        {"type": "progress", "text": "..."}     a status line
        {"type": "capability_request", "id": "...", "capability": "...", "args": {...}}
        {"type": "error", "message": "..."}
        {"type": "done"}                        (exiting with code 0 also ends the run)

    Lines are JSON; the host writes them ASCII-only, and agents should too
    (json.dumps does by default), since a Windows pipe may not be UTF-8. A stdout
    line that is not a JSON object with a "type" counts as output, so a plain
    print still reaches the caller. Standard error goes to the log file.
    """

    def __init__(self, argv: list[str], cwd: Path, log_path: Path, idle_timeout: float) -> None:
        self._idle_timeout = idle_timeout
        self._log_path = log_path
        self._log = open(log_path, 'ab')  # noqa: SIM115 - closed in close()
        try:
            self._proc = subprocess.Popen(
                argv,
                cwd=cwd,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=self._log,
                **group_options(),
            )
        except OSError as exc:
            self._log.close()
            raise AdapterError(f'agent could not be started: {exc}') from exc
        self._lines: queue.Queue[str | None] = queue.Queue()
        threading.Thread(target=self._read, daemon=True).start()

    def _read(self) -> None:
        assert self._proc.stdout is not None
        try:
            for raw in self._proc.stdout:
                self._lines.put(raw.decode('utf-8', 'replace'))
        finally:
            self._lines.put(None)

    def send(self, message: dict[str, Any]) -> None:
        """Writes one JSON line to the agent."""
        assert self._proc.stdin is not None
        # ASCII-only JSON reads the same whatever encoding the agent's stdin uses (cp949, cp1252, ...).
        data = (json.dumps(message) + '\n').encode('ascii')
        try:
            self._proc.stdin.write(data)
            self._proc.stdin.flush()
        except (OSError, ValueError) as exc:
            raise AdapterError(f'agent stopped reading its input: {exc}') from exc

    def next_event(self) -> dict[str, Any]:
        """Blocks until the agent says something, and returns it as an event."""
        while True:
            try:
                line = self._lines.get(timeout=self._idle_timeout)
            except queue.Empty:
                raise AdapterError(f'agent sent nothing for {self._idle_timeout:g}s') from None
            if line is None:
                try:
                    code = self._proc.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    raise AdapterError('agent closed its output but did not exit') from None
                if code != 0:
                    raise AdapterError(f'agent exited with {code}: {tail(self._log_path)}')
                return {'type': 'done'}
            if not line.strip():
                continue
            try:
                event = json.loads(line)
            except ValueError:
                event = None
            if isinstance(event, dict) and isinstance(event.get('type'), str):
                return event
            return {'type': 'output', 'text': line}

    def close(self) -> None:
        """Stops the process if it is still running and releases its pipes."""
        terminate(self._proc)
        for stream in (self._proc.stdin, self._proc.stdout):
            if stream is not None:
                with contextlib.suppress(OSError):
                    stream.close()
        self._log.close()
