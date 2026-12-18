"""Adapters that turn one prompt into text from a tool that knows nothing about A2A.

Each adapter is a blocking generator of text chunks; the node agent runs it in
a worker thread and forwards the chunks as A2A artifact updates.
"""

from __future__ import annotations

import json
import subprocess

from collections.abc import Iterator

import httpx


class AdapterError(RuntimeError):
    """The tool ran but did not produce a usable answer."""


def invoke_cli(
    argv: list[str], prompt: str, prompt_via: str, timeout: float
) -> Iterator[str]:
    """Runs a one-shot command-line tool and yields its standard output."""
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
        raise AdapterError(f'tool did not finish within {timeout:g}s') from None
    except OSError as exc:
        raise AdapterError(f'tool could not be started: {exc}') from exc
    if result.returncode != 0:
        tail = (result.stderr or '').strip()[-400:]
        raise AdapterError(f'tool exited with {result.returncode}: {tail}')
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
                raise AdapterError(f'tool answered HTTP {response.status_code}: {detail}')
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
        raise AdapterError(f'request to tool failed: {exc}') from exc
    except (KeyError, IndexError, TypeError, json.JSONDecodeError) as exc:
        raise AdapterError(f'tool sent an unexpected response: {exc!r}') from exc
