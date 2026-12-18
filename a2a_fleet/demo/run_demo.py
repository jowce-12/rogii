"""End-to-end demo on one machine: a package repository, two node agents, and the central CLI.

    python demo/run_demo.py

Everything it creates lives under demo/_work/ and every process it starts is
stopped again when it finishes.
"""

from __future__ import annotations

import subprocess
import sys
import time

from pathlib import Path

import httpx
import yaml


DEMO = Path(__file__).resolve().parent
PROJECT = DEMO.parent
WORK = DEMO / '_work'
REPO_PORT = 8900
NODES = {'pc-01': 8801, 'pc-02': 8802}

sys.path.insert(0, str(PROJECT))
from demo.publish import publish  # noqa: E402


def wait_for(url: str, timeout: float = 20.0) -> None:
    deadline = time.monotonic() + timeout
    while True:
        try:
            if httpx.get(url, timeout=1.0, trust_env=False).status_code == 200:
                return
        except httpx.HTTPError:
            pass
        if time.monotonic() > deadline:
            raise SystemExit(f'{url} did not come up within {timeout:g}s')
        time.sleep(0.2)


def central(*args: str, expect_failure: bool = False) -> None:
    print(f'\n$ fleet.central {" ".join(args)}', flush=True)
    result = subprocess.run(
        [sys.executable, '-m', 'fleet.central', '--nodes', str(WORK / 'nodes.yaml'), *args],
        cwd=PROJECT,
        stdin=subprocess.DEVNULL,
        check=False,
    )
    if (result.returncode != 0) != expect_failure:
        raise SystemExit(f'unexpected exit code {result.returncode} from: {" ".join(args)}')


def main() -> None:
    WORK.mkdir(exist_ok=True)
    catalog = publish(WORK, f'http://127.0.0.1:{REPO_PORT}/')
    processes: list[subprocess.Popen[bytes]] = []
    try:
        processes.append(
            subprocess.Popen(
                [sys.executable, '-m', 'http.server', str(REPO_PORT), '--bind', '127.0.0.1',
                 '--directory', str(WORK / 'repo')],
                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            )  # fmt: skip
        )
        for name, port in NODES.items():
            log = open(WORK / f'{name}.log', 'wb')  # noqa: SIM115 - handed to the child process
            processes.append(
                subprocess.Popen(
                    [sys.executable, '-m', 'fleet.node_agent', '--catalog', str(catalog),
                     '--root', str(WORK / name), '--name', name, '--port', str(port)],
                    cwd=PROJECT, stdout=log, stderr=subprocess.STDOUT,
                )  # fmt: skip
            )
            log.close()
        wait_for(f'http://127.0.0.1:{REPO_PORT}/')
        for port in NODES.values():
            wait_for(f'http://127.0.0.1:{port}/.well-known/agent-card.json')
        (WORK / 'nodes.yaml').write_text(
            yaml.safe_dump(
                {
                    'nodes': {
                        name: {'url': f'http://127.0.0.1:{port}', 'token_file': f'{name}/token.txt'}
                        for name, port in NODES.items()
                    }
                }
            ),
            encoding='utf-8',
        )

        central('nodes')
        central('status')
        central('run', 'all', 'mini-llm', '-p', 'model=mini-7', '--yes')
        central('invoke', 'pc-01', 'mini-llm', 'which node am I talking to?')
        central('run', 'pc-02', 'echo-cli')
        central('invoke', 'pc-02', 'echo-cli', 'hello from the central agent', '-p', 'upper=true')
        central('status')
        print('\n--- requests a node must refuse ---', flush=True)
        central('install', 'pc-01', 'notepad', expect_failure=True)
        central('start', 'pc-01', 'mini-llm', '-p', 'model=x --port 1', expect_failure=True)
        central('invoke', 'pc-01', 'echo-cli', 'not installed here', expect_failure=True)
        print('\n--- cleanup ---', flush=True)
        central('stop', 'all', 'mini-llm')
        central('uninstall', 'all', 'mini-llm')
        central('status')
        print('\ndemo finished', flush=True)
    finally:
        for process in reversed(processes):
            process.terminate()
        for process in processes:
            try:
                process.wait(timeout=15)
            except subprocess.TimeoutExpired:
                process.kill()


if __name__ == '__main__':
    main()
