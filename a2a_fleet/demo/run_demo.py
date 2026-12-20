"""End-to-end demo on one machine: package repository, gateway, and one PC's local runtime.

    python demo/run_demo.py                 # everything that needs no model
    python demo/run_demo.py --with-claude   # also the claude agents (db-helper uses the gateway's MCP
                                            # server, notes-assistant the one on the PC); needs Claude
                                            # credentials for the gateway process
    python demo/run_demo.py --with-glm      # also db-helper-glm: GLM-5.3 through the pi agent;
                                            # needs pi on PATH and ZAI_API_KEY for the gateway process

Everything it creates lives under demo/_work/ and every process it starts is
stopped again when it finishes.
"""

from __future__ import annotations

import argparse
import hashlib
import secrets
import shutil
import subprocess
import sys
import time

from pathlib import Path

import httpx
import yaml


DEMO = Path(__file__).resolve().parent
PROJECT = DEMO.parent
WORK = DEMO / '_work'
REPO_PORT, GATEWAY_PORT, LOCAL_PORT = 8900, 8700, 8800

sys.path.insert(0, str(PROJECT))
from demo.publish import publish  # noqa: E402


def wait_for(url: str, timeout: float = 20.0) -> None:
    deadline = time.monotonic() + timeout
    while True:
        try:
            if httpx.get(url, timeout=1.0, trust_env=False).status_code < 500:
                return
        except httpx.HTTPError:
            pass
        if time.monotonic() > deadline:
            raise SystemExit(f'{url} did not come up within {timeout:g}s')
        time.sleep(0.2)


def client(*args: str, runtime: str | None = None, token_file: Path | None = None, expect_failure: bool = False) -> None:
    runtime = runtime or f'http://127.0.0.1:{LOCAL_PORT}'
    token_file = token_file or WORK / 'alice-pc' / 'local-token.txt'
    print(f'\n$ fleet.client {" ".join(args)}', flush=True)
    result = subprocess.run(
        [sys.executable, '-m', 'fleet.client', '--runtime', runtime, '--token-file', str(token_file), *args],
        cwd=PROJECT,
        stdin=subprocess.DEVNULL,
        check=False,
    )
    if (result.returncode != 0) != expect_failure:
        raise SystemExit(f'unexpected exit code {result.returncode} from: {" ".join(args)}')


def prepare() -> None:
    """Fresh work folder: users with tokens, the PC's shared folder, its local config."""
    shutil.rmtree(WORK, ignore_errors=True)
    WORK.mkdir()
    users = {}
    for name in ('alice', 'bob'):
        token = secrets.token_urlsafe(32)
        (WORK / f'{name}.token').write_text(token, encoding='utf-8')
        users[name] = {'token_sha256': hashlib.sha256(token.encode()).hexdigest()}
    (WORK / 'users.yaml').write_text(yaml.safe_dump({'users': users}), encoding='utf-8')

    home = WORK / 'alice-home'
    (home / 'Downloads').mkdir(parents=True)
    (home / 'SyncLogs').mkdir(parents=True)
    (home / 'Downloads' / 'big-installer.exe').write_bytes(b'\x00MZ' * 1_000_000)
    lines = ''.join(f'2026-12-19 10:{n // 60 % 60:02d}:{n % 60:02d} upload failed, retrying ({n})\n' for n in range(40_000))
    (home / 'SyncLogs' / 'sync.log').write_text(lines, encoding='utf-8')
    (WORK / 'report.txt').write_text(
        'Quarterly report\nRevenue grew in every region.\nRenewals drove revenue.\n', encoding='utf-8'
    )
    config = {
        'gateway': f'http://127.0.0.1:{GATEWAY_PORT}',
        'gateway_token_file': 'alice.token',
        'port': LOCAL_PORT,
        'allowed_paths': ['alice-home'],
        'capabilities': {'read_file': 'ask', 'screenshot': 'deny'},
    }
    (WORK / 'alice-local.yaml').write_text(yaml.safe_dump(config), encoding='utf-8')


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--with-claude', action='store_true',
                        help='also run db-helper and pc-assistant (needs `ant auth login` or ANTHROPIC_API_KEY)')  # fmt: skip
    parser.add_argument('--with-glm', action='store_true',
                        help='also run db-helper-glm through pi (needs pi on PATH and ZAI_API_KEY)')  # fmt: skip
    args = parser.parse_args()
    prepare()
    catalog = publish(WORK, f'http://127.0.0.1:{REPO_PORT}/')
    processes: list[subprocess.Popen[bytes]] = []

    def start(name: str, *args: str) -> None:
        log = open(WORK / f'{name}.log', 'wb')  # noqa: SIM115 - handed to the child process
        processes.append(subprocess.Popen([sys.executable, *args], cwd=PROJECT, stdout=log, stderr=subprocess.STDOUT))
        log.close()

    try:
        start('repo', '-m', 'http.server', str(REPO_PORT), '--bind', '127.0.0.1', '--directory', str(WORK / 'repo'))
        start('gateway', '-m', 'fleet.gateway', '--catalog', str(catalog), '--users', str(WORK / 'users.yaml'),
              '--root', str(WORK / 'gateway'), '--port', str(GATEWAY_PORT))  # fmt: skip
        wait_for(f'http://127.0.0.1:{REPO_PORT}/')
        wait_for(f'http://127.0.0.1:{GATEWAY_PORT}/agents')
        start('alice-pc', '-m', 'fleet.local_runtime', '--config', str(WORK / 'alice-local.yaml'),
              '--root', str(WORK / 'alice-pc'))  # fmt: skip
        wait_for(f'http://127.0.0.1:{LOCAL_PORT}/agents')

        print('\n=== the agents alice can use, wherever they run ===', flush=True)
        client('agents')
        print('\n=== a server agent looks at alice\'s PC; reading a file needs her yes ===', flush=True)
        client('ask', 'pc-doctor', 'Why is my disk full?', '--yes')
        client('ask', 'pc-doctor', 'Why is my disk full?', '--no')
        print('\n=== a server agent that only sees what alice attaches ===', flush=True)
        client('ask', 'doc-summarizer', 'Summarize this report', '--file', str(WORK / 'report.txt'))
        print('\n=== a shared LLM server on the gateway ===', flush=True)
        client('ask', 'mini-llm', 'hello from alice')
        print('\n=== an agent that runs on the PC itself, installed only with her yes ===', flush=True)
        client('ask', 'echo-cli', 'hello from this PC', '-p', 'upper=true', '--no', expect_failure=True)
        client('ask', 'echo-cli', 'hello from this PC', '-p', 'upper=true', '--yes')
        print('\n=== an agent on the PC that asks alice a question while it works ===', flush=True)
        client('ask', 'report-builder', 'Team A', '--file', str(WORK / 'report.txt'), '--yes', '--answer', 'week 51')
        print('\n=== an agent with its own HTTP API, called from the catalog\'s request template ===', flush=True)
        client('ask', 'faq-http', 'My VPN does not connect', '-p', 'lang=ko')
        question = "Summarize last week's incidents and tell me whether one explains my full disk."
        print('\n=== Claude with an MCP server on the gateway, and alice\'s files with her consent ===', flush=True)
        if args.with_claude:
            client('ask', 'db-helper', question, '--yes')
            client('ask', 'db-helper', 'Which of those was the most severe, and is it fixed?', '--continue', '--yes')
            client('ask', 'pc-assistant', 'What takes the most space in my shared folders?', '--yes')
            print('\n=== Claude with an MCP server on alice\'s PC: installed, and each call asked, with her yes ===',
                  flush=True)  # fmt: skip
            client('ask', 'notes-assistant', 'Note that the VPN certificate must be renewed on Friday.', '--yes')
            client('ask', 'notes-assistant', 'What did I note about the VPN?', '--continue', '--yes')
        else:
            print('(skipped: run with --with-claude once the gateway has Claude credentials)', flush=True)
        print('\n=== the same with GLM-5.3 through the pi agent ===', flush=True)
        if args.with_glm:
            client('ask', 'db-helper-glm', question, '--yes')
            client('ask', 'db-helper-glm', 'Which of those was the most severe, and is it fixed?', '--continue', '--yes')
        else:
            print('(skipped: run with --with-glm once pi is installed and ZAI_API_KEY is set)', flush=True)
        print('\n=== what must be refused ===', flush=True)
        client('ask', 'pc-doctor', 'disk?', runtime=f'http://127.0.0.1:{GATEWAY_PORT}',
               token_file=WORK / 'alice.token', expect_failure=True)  # fmt: skip
        client('ask', 'mini-llm', 'hi', runtime=f'http://127.0.0.1:{GATEWAY_PORT}',
               token_file=WORK / 'bob.token', expect_failure=True)  # fmt: skip
        print('\n=== audit log on alice\'s PC ===', flush=True)
        print((WORK / 'alice-pc' / 'audit.jsonl').read_text(encoding='utf-8'), end='')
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
