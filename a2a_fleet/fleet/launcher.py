"""What a person starts on their PC: the local runtime, opened in the browser.

This is the entry point of the packaged a2a-fleet-local.exe (see packaging/),
and works the same unpackaged:

    python -m fleet.launcher [--config local.yaml] [--root DIR] [--no-browser]

If the runtime is already running it only opens the browser screens; otherwise
it starts the runtime and opens them once it is up. Starting it again therefore
never makes a second copy.

The packaged .exe also runs Python agents on the PC (the demo agents, which
catalogs launch as `{python} script.py`) with the interpreter inside it, so the
PC needs no Python of its own:  a2a-fleet-local --run-python script.py [args]

Defaults, when not given:
    config  local.yaml next to the .exe, else %APPDATA%\\a2a-fleet\\local.yaml
            (~/.config/a2a-fleet/local.yaml elsewhere)
    root    %LOCALAPPDATA%\\a2a-fleet (~/.local/share/a2a-fleet elsewhere)
"""

from __future__ import annotations

import argparse
import logging
import logging.handlers
import os
import runpy
import sys
import threading
import time
import webbrowser

from pathlib import Path

import httpx
import uvicorn

from fleet.local_runtime import LocalRuntime, load_config
from fleet.web_ui import APP_NAME


logger = logging.getLogger('fleet.launcher')


def _frozen() -> bool:
    return bool(getattr(sys, 'frozen', False))


def default_config() -> Path:
    """local.yaml beside the .exe (or the current folder), else the per-user config folder."""
    beside = (Path(sys.executable).parent if _frozen() else Path.cwd()) / 'local.yaml'
    if beside.is_file():
        return beside
    if os.name == 'nt':
        return Path(os.environ.get('APPDATA', Path.home())) / 'a2a-fleet' / 'local.yaml'
    return Path.home() / '.config' / 'a2a-fleet' / 'local.yaml'


def default_root() -> Path:
    """Where installed agents, the audit log, the local token and logs go."""
    if os.name == 'nt':
        return Path(os.environ.get('LOCALAPPDATA', Path.home())) / 'a2a-fleet'
    return Path.home() / '.local' / 'share' / 'a2a-fleet'


def fatal(message: str) -> None:
    """Reports a startup failure where the person can see it, then exits."""
    logger.error(message)
    if sys.stderr is not None:
        print(message, file=sys.stderr)
    if os.name == 'nt' and _frozen():
        import ctypes  # noqa: PLC0415

        ctypes.windll.user32.MessageBoxW(None, message, 'a2a-fleet-local', 0x10)  # MB_ICONERROR
    raise SystemExit(1)


def _setup_logging(root: Path) -> None:
    root.mkdir(parents=True, exist_ok=True)
    handlers: list[logging.Handler] = [
        logging.handlers.RotatingFileHandler(root / 'local-runtime.log', maxBytes=2_000_000, backupCount=2, encoding='utf-8')
    ]
    if sys.stderr is not None:  # a windowed .exe has no console
        handlers.append(logging.StreamHandler())
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(name)s %(message)s', handlers=handlers)
    for noisy in ('httpx', 'a2a', 'uvicorn.error', 'uvicorn.access'):
        logging.getLogger(noisy).setLevel(logging.WARNING)


def _running(base_url: str) -> bool:
    try:
        response = httpx.get(f'{base_url}/ui/health', timeout=1.0, trust_env=False)
        return response.status_code == 200 and response.json().get('app') == APP_NAME
    except (httpx.HTTPError, ValueError):
        return False


def _open_existing(base_url: str, root: Path) -> None:
    token_file = root / 'local-token.txt'
    try:
        token = token_file.read_text(encoding='utf-8').strip()
        response = httpx.post(
            f'{base_url}/ui/login-link', headers={'Authorization': f'Bearer {token}'}, timeout=5.0, trust_env=False
        )
        response.raise_for_status()
    except (OSError, httpx.HTTPError) as exc:
        fatal(f'The local runtime is already running at {base_url}, but it could not be opened: {exc}')
    webbrowser.open(response.json()['url'])


RUN_PYTHON = '--run-python'


def run_python(args: list[str]) -> None:
    """Runs a Python script as `python script.py args` would, with this program's interpreter."""
    script = Path(args[0]).resolve()
    sys.argv = [str(script), *args[1:]]
    sys.path.insert(0, str(script.parent))
    runpy.run_path(str(script), run_name='__main__')


def main(argv: list[str] | None = None) -> None:
    """Starts the local runtime, or opens the one already running."""
    given = sys.argv[1:] if argv is None else argv
    if len(given) >= 2 and given[0] == RUN_PYTHON:
        run_python(given[1:])
        return
    parser = argparse.ArgumentParser(prog='a2a-fleet-local', description=__doc__.splitlines()[0])
    parser.add_argument('--config', type=Path, help='local config (YAML)')
    parser.add_argument('--root', type=Path, help='folder for agents, audit log, token and logs')
    parser.add_argument('--no-browser', action='store_true', help='do not open the browser')
    args = parser.parse_args(argv)
    root = (args.root or default_root()).resolve()
    _setup_logging(root)

    config_path = args.config or default_config()
    if not config_path.is_file():
        fatal(f'No configuration at {config_path}. Ask your administrator for local.yaml and put it there.')
    try:
        config = load_config(config_path)
    except (SystemExit, ValueError, OSError) as exc:
        fatal(f'The configuration {config_path} cannot be used: {exc}')

    base_url = f'http://127.0.0.1:{config.port}'
    if _running(base_url):
        logger.info('already running at %s; opening the browser', base_url)
        if not args.no_browser:
            _open_existing(base_url, root)
        return

    runtime = LocalRuntime(config, root)
    # log_config=None: a windowed .exe has no stderr for uvicorn's default handlers.
    server = uvicorn.Server(
        uvicorn.Config(runtime.app(), host='127.0.0.1', port=config.port, log_config=None, log_level='warning')
    )
    runtime.shutdown_hook = lambda: setattr(server, 'should_exit', True)

    def open_when_up() -> None:
        deadline = time.monotonic() + 30
        while not server.started and time.monotonic() < deadline:
            time.sleep(0.1)
        if server.started:
            webbrowser.open(runtime.ui.login_url())

    if not args.no_browser:
        threading.Thread(target=open_when_up, daemon=True).start()
    logger.info('local runtime on %s, root %s', base_url, root)
    try:
        server.run()
    except SystemExit:
        if server.started:
            raise
    if not server.started:  # uvicorn exits this way when the port is taken
        fatal(f'The local runtime could not listen on {base_url}; is another program using port {config.port}?')


if __name__ == '__main__':
    main()
