"""Starting and stopping child processes the same way on Windows and elsewhere."""

from __future__ import annotations

import os
import signal
import subprocess

from pathlib import Path
from typing import Any


def group_options() -> dict[str, Any]:
    """Popen options that put the child in its own process group, so it can be stopped as a tree."""
    if os.name == 'nt':
        return {'creationflags': subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.CREATE_NO_WINDOW}
    return {'start_new_session': True}


def terminate(proc: subprocess.Popen[Any]) -> None:
    """Stops a process together with any children it spawned."""
    if proc.poll() is not None:
        return
    if os.name == 'nt':
        subprocess.run(
            ['taskkill', '/PID', str(proc.pid), '/T', '/F'],
            capture_output=True,
            check=False,
        )
    else:
        try:
            os.killpg(proc.pid, signal.SIGTERM)
        except ProcessLookupError:
            return
    try:
        proc.wait(timeout=10)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait(timeout=5)


def tail(path: Path, limit: int = 600) -> str:
    """The end of a log file, for error messages."""
    try:
        return path.read_bytes()[-limit:].decode('utf-8', 'replace').strip()
    except OSError:
        return ''
