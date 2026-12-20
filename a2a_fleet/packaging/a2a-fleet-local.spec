# PyInstaller spec for a2a-fleet-local: the PC's local runtime with its browser screens, as one file.
#
#   pyinstaller --noconfirm --clean packaging/a2a-fleet-local.spec
#
# Build on the operating system you ship to: a Windows .exe has to be built on Windows.
# Set FLEET_EXE_CONSOLE=1 to keep a console window for debugging.

import os
from pathlib import Path

from PyInstaller.utils.hooks import collect_submodules

ROOT = Path(SPECPATH).parent
CONSOLE = os.environ.get('FLEET_EXE_CONSOLE') == '1'

# Imported lazily by name at run time, so the analysis cannot see them.
hidden = collect_submodules('uvicorn') + collect_submodules(
    'a2a',
    # Optional parts this runtime never uses, with dependencies that are not installed.
    filter=lambda name: not any(part in name for part in ('grpc', 'database', 'sql', 'otel', 'migrations', 'a2a_db_cli', 'cluster')),
)
# MCP: the client side for MCP servers on the PC, and the server side for Python MCP
# servers run on the bundled interpreter (--run-python), such as the demo's pc-notes.
hidden += collect_submodules('mcp', filter=lambda name: not name.startswith('mcp.cli'))
# What the demo's Python agents import that the runtime itself does not.
hidden += ['getpass', 'http.server', 'platform']

a = Analysis(
    [str(ROOT / 'fleet' / 'launcher.py')],
    pathex=[str(ROOT)],
    datas=[(str(ROOT / 'fleet' / 'ui'), 'fleet/ui')],
    hiddenimports=hidden,
    # Only the gateway needs the Claude client.
    excludes=['anthropic', 'tkinter', 'pytest'],
    noarchive=False,
)
pyz = PYZ(a.pure)
exe = EXE(
    pyz,
    a.scripts,
    a.binaries,
    a.datas,
    [],
    name='a2a-fleet-local',
    console=CONSOLE,
    upx=False,
    debug=False,
)
