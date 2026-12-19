#!/usr/bin/env bash
# Builds dist/a2a-fleet-local on Linux or macOS (the same spec as the Windows build).
# Run from the a2a_fleet folder:  bash packaging/build_exe.sh
set -euo pipefail
cd "$(dirname "$0")/.."
PYTHON=${PYTHON:-python3}
[ -d .build-venv ] || "$PYTHON" -m venv .build-venv
.build-venv/bin/python -m pip install --upgrade pip
.build-venv/bin/python -m pip install -r packaging/requirements-local.txt
.build-venv/bin/python -m PyInstaller --noconfirm --clean --distpath dist --workpath build packaging/a2a-fleet-local.spec
[ -f dist/local.yaml ] || cp packaging/local.example.yaml dist/local.yaml
echo "Built dist/a2a-fleet-local. Edit dist/local.yaml, then run it."
