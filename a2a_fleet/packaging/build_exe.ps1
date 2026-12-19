# Builds dist\a2a-fleet-local.exe on Windows. Run from the a2a_fleet folder:
#   powershell -ExecutionPolicy Bypass -File packaging\build_exe.ps1
# Needs Python 3.11+ on PATH (py launcher or python).
$ErrorActionPreference = 'Stop'
Set-Location (Join-Path $PSScriptRoot '..')

$python = if (Get-Command py -ErrorAction SilentlyContinue) { 'py' } else { 'python' }
if (-not (Test-Path .build-venv)) { & $python -m venv .build-venv }
$venvPython = '.\.build-venv\Scripts\python.exe'

& $venvPython -m pip install --upgrade pip
& $venvPython -m pip install -r packaging\requirements-local.txt
& $venvPython -m PyInstaller --noconfirm --clean --distpath dist --workpath build packaging\a2a-fleet-local.spec

if (-not (Test-Path dist\local.yaml)) { Copy-Item packaging\local.example.yaml dist\local.yaml }
Write-Host ''
Write-Host 'Built dist\a2a-fleet-local.exe. Edit dist\local.yaml (gateway address, token file, shared folders), then double-click the .exe.'
