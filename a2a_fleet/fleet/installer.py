"""Fetches a catalog package, verifies it, and installs it under the host's root.

Nothing is unpacked or executed before its SHA-256 matches the catalog. The zip
and single-file paths work on any OS. The msi / inno / nsis / winget paths and
Authenticode verification only run on Windows.
"""

from __future__ import annotations

import contextlib
import hashlib
import os
import shutil
import stat
import subprocess
import threading
import zipfile

from collections.abc import Callable
from pathlib import Path, PurePosixPath
from urllib.parse import urlparse
from urllib.request import url2pathname

import httpx

from fleet.catalog import AgentSpec, Catalog


Progress = Callable[[str], None]

MAX_PACKAGE_BYTES = 4 * 1024**3
CHUNK = 1024 * 1024
INSTALLER_TIMEOUT_SEC = 1800
# msiexec reports 3010 when the install succeeded and a reboot is pending.
OK_EXIT_CODES = {'msi': (0, 3010), 'inno': (0,), 'nsis': (0,), 'winget': (0,)}


class InstallError(RuntimeError):
    """The package could not be fetched, verified or installed."""


class Cancelled(InstallError):
    """The requesting task was cancelled while the install was running."""


def install_dir_for(root: Path, tool: AgentSpec) -> Path:
    """Where an agent version lives under the host's root."""
    return root / 'agents' / tool.id / tool.version


def fetch(
    catalog: Catalog,
    tool: AgentSpec,
    dest: Path,
    progress: Progress,
    cancel: threading.Event,
) -> Path:
    """Downloads the tool's package to `dest` and checks its SHA-256.

    The URL is always `repo_base` + the catalog's file name, so a request cannot
    point the host at any other host or path.
    """
    assert tool.package_file and tool.sha256
    url = catalog.repo_base + tool.package_file
    dest.parent.mkdir(parents=True, exist_ok=True)
    partial = dest.with_name(dest.name + '.part')
    digest = hashlib.sha256()
    received = 0
    last_report = 0

    def consume(chunks, total: int | None) -> None:
        nonlocal received, last_report
        with open(partial, 'wb') as out:
            for chunk in chunks:
                if cancel.is_set():
                    raise Cancelled('install cancelled during download')
                received += len(chunk)
                if received > MAX_PACKAGE_BYTES:
                    raise InstallError(f'package exceeds {MAX_PACKAGE_BYTES} bytes')
                digest.update(chunk)
                out.write(chunk)
                if received - last_report >= 16 * CHUNK:
                    last_report = received
                    of_total = f' / {total // CHUNK} MiB' if total else ''
                    progress(f'downloading {tool.package_file}: {received // CHUNK}{of_total} MiB')

    try:
        progress(f'downloading {tool.package_file}')
        if url.startswith('file://'):
            parsed = urlparse(url)
            # file://server/share/... names a UNC share; file:///C:/... a local path.
            host = f'//{parsed.netloc}' if parsed.netloc not in ('', 'localhost') else ''
            source = Path(url2pathname(host + parsed.path))
            try:
                with open(source, 'rb') as src:
                    consume(iter(lambda: src.read(CHUNK), b''), source.stat().st_size)
            except OSError as exc:
                raise InstallError(f'cannot read package: {exc}') from exc
        else:
            try:
                # Redirects stay off: one could lead outside the allowlisted repo.
                with httpx.stream(
                    'GET', url, follow_redirects=False, timeout=httpx.Timeout(30.0, read=120.0)
                ) as response:
                    if response.status_code != 200:
                        raise InstallError(
                            f'repository answered HTTP {response.status_code} for {tool.package_file}'
                        )
                    length = response.headers.get('content-length')
                    consume(response.iter_bytes(CHUNK), int(length) if length else None)
            except httpx.HTTPError as exc:
                raise InstallError(f'download failed: {exc}') from exc

        actual = digest.hexdigest()
        if actual != tool.sha256:
            raise InstallError(
                f'SHA-256 mismatch for {tool.package_file}: '
                f'catalog says {tool.sha256}, downloaded file is {actual}'
            )
        progress(f'verified sha256 {actual[:12]}… ({received} bytes)')
        os.replace(partial, dest)
        return dest
    finally:
        partial.unlink(missing_ok=True)


def extract_zip(archive: Path, dest: Path) -> None:
    """Unpacks `archive` into `dest`, refusing entries that would land outside it."""
    dest.mkdir(parents=True, exist_ok=True)
    root = dest.resolve()
    with zipfile.ZipFile(archive) as bundle:
        for info in bundle.infolist():
            name = info.filename.replace('\\', '/')
            parts = PurePosixPath(name).parts
            if (
                not parts
                or name.startswith('/')
                or '..' in parts
                or ':' in parts[0]
                or stat.S_ISLNK(info.external_attr >> 16)
            ):
                raise InstallError(f'unsafe path in archive: {info.filename!r}')
            target = (root / Path(*parts)).resolve()
            if root not in target.parents and target != root:
                raise InstallError(f'unsafe path in archive: {info.filename!r}')
            if info.is_dir():
                target.mkdir(parents=True, exist_ok=True)
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            with bundle.open(info) as src, open(target, 'wb') as out:
                shutil.copyfileobj(src, out)
            mode = (info.external_attr >> 16) & 0o777
            if mode and os.name != 'nt':
                target.chmod(mode)


def verify_authenticode(path: Path, expected_signer: str) -> None:
    """Requires a valid Authenticode signature whose subject contains `expected_signer`."""
    if os.name != 'nt':
        raise InstallError(
            f'catalog requires signer {expected_signer!r}, '
            'but Authenticode can only be checked on Windows'
        )
    # The path travels in an environment variable, so it is never parsed as script text.
    script = (
        '$s = Get-AuthenticodeSignature -LiteralPath $env:FLEET_VERIFY_PATH; '
        'Write-Output $s.Status; '
        'if ($s.SignerCertificate) { Write-Output $s.SignerCertificate.Subject }'
    )
    try:
        result = subprocess.run(
            ['powershell', '-NoProfile', '-NonInteractive', '-Command', script],
            env={**os.environ, 'FLEET_VERIFY_PATH': str(path)},
            capture_output=True,
            text=True,
            timeout=120,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise InstallError(f'signature check could not run: {exc}') from exc
    lines = [line.strip() for line in result.stdout.splitlines() if line.strip()]
    status = lines[0] if lines else 'Unknown'
    subject = ' '.join(lines[1:])
    if status != 'Valid':
        raise InstallError(f'{path.name}: Authenticode status is {status}, not Valid')
    if expected_signer.lower() not in subject.lower():
        raise InstallError(
            f'{path.name}: signed by {subject!r}, catalog expects {expected_signer!r}'
        )


def installer_argv(tool: AgentSpec, package: Path | None, target: Path) -> list[str]:
    """The unattended command line for a Windows installer package."""
    extra = [arg.replace('{install_dir}', str(target)) for arg in tool.install_args]
    if tool.install_type == 'winget':
        return [
            'winget', 'install', '--id', str(tool.winget_id), '--version', tool.version,
            '--exact', '--silent', '--disable-interactivity',
            '--accept-package-agreements', '--accept-source-agreements', *extra,
        ]  # fmt: skip
    assert package is not None
    if tool.install_type == 'msi':
        return ['msiexec', '/i', str(package), '/qn', '/norestart', *extra]
    if tool.install_type == 'inno':
        return [
            str(package), '/VERYSILENT', '/SUPPRESSMSGBOXES', '/NORESTART', '/SP-',
            f'/DIR={target}', *extra,
        ]  # fmt: skip
    if tool.install_type == 'nsis':
        if ' ' in str(target):
            # NSIS takes /D= unquoted and last; a quoted path would be misread.
            raise InstallError('NSIS installers need an install path without spaces')
        return [str(package), '/S', *extra, f'/D={target}']
    raise InstallError(f'no installer command for type {tool.install_type!r}')


def _run_installer(tool: AgentSpec, package: Path | None, target: Path, progress: Progress) -> None:
    if os.name != 'nt':
        raise InstallError(f'install type {tool.install_type!r} only runs on Windows')
    argv = installer_argv(tool, package, target)
    progress(f'running unattended {tool.install_type} installer')
    try:
        result = subprocess.run(
            argv, capture_output=True, text=True, errors='replace',
            timeout=INSTALLER_TIMEOUT_SEC, check=False,
        )  # fmt: skip
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise InstallError(f'installer could not run: {exc}') from exc
    if result.returncode not in OK_EXIT_CODES[tool.install_type]:
        tail = (result.stderr or result.stdout or '').strip()[-400:]
        raise InstallError(f'installer exited with {result.returncode}: {tail}')


def install(
    catalog: Catalog,
    tool: AgentSpec,
    root: Path,
    progress: Progress,
    cancel: threading.Event,
) -> Path:
    """Installs `tool` under `root` and returns its install directory."""
    target = install_dir_for(root, tool)
    if tool.install_type == 'winget':
        # winget resolves and hash-checks the package against its own source.
        _run_installer(tool, None, target, progress)
        return target

    assert tool.package_file
    package = fetch(catalog, tool, root / 'downloads' / tool.package_file, progress, cancel)
    try:
        if tool.install_type in ('zip', 'file'):
            # Build next to the final location and rename, so a half-written
            # tree is never mistaken for an installed tool.
            staging = target.with_name(target.name + '.staging')
            shutil.rmtree(staging, ignore_errors=True)
            try:
                if tool.install_type == 'zip':
                    progress('extracting')
                    extract_zip(package, staging)
                else:
                    staging.mkdir(parents=True)
                    shutil.copy2(package, staging / tool.package_file)
                if tool.signer:
                    signed = staging / (tool.verify_file or tool.package_file)
                    progress(f'checking signature of {signed.name}')
                    verify_authenticode(signed, tool.signer)
                else:
                    progress('signature check skipped: catalog names no signer')
                if cancel.is_set():
                    raise Cancelled('install cancelled')
                shutil.rmtree(target, ignore_errors=True)
                os.replace(staging, target)
            finally:
                shutil.rmtree(staging, ignore_errors=True)
        else:
            if tool.signer:
                progress(f'checking signature of {package.name}')
                verify_authenticode(package, tool.signer)
            else:
                progress('signature check skipped: catalog names no signer')
            _run_installer(tool, package, target, progress)
    finally:
        package.unlink(missing_ok=True)
    return target


def uninstall(tool: AgentSpec, root: Path) -> None:
    """Removes an agent that this host unpacked itself."""
    if tool.install_type not in ('zip', 'file'):
        raise InstallError(
            f'uninstall is not implemented for install type {tool.install_type!r}'
        )
    tools_root = (root / 'agents').resolve()
    target = install_dir_for(root, tool).resolve()
    if tools_root not in target.parents:
        raise InstallError('refusing to remove a path outside the tool root')
    shutil.rmtree(target, ignore_errors=True)
    with contextlib.suppress(OSError):
        target.parent.rmdir()  # drop the per-tool directory once its last version is gone
