"""Download, verification and unpacking, without any A2A in the way."""

from __future__ import annotations

import dataclasses
import threading
import zipfile

import pytest

from fleet import installer
from fleet.installer import InstallError


def quiet(_: str) -> None:
    pass


def test_install_unpacks_a_verified_package(published):
    tool = published.catalog.get('echo-cli')
    target = installer.install(published.catalog, tool, published.work / 'node', quiet, threading.Event())
    assert (target / 'echo_cli.py').is_file()
    assert not list((published.work / 'node' / 'downloads').iterdir())


def test_tampered_package_is_not_installed(published):
    tool = published.catalog.get('echo-cli')
    with open(published.work / 'repo' / tool.package_file, 'ab') as handle:
        handle.write(b'tampered')
    with pytest.raises(InstallError, match='SHA-256 mismatch'):
        installer.install(published.catalog, tool, published.work / 'node', quiet, threading.Event())
    assert not installer.install_dir_for(published.work / 'node', tool).exists()
    assert not list((published.work / 'node' / 'downloads').iterdir())


def test_cancelled_install_leaves_nothing_behind(published):
    tool = published.catalog.get('echo-cli')
    cancel = threading.Event()
    cancel.set()
    with pytest.raises(installer.Cancelled):
        installer.install(published.catalog, tool, published.work / 'node', quiet, cancel)
    assert not installer.install_dir_for(published.work / 'node', tool).exists()


@pytest.mark.parametrize('name', ['../escape.txt', '/abs/escape.txt', 'a/../../escape.txt', 'C:/escape.txt'])
def test_archive_entries_cannot_leave_the_install_directory(tmp_path, name):
    archive = tmp_path / 'evil.zip'
    with zipfile.ZipFile(archive, 'w') as bundle:
        bundle.writestr(name, 'x')
    with pytest.raises(InstallError, match='unsafe path'):
        installer.extract_zip(archive, tmp_path / 'out')
    assert not (tmp_path / 'escape.txt').exists()


def test_signer_requirement_fails_closed_where_it_cannot_be_checked(published, monkeypatch):
    monkeypatch.setattr(installer.os, 'name', 'posix')
    tool = dataclasses.replace(published.catalog.get('echo-cli'), signer='Example Corp', verify_file='echo_cli.py')
    with pytest.raises(InstallError, match='Authenticode'):
        installer.install(published.catalog, tool, published.work / 'node', quiet, threading.Event())
    assert not installer.install_dir_for(published.work / 'node', tool).exists()


def test_windows_installer_command_lines(published, tmp_path):
    base = published.catalog.get('echo-cli')
    target = tmp_path / 'tools' / 'x' / '1.0'
    package = tmp_path / 'setup.exe'

    msi = dataclasses.replace(base, install_type='msi', install_args=('INSTALLDIR={install_dir}',))
    assert installer.installer_argv(msi, package, target) == [
        'msiexec', '/i', str(package), '/qn', '/norestart', f'INSTALLDIR={target}',
    ]  # fmt: skip
    inno = dataclasses.replace(base, install_type='inno')
    assert installer.installer_argv(inno, package, target) == [
        str(package), '/VERYSILENT', '/SUPPRESSMSGBOXES', '/NORESTART', '/SP-', f'/DIR={target}',
    ]  # fmt: skip
    nsis = dataclasses.replace(base, install_type='nsis')
    assert installer.installer_argv(nsis, package, target) == [str(package), '/S', f'/D={target}']
    with pytest.raises(InstallError, match='without spaces'):
        installer.installer_argv(nsis, package, tmp_path / 'Program Files' / 'x')
    winget = dataclasses.replace(base, install_type='winget', winget_id='Vendor.Tool')
    argv = installer.installer_argv(winget, None, target)
    assert argv[:6] == ['winget', 'install', '--id', 'Vendor.Tool', '--version', base.version]
    assert '--silent' in argv and '--exact' in argv


def test_installer_packages_are_refused_off_windows(published, monkeypatch):
    monkeypatch.setattr(installer.os, 'name', 'posix')
    tool = dataclasses.replace(published.catalog.get('echo-cli'), install_type='inno')
    with pytest.raises(InstallError, match='only runs on Windows'):
        installer.install(published.catalog, tool, published.work / 'node', quiet, threading.Event())
