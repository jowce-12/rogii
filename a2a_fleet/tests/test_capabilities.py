"""The PC's own rules: what is shared, and how much of it."""

from __future__ import annotations

import os

import pytest

from fleet.capabilities import CapabilityDenied, CapabilityError, LocalPolicy, run_capability


@pytest.fixture
def policy(home):
    return LocalPolicy.from_config({'allowed_paths': [str(home)], 'capabilities': {'screenshot': 'deny'}})


def test_defaults_and_overrides(policy):
    assert policy.decision('list_dir') == 'allow'
    assert policy.decision('read_file') == 'ask'
    assert policy.decision('screenshot') == 'deny'
    assert policy.decision('format_disk') == 'deny'


@pytest.mark.parametrize(
    ('raw', 'message'),
    [
        ({'capabilities': {'format_disk': 'allow'}}, 'unknown capability'),
        ({'capabilities': {'read_file': 'sometimes'}}, 'must be one of'),
        ({'allowed_paths': ['relative/dir']}, 'absolute'),
        ({'allowed_paths': ['/no/such/folder']}, 'not an existing folder'),
    ],
)
def test_bad_local_config_is_rejected(raw, message):
    with pytest.raises(ValueError, match=message):
        LocalPolicy.from_config(raw)


def test_paths_must_stay_inside_the_shared_folders(policy, home):
    assert policy.check_path(str(home / 'logs' / 'sync.log')) == (home / 'logs' / 'sync.log').resolve()
    outside = [
        str(home.parent / 'secret.txt'),
        str(home / '..' / 'secret.txt'),
        'logs/sync.log',
        str(home / 'missing.txt'),
        '',
    ]
    for raw in outside:
        with pytest.raises(CapabilityDenied):
            policy.check_path(raw)


@pytest.mark.skipif(os.name == 'nt', reason='creating symlinks needs extra rights on Windows')
def test_a_link_cannot_lead_out_of_a_shared_folder(policy, home):
    (home / 'escape').symlink_to(home.parent / 'secret.txt')
    with pytest.raises(CapabilityDenied, match='outside'):
        policy.check_path(str(home / 'escape'))
    listing, _ = run_capability('list_dir', {'path': str(home), 'limit': 10}, policy)
    assert {entry['name']: entry['type'] for entry in listing['entries']}['escape'] == 'link'


def test_list_dir_counts_folder_contents_and_sorts_by_size(policy, home):
    listing, files = run_capability('list_dir', {'path': str(home), 'limit': 1}, policy)
    assert files == []
    assert listing['total_entries'] == 2 and listing['sizes_complete'] is True
    assert [(e['name'], e['type'], e['size']) for e in listing['entries']] == [('Downloads', 'dir', 300_000)]


def test_read_file_reads_the_start_or_the_end(policy, home):
    path = str(home / 'logs' / 'sync.log')
    head, _ = run_capability('read_file', {'path': path, 'max_bytes': 20, 'from_end': False}, policy)
    tail, _ = run_capability('read_file', {'path': path, 'max_bytes': 20, 'from_end': True}, policy)
    assert head['text'].startswith('sync retry 0\n') and head['truncated'] is True
    assert tail['text'].endswith('sync retry 4999\n')
    with pytest.raises(CapabilityError, match='binary'):
        run_capability('read_file', {'path': str(home / 'Downloads' / 'installer.bin'), 'max_bytes': 100}, policy)
    with pytest.raises(CapabilityError, match='integer'):
        run_capability('read_file', {'path': path, 'max_bytes': 'all'}, policy)


def test_list_roots_and_disk_usage(policy, home):
    roots, _ = run_capability('list_roots', {}, policy)
    assert roots == {'roots': [str(home.resolve())]}
    usage, _ = run_capability('disk_usage', {'path': str(home)}, policy)
    assert usage['total'] >= usage['used'] > 0


@pytest.mark.skipif(os.name == 'nt', reason='checks the non-Windows refusal')
def test_screenshot_is_refused_off_windows(policy):
    with pytest.raises(CapabilityError, match='only implemented on Windows'):
        run_capability('screenshot', {}, policy)
