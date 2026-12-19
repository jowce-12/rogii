"""Packages the demo agents into a repository directory and writes the catalog for it.

This is the release step: the SHA-256 that a host later insists on is computed
here, from the exact bytes that are published.

    python demo/publish.py --out demo/_work --repo-base http://127.0.0.1:8900/
"""

from __future__ import annotations

import argparse
import hashlib
import zipfile

from pathlib import Path

import yaml


DEMO = Path(__file__).resolve().parent
FIXED_TIME = (2026, 1, 1, 0, 0, 0)  # constant timestamps keep the archive bytes reproducible


def build_zip(source: Path, archive: Path) -> str:
    """Zips an agent directory and returns the archive's SHA-256."""
    with zipfile.ZipFile(archive, 'w', zipfile.ZIP_DEFLATED) as bundle:
        for path in sorted(p for p in source.rglob('*') if p.is_file()):
            if '__pycache__' in path.parts:
                continue
            info = zipfile.ZipInfo(path.relative_to(source).as_posix(), FIXED_TIME)
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = 0o644 << 16
            bundle.writestr(info, path.read_bytes())
    return hashlib.sha256(archive.read_bytes()).hexdigest()


def publish(out: Path, repo_base: str) -> Path:
    """Builds `out/repo/*.zip` and `out/catalog.yaml`; returns the catalog path."""
    repo = out / 'repo'
    repo.mkdir(parents=True, exist_ok=True)
    catalog = yaml.safe_load((DEMO / 'catalog.src.yaml').read_text(encoding='utf-8'))
    catalog = {'repo_base': repo_base, **catalog}
    for agent in catalog['agents']:
        if 'package' not in agent:
            continue
        archive = repo / agent['package']['file']
        agent['package']['sha256'] = build_zip(DEMO / 'agents' / agent['id'], archive)
        print(f'published {archive.name}  sha256={agent["package"]["sha256"][:16]}…')
    path = out / 'catalog.yaml'
    path.write_text(yaml.safe_dump(catalog, sort_keys=False), encoding='utf-8')
    return path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--out', type=Path, default=DEMO / '_work')
    parser.add_argument('--repo-base', default='http://127.0.0.1:8900/')
    args = parser.parse_args()
    print(f'catalog written to {publish(args.out, args.repo_base)}')


if __name__ == '__main__':
    main()
