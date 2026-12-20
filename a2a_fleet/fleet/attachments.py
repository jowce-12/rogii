"""Files attached to an A2A message, written to a folder for the agent that reads them."""

from __future__ import annotations

import re
import secrets

from pathlib import Path
from typing import Any

from a2a.types import Part


MAX_ATTACHMENT_BYTES = 50 * 1024 * 1024


class AttachmentError(ValueError):
    """The message's files cannot be taken."""


def _safe_name(name: str, index: int) -> str:
    base = re.sub(r'[^A-Za-z0-9._-]', '_', Path(name or '').name).lstrip('.')[:100]
    return base or f'file-{index}'


def has_files(parts: list[Part]) -> bool:
    """Whether a message carries files (inline or by URL)."""
    return any(part.HasField('raw') or part.HasField('url') for part in parts)


def save_files(parts: list[Part], dest: Path) -> list[dict[str, Any]]:
    """Writes the raw file parts of a message into `dest` and describes them for the agent."""
    files: list[dict[str, Any]] = []
    total = 0
    for index, part in enumerate(parts):
        if part.HasField('url'):
            raise AttachmentError('URLs are not fetched; attach the file itself')
        if not part.HasField('raw'):
            continue
        total += len(part.raw)
        if total > MAX_ATTACHMENT_BYTES:
            raise AttachmentError(f'attachments exceed {MAX_ATTACHMENT_BYTES} bytes')
        dest.mkdir(parents=True, exist_ok=True)
        name = _safe_name(part.filename, index)
        target = dest / name
        while target.exists():
            target = dest / f'{secrets.token_hex(2)}-{name}'
        target.write_bytes(part.raw)
        files.append(
            {'name': part.filename or name, 'path': str(target), 'media_type': part.media_type or 'application/octet-stream'}
        )
    return files
