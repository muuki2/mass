"""Small helpers for the files of a run."""

from __future__ import annotations

import json
import logging
import os
import uuid
from pathlib import Path
from typing import Any

__all__ = ["read_jsonl", "write_json"]

logger = logging.getLogger(__name__)


def write_json(path: str | os.PathLike[str], data: Any) -> None:
    """Write JSON to a file in one step.

    The function writes a temporary file in the same folder and then replaces
    the target. Thus a process that stops during the write leaves the old file
    or the new file, and not a part of a file.
    """
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_name(f".{target.name}.{uuid.uuid4().hex}.tmp")
    try:
        temporary.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
        os.replace(temporary, target)
    finally:
        temporary.unlink(missing_ok=True)


def read_jsonl(path: str | os.PathLike[str]) -> list[dict[str, Any]]:
    """Read the JSON objects of a JSONL file. A file that does not exist is empty.

    A process that stops during a write can leave a line that is not complete.
    The function ignores each line that is not a JSON object and logs a
    warning.
    """
    source = Path(path)
    if not source.is_file():
        return []
    rows: list[dict[str, Any]] = []
    with source.open(encoding="utf-8") as handle:
        for number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                logger.warning("%s:%d: ignored a line that is not complete", source, number)
                continue
            if isinstance(row, dict):
                rows.append(row)
    return rows
