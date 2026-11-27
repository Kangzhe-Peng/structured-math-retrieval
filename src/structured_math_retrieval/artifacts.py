"""Small deterministic receipts and non-overwriting output boundaries."""

from __future__ import annotations

import hashlib
import json
import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Any


def sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def fingerprint(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"), default=str).encode()
    ).hexdigest()


def json_write(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, default=str) + "\n", encoding="utf-8")


def jsonl_read(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8-sig").splitlines() if line.strip()]


def require_new_output(path: Path) -> None:
    if path.exists():
        raise FileExistsError(f"Output already exists: {path}")
    for parent in path.resolve().parents:
        if (parent / "manifest.json").is_file() and (parent / "SEAL.sha256").is_file():
            raise ValueError("Cannot write inside a sealed evidence tree")


@contextmanager
def readonly_db(path: Path) -> Iterator[sqlite3.Connection]:
    connection = sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA query_only=ON")
    try:
        yield connection
    finally:
        connection.close()


def source_fingerprint() -> str:
    root = Path(__file__).parent
    return fingerprint({str(p.relative_to(root)).replace("\\", "/"): sha256(p) for p in sorted(root.rglob("*.py"))})


def now() -> str:
    return datetime.now(UTC).isoformat()
