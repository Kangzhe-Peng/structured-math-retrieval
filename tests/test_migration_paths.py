from __future__ import annotations

import json
from pathlib import Path

import pytest
from sqlalchemy.ext.asyncio import create_async_engine

from structured_math_retrieval.artifacts import sha256
from structured_math_retrieval.config import Settings
from structured_math_retrieval.db.engine import init_database
from structured_math_retrieval.migration import (
    EVIDENCE_FILES,
    import_evidence,
    resolve_destination,
    verify_entry,
)


@pytest.mark.parametrize("relative", ["books/example.pdf", "parsed-mineru/book/blocks.json", "parsed-mineru/book/../blocks.json"])
def test_destination_allows_resolved_paths_inside_data_root(tmp_path: Path, relative: str) -> None:
    root = tmp_path / "data"
    assert resolve_destination(root, root / relative) == (root / relative).resolve()


@pytest.mark.parametrize("relative", ["../outside.txt", "parsed-mineru/../../outside.txt", "nested/../../../outside.txt"])
def test_destination_rejects_parent_traversal(tmp_path: Path, relative: str) -> None:
    root = tmp_path / "data"
    with pytest.raises(ValueError, match="Destination path escapes its allowed root"):
        resolve_destination(root, root / relative)
    assert not root.exists()


def test_destination_rejects_absolute_path_outside_root(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="Destination path escapes its allowed root"):
        resolve_destination(tmp_path / "data", tmp_path / "outside.txt")


def test_destination_rejects_sibling_with_common_prefix(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="Destination path escapes its allowed root"):
        resolve_destination(tmp_path / "data", tmp_path / "data-other" / "file.json")


def _seal(root: Path, relatives: list[str]) -> dict:
    manifest = {"files": [{"path": name, "sha256": sha256(root / name)} for name in relatives]}
    (root / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    (root / "SEAL.sha256").write_text(sha256(root / "manifest.json") + "  manifest.json", encoding="ascii")
    return manifest


@pytest.mark.parametrize("traversal", [False, True], ids=["normal-copy", "source-valid-destination-escape"])
async def test_import_checks_destination_before_copying(tmp_path: Path, traversal: bool) -> None:
    source = tmp_path / "source"
    source.mkdir()
    source_db = source / "reconciled-development.db"
    engine = create_async_engine("sqlite+aiosqlite:///" + source_db.as_posix())
    try:
        await init_database(engine)
    finally:
        await engine.dispose()
    for name in EVIDENCE_FILES:
        (source / name).write_text("{}", encoding="utf-8")
    _seal(source, [source_db.name, *EVIDENCE_FILES])

    raw_root = tmp_path / "raw"
    raw_root.mkdir()
    artifacts_source = raw_root / "payload" / "data"
    artifacts_source.mkdir(parents=True)
    relative = "payload/data/parsed-mineru/../../escape.txt" if traversal else "payload/data/parsed-mineru/book/blocks.json"
    original = (raw_root / relative).resolve()
    original.parent.mkdir(parents=True, exist_ok=True)
    original.write_text("synthetic asset", encoding="utf-8")
    manifest = _seal(raw_root, [relative])
    verify_entry(raw_root, manifest, relative)  # Both paths pass the original source-only boundary check.
    settings = Settings(_env_file=None, data_dir=tmp_path / "destination" / "data", siliconflow_api_key="", llm_api_key="")

    if traversal:
        escaped_target = settings.data_dir.parent / "escape.txt"
        with pytest.raises(ValueError, match="Destination path escapes its allowed root"):
            await import_evidence(source, settings, artifacts_source=artifacts_source)
        assert not escaped_target.exists()
        assert not settings.app_db_path.exists()
    else:
        receipt = await import_evidence(source, settings, artifacts_source=artifacts_source)
        assert receipt["copied_private_assets"] == 1
        assert (settings.data_dir / "parsed-mineru/book/blocks.json").read_text(encoding="utf-8") == "synthetic asset"
        assert settings.app_db_path.is_file()
    assert original.read_text(encoding="utf-8") == "synthetic asset"
