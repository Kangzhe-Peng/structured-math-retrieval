"""Allowlisted import from sealed evidence into a fresh retrieval-only database."""

from __future__ import annotations

import json
import os
import shutil
import sqlite3
import uuid
from contextlib import closing
from pathlib import Path
from typing import Any

from structured_math_retrieval.artifacts import json_write, now, readonly_db, sha256
from structured_math_retrieval.config import Settings
from structured_math_retrieval.db.engine import init_database
from structured_math_retrieval.db.schema import Base

EVIDENCE_FILES = (
    "benchmark.json",
    "corpus.json",
    "development-gold.jsonl",
    "historical-final-runs.jsonl",
    "historical-baseline-runs.jsonl",
    "historical-approved-gold.jsonl",
    "historical-baseline-recomputed.json",
    "normalization.json",
)


def verified_manifest(root: Path, expected_sha256: str | None = None) -> dict[str, Any]:
    manifest = root / "manifest.json"
    seal = root / "SEAL.sha256"
    if not manifest.is_file() or not seal.is_file():
        raise ValueError("Source must be a sealed evidence directory")
    digest = sha256(manifest)
    if digest != seal.read_text(encoding="ascii").split()[0] or (expected_sha256 and digest != expected_sha256):
        raise ValueError("Evidence manifest hash does not match its trusted receipt")
    return json.loads(manifest.read_text(encoding="utf-8"))


def verify_entry(root: Path, manifest: dict[str, Any], relative: str) -> None:
    path = (root / relative).resolve()
    if not path.is_relative_to(root.resolve()):
        raise ValueError("Evidence path escapes its source root")
    entries = {entry["path"]: entry for entry in manifest["files"]}
    if relative not in entries or not path.is_file() or sha256(path) != entries[relative]["sha256"]:
        raise ValueError(f"Evidence file failed checksum validation: {relative}")


def resolve_destination(root: Path, target: Path) -> Path:
    """Resolve a fully constructed destination without escaping the allowed root."""
    path = target.resolve()
    if not path.is_relative_to(root.resolve()):
        raise ValueError("Destination path escapes its allowed root")
    return path


def freeze_case_triggers(connection: sqlite3.Connection, dataset_ids: list[str]) -> None:
    if any(not value.isalnum() for value in dataset_ids):
        raise ValueError("Dataset IDs must be alphanumeric")
    if not dataset_ids:
        return
    ids = ",".join("'" + value + "'" for value in dataset_ids)
    for action, ref in [("INSERT", "NEW"), ("UPDATE", "OLD"), ("DELETE", "OLD")]:
        condition = f"{ref}.dataset_id IN ({ids})"
        if action == "UPDATE":
            condition += f" OR NEW.dataset_id IN ({ids})"
        connection.execute(
            f"CREATE TRIGGER IF NOT EXISTS smr_frozen_cases_{action.lower()} BEFORE {action} "
            f"ON retrieval_evaluation_cases WHEN {condition} BEGIN SELECT RAISE(ABORT,'benchmark gold is frozen'); END"
        )
    for action in ["UPDATE", "DELETE"]:
        connection.execute(
            f"CREATE TRIGGER IF NOT EXISTS smr_frozen_datasets_{action.lower()} BEFORE {action} "
            f"ON retrieval_evaluation_datasets WHEN OLD.id IN ({ids}) "
            "BEGIN SELECT RAISE(ABORT,'benchmark dataset is frozen'); END"
        )


async def import_evidence(
    source: Path, settings: Settings, *, artifacts_source: Path | None = None, expected_manifest: str | None = None
) -> dict[str, Any]:
    source = source.resolve()
    manifest = verified_manifest(source, expected_manifest)
    for name in ["reconciled-development.db", *EVIDENCE_FILES]:
        verify_entry(source, manifest, name)
    if settings.app_db_path.exists():
        raise FileExistsError("Refusing to replace an existing retrieval database")
    settings.ensure_directories()
    temporary = settings.data_dir / (".import-" + uuid.uuid4().hex + ".sqlite3")
    from sqlalchemy.ext.asyncio import create_async_engine

    engine = create_async_engine("sqlite+aiosqlite:///" + temporary.as_posix())
    try:
        await init_database(engine)
    finally:
        await engine.dispose()
    source_db = source / "reconciled-development.db"
    with closing(sqlite3.connect(temporary, uri=True)) as connection, connection:
        connection.row_factory = sqlite3.Row
        connection.execute("ATTACH DATABASE ? AS legacy", (source_db.as_uri() + "?mode=ro",))
        connection.execute("PRAGMA foreign_keys=OFF")
        source_orphan_sections = [
            dict(row)
            for row in connection.execute(
                "SELECT * FROM legacy.sections WHERE chapter_id NOT IN (SELECT id FROM legacy.chapters)"
            )
        ]
        tables = Base.metadata.sorted_tables
        counts = {}
        for table in tables:
            name = table.name
            columns = [column.name for column in table.columns]
            fields = ",".join('"' + column + '"' for column in columns)
            condition = ""
            if name == "sections":
                condition = " WHERE chapter_id IN (SELECT id FROM legacy.chapters)"
            elif name == "retrieval_evaluation_datasets":
                condition = " WHERE status!='invalidated'"
            elif name == "retrieval_evaluation_cases" or name == "retrieval_evaluation_runs":
                condition = (
                    " WHERE dataset_id IN (SELECT id FROM legacy.retrieval_evaluation_datasets WHERE "
                    "status!='invalidated')"
                )
            elif name == "retrieval_candidate_traces":
                condition = (
                    " WHERE run_id IN (SELECT id FROM legacy.retrieval_evaluation_runs WHERE dataset_id IN "
                    "(SELECT id FROM legacy.retrieval_evaluation_datasets WHERE status!='invalidated'))"
                )
            elif name == "textbook_object_events":
                condition = (
                    " WHERE retrieval_run_id IN (SELECT id FROM legacy.retrieval_evaluation_runs WHERE "
                    "dataset_id IN (SELECT id FROM legacy.retrieval_evaluation_datasets WHERE "
                    "status!='invalidated'))"
                )
            connection.execute(f'INSERT INTO "{name}" ({fields}) SELECT {fields} FROM legacy."{name}"' + condition)
            counts[name] = connection.execute(f'SELECT count(*) FROM "{name}"').fetchone()[0]
        connection.execute(
            "INSERT INTO document_blocks_fts(book_id,block_id,text) SELECT book_id,id,text FROM document_blocks"
        )
        for book in connection.execute("SELECT id,sha256 FROM books").fetchall():
            connection.execute(
                "UPDATE books SET original_pdf_path=?,parsed_dir_path=? WHERE id=?",
                (
                    str(resolve_destination(settings.data_dir, settings.books_dir / (book["sha256"] + ".pdf"))),
                    str(resolve_destination(settings.data_dir, settings.parsed_dir / book["id"])),
                    book["id"],
                ),
            )
        for row in connection.execute("SELECT id,book_id,artifact_dir FROM textbook_parse_manifests").fetchall():
            path = Path(row["artifact_dir"])
            parts = path.parts
            relative = (
                Path(*parts[parts.index("parsed-mineru") :])
                if "parsed-mineru" in parts
                else Path("parsed-mineru") / row["book_id"]
            )
            connection.execute(
                "UPDATE textbook_parse_manifests SET artifact_dir=? WHERE id=?",
                (str(resolve_destination(settings.data_dir, settings.data_dir / relative)), row["id"]),
            )
            connection.execute(
                "UPDATE books SET parsed_dir_path=? WHERE active_parse_manifest_id=?",
                (str(resolve_destination(settings.data_dir, settings.data_dir / relative)), row["id"]),
            )
        frozen = [
            row[0] for row in connection.execute("SELECT id FROM retrieval_evaluation_datasets WHERE status='frozen'")
        ]
        freeze_case_triggers(connection, frozen)
        connection.execute("PRAGMA user_version=1")
        connection.commit()
        if connection.execute("PRAGMA integrity_check").fetchone()[0] != "ok":
            raise ValueError("Imported database is corrupt")
        if connection.execute("PRAGMA foreign_key_check").fetchall():
            raise ValueError("Imported database has broken foreign keys")
    # Source textbooks/parsed output are optional private assets; no parser environment or model weights are copied.
    copied = []
    if artifacts_source is not None:
        artifacts_source = artifacts_source.resolve()
        raw_root = artifacts_source.parent.parent
        raw_manifest = verified_manifest(raw_root)
        with readonly_db(source_db) as legacy:
            for row in legacy.execute("SELECT sha256 FROM books"):
                relative = "payload/data/books/" + row["sha256"] + ".pdf"
                verify_entry(raw_root, raw_manifest, relative)
                target = resolve_destination(settings.data_dir, settings.books_dir / (row["sha256"] + ".pdf"))
                shutil.copyfile(raw_root / relative, target)
                copied.append("books/" + row["sha256"] + ".pdf")
        entries = [entry for entry in raw_manifest["files"] if entry["path"].startswith("payload/data/parsed-mineru/")]
        for entry in entries:
            relative = entry["path"]
            verify_entry(raw_root, raw_manifest, relative)
            target = resolve_destination(settings.data_dir, settings.data_dir / relative.removeprefix("payload/data/"))
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(raw_root / relative, target)
            copied.append(str(target.relative_to(settings.data_dir.resolve())).replace("\\", "/"))
    settings.evidence_dir.mkdir(parents=True, exist_ok=True)
    for name in EVIDENCE_FILES:
        target = resolve_destination(settings.data_dir, settings.evidence_dir / name)
        shutil.copyfile(source / name, target)
    with readonly_db(temporary) as connection:
        active = connection.execute("SELECT count(*) FROM textbook_objects WHERE status='active'").fetchone()[0]
        holdout = connection.execute(
            "SELECT count(*) FROM retrieval_evaluation_cases c JOIN retrieval_evaluation_datasets d ON "
            "d.id=c.dataset_id WHERE d.name LIKE 'textbook-v3.0-%' AND c.review_status='pending'"
        ).fetchone()[0]
    os.replace(temporary, settings.app_db_path)
    receipt = {
        "schema_version": "smr-evidence-import-1",
        "imported_at_utc": now(),
        "source_manifest_sha256": sha256(source / "manifest.json"),
        "source_database_sha256": sha256(source_db),
        "database_sha256": sha256(settings.app_db_path),
        "table_counts": counts,
        "active_math_objects": active,
        "pending_independent_cases": holdout,
        "independent_runs_created": 0,
        "database_schema": "retrieval-only-v1",
        "copied_private_assets": len(copied),
        "remote_api_calls": 0,
        "excluded_tables": [
            "study_sessions",
            "conversation_messages",
            "user_feedback",
            "codex_threads",
            "codex_turns",
            "tutor_evaluation_runs",
        ],
    }
    receipt["excluded_orphan_sections"] = len(source_orphan_sections)
    json_write(
        settings.evidence_dir / "source-orphan-sections.json",
        {
            "reason": (
                "Historical parent chapter is missing. These rows were already invisible to chapter-joined queries."
            ),
            "original_source_modified": False,
            "rows": source_orphan_sections,
        },
    )
    json_write(settings.evidence_dir / "import-receipt.json", receipt)
    json_write(
        settings.evidence_dir / "imported-files.json",
        {"files": {name: sha256(settings.evidence_dir / name) for name in EVIDENCE_FILES}},
    )
    return receipt
