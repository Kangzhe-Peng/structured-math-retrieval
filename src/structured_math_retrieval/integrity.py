"""Content-level corpus checks and independent-evaluation preregistration receipts."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from structured_math_retrieval.artifacts import fingerprint, json_write, now, readonly_db, source_fingerprint
from structured_math_retrieval.config import Settings


def verify_corpus(settings: Settings) -> dict[str, Any]:
    path = settings.evidence_dir / "corpus.json"
    if not path.is_file():
        return {"imported_corpus": False, "verified": True, "books": 0}
    corpus = json.loads(path.read_text(encoding="utf-8"))
    checks = []
    with readonly_db(settings.app_db_path) as connection:
        for book in corpus["books"]:
            objects = [
                dict(row)
                for row in connection.execute(
                    "SELECT * FROM textbook_objects WHERE book_id=? AND status='active' ORDER BY id", (book["book_id"],)
                )
            ]
            blocks = [
                dict(row)
                for row in connection.execute(
                    "SELECT * FROM document_blocks WHERE book_id=? ORDER BY id", (book["book_id"],)
                )
            ]
            embeddings = []
            for row in connection.execute(
                (
                    "SELECT id,chunk_id,text_hash,model,dimensions,index_version,vector FROM "
                    "document_embeddings WHERE book_id=? ORDER BY id"
                ),
                (book["book_id"],),
            ):
                item = dict(row)
                item["vector_sha256"] = hashlib.sha256(item.pop("vector")).hexdigest()
                embeddings.append(item)
            valid = (
                fingerprint(objects) == book["objects_sha256"]
                and fingerprint(blocks) == book["blocks_sha256"]
                and fingerprint(embeddings) == book["embeddings_sha256"]
            )
            if not valid:
                raise ValueError(
                    "Corpus differs from the imported frozen evidence; do not reuse its benchmark fingerprint"
                )
            checks.append(
                {
                    "book_id": book["book_id"],
                    "objects": len(objects),
                    "blocks": len(blocks),
                    "embeddings": len(embeddings),
                }
            )
    return {"imported_corpus": True, "verified": True, "corpus_id": corpus["corpus_id"], "books": checks}


def current_corpus_signature(settings: Settings) -> str:
    result = []
    with readonly_db(settings.app_db_path) as connection:
        books = [row[0] for row in connection.execute("SELECT id FROM books ORDER BY id")]
        for book_id in books:
            item = {"book_id": book_id}
            for table, condition in [("document_blocks", ""), ("textbook_objects", " AND status='active'")]:
                rows = [
                    dict(row)
                    for row in connection.execute(
                        f"SELECT * FROM {table} WHERE book_id=?" + condition + " ORDER BY id", (book_id,)
                    )
                ]
                item[table] = fingerprint(rows)
            vectors = []
            for row in connection.execute(
                "SELECT chunk_id,text_hash,model,dimensions,index_version,vector "
                "FROM document_embeddings WHERE book_id=? ORDER BY chunk_id",
                (book_id,),
            ):
                value = dict(row)
                value["vector_sha256"] = hashlib.sha256(value.pop("vector")).hexdigest()
                vectors.append(value)
            item["embeddings"] = fingerprint(vectors)
            result.append(item)
    return fingerprint(result)


def dataset_gold(settings: Settings, dataset_id: str) -> list[dict[str, Any]]:
    with readonly_db(settings.app_db_path) as connection:
        return [
            dict(row)
            for row in connection.execute(
                "SELECT * FROM retrieval_evaluation_cases WHERE dataset_id=? ORDER BY id", (dataset_id,)
            )
        ]


def protocol_path(settings: Settings, dataset_id: str) -> Path:
    if not dataset_id.isalnum():
        raise ValueError("Invalid dataset ID")
    return settings.evidence_dir / "dataset-freezes" / (dataset_id + ".json")


def register_independent_protocol(settings: Settings, dataset_id: str, profiles: list[str]) -> dict[str, Any]:
    path = protocol_path(settings, dataset_id)
    if path.exists():
        raise FileExistsError("An independent preregistration cannot be overwritten")
    rows = dataset_gold(settings, dataset_id)
    if not rows or any(row["review_status"] != "approved" or not (row["review_notes"] or "").strip() for row in rows):
        raise ValueError("Every independent gold case requires approval and a nonempty human review note")
    with readonly_db(settings.app_db_path) as connection:
        row = connection.execute(
            "SELECT split,status FROM retrieval_evaluation_datasets WHERE id=?", (dataset_id,)
        ).fetchone()
        runs = connection.execute(
            "SELECT count(*) FROM retrieval_evaluation_runs WHERE dataset_id=?", (dataset_id,)
        ).fetchone()[0]
    if row is None or row["split"] != "sealed" or row["status"] != "frozen" or runs:
        raise ValueError("Only a newly frozen, previously unrun independent dataset can be registered")
    corpus = verify_corpus(settings)
    receipt = {
        "schema_version": "smr-independent-protocol-1",
        "frozen_at_utc": now(),
        "dataset_id": dataset_id,
        "case_count": len(rows),
        "gold_sha256": fingerprint(rows),
        "actual_corpus_sha256": current_corpus_signature(settings),
        "code_sha256": source_fingerprint(),
        "config_sha256": fingerprint(settings.behavioral_dict()),
        "profiles": sorted(set(profiles)),
        "corpus_id": corpus.get("corpus_id"),
        "review_policy": "explicit human confirmation with per-case notes",
        "warning": "Inspecting results and tuning turns this batch into development data.",
    }
    json_write(path, receipt)
    return receipt


def verify_independent_protocol(settings: Settings, dataset_id: str, profile: str) -> dict[str, Any]:
    path = protocol_path(settings, dataset_id)
    if not path.is_file():
        raise ValueError("Independent evaluation requires a preregistered protocol from this project")
    receipt = json.loads(path.read_text(encoding="utf-8"))
    if profile not in receipt["profiles"]:
        raise ValueError("This profile was not preregistered")
    if receipt["gold_sha256"] != fingerprint(dataset_gold(settings, dataset_id)):
        raise ValueError("Independent gold changed after freezing")
    if receipt["code_sha256"] != source_fingerprint():
        raise ValueError("Code changed after independent preregistration")
    if receipt["config_sha256"] != fingerprint(settings.behavioral_dict()):
        raise ValueError("Behavioral configuration differs from independent preregistration")
    if receipt["actual_corpus_sha256"] != current_corpus_signature(settings):
        raise ValueError("Corpus changed after independent preregistration")
    return receipt
