"""Standalone command line: corpus, ingestion, indexes, search and auditable evaluation."""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from contextlib import closing
from pathlib import Path
from typing import Any

from structured_math_retrieval.artifacts import json_write, readonly_db, require_new_output
from structured_math_retrieval.config import load_settings


def parser() -> argparse.ArgumentParser:
    root = argparse.ArgumentParser(
        prog="smr", description="Structured mathematical retrieval and reproducible evaluation"
    )
    root.add_argument("--version", action="version", version="structured-math-retrieval 0.1.0")
    root.add_argument("--config", type=Path, help="YAML settings; CLI overrides environment and dotenv")
    root.add_argument("--data-dir", type=Path)
    root.add_argument("--online", action="store_true", help="Explicitly permit configured remote model APIs")
    root.add_argument("--selector", choices=["off", "recorded", "live"])
    commands = root.add_subparsers(dest="command", required=True)
    commands.add_parser("init", help="Initialize the retrieval-only database")
    commands.add_parser("config", help="Print validated settings with credentials excluded")
    commands.add_parser("status", help="Show corpus counts and dataset readiness without exposing pending questions")
    migrate = commands.add_parser(
        "import-evidence", help="Import only allowlisted retrieval tables from sealed evidence"
    )
    migrate.add_argument("--source", type=Path, required=True)
    migrate.add_argument("--source-artifacts", type=Path)
    migrate.add_argument("--expected-manifest", help="Trusted source manifest SHA-256 from the freeze receipt")
    ingest = commands.add_parser("ingest", help="Import a PDF or an existing MinerU output directory")
    ingest.add_argument("--title", required=True)
    inputs = ingest.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--pdf", type=Path)
    inputs.add_argument("--parsed-dir", type=Path)
    ingest.add_argument("--parser", choices=["mineru", "pymupdf"])
    ingest.add_argument("--force", action="store_true")
    obj = commands.add_parser("object", help="Inspect source blocks of an object directly, without running retrieval")
    obj.add_argument("--id", required=True)
    obj.add_argument("--output", type=Path)
    objects = commands.add_parser("objects", help="List active mathematical objects for evidence review")
    objects.add_argument("--book", required=True)
    objects.add_argument("--limit", type=int, default=20)
    index = commands.add_parser("index", help="Rebuild lexical/object assets, optionally the embedding index")
    index.add_argument("--book", required=True)
    index.add_argument("--embedding", action="store_true")
    search = commands.add_parser("search", help="Return ranked objects with textbook evidence and diagnostics")
    search.add_argument("--book", required=True)
    search.add_argument("--query", required=True)
    search.add_argument("--profile", choices=["v3", "semantic_only", "ai_fts", "default", "lexical"])
    search.add_argument("--output", type=Path)
    for name in ["replay", "ablate"]:
        replay = commands.add_parser(
            name,
            help="Offline 54-case migration equivalence"
            if name == "replay"
            else "Offline controlled development ablations",
        )
        replay.add_argument("--output", type=Path, required=True)
    evaluate = commands.add_parser("evaluate", help="Evaluate an approved dataset, enforcing independent-set gates")
    evaluate.add_argument("--dataset", required=True)
    evaluate.add_argument("--output", type=Path, required=True)
    evaluate.add_argument("--profile", choices=["v3", "semantic_only", "ai_fts", "default", "lexical"])
    prewarm = commands.add_parser("prewarm", help="Explicitly prewarm approved v3 queries; cost is reported separately")
    prewarm.add_argument("--dataset", required=True)
    prewarm.add_argument("--output", type=Path, required=True)
    prewarm.add_argument("--max-queries", type=int, default=200)
    datasets = commands.add_parser(
        "datasets", help="List datasets, explicitly review gold, or freeze an approved independent set"
    )
    datasetcmd = datasets.add_subparsers(dest="dataset_command", required=True)
    datasetcmd.add_parser("list")
    author = datasetcmd.add_parser("import", help="Import a manually authored JSON/YAML dataset as pending gold")
    author.add_argument("--file", type=Path, required=True)
    author.add_argument("--name", required=True)
    author.add_argument("--split", choices=["development", "sealed"], default="development")
    show = datasetcmd.add_parser("show")
    show.add_argument("--dataset", required=True)
    show.add_argument("--output", type=Path, required=True)
    review = datasetcmd.add_parser("review")
    review.add_argument("--case", required=True)
    review.add_argument("--status", choices=["approved", "rejected", "pending"], required=True)
    review.add_argument("--note", required=True)
    review.add_argument("--human-confirmed", action="store_true", required=True)
    freeze = datasetcmd.add_parser("freeze")
    freeze.add_argument("--dataset", required=True)
    freeze.add_argument(
        "--profiles", nargs="+", choices=["v3", "semantic_only", "ai_fts", "default", "lexical"], default=["v3"]
    )
    verify = commands.add_parser("verify", help="Verify imported gold hashes and the retrieval-only table boundary")
    verify.add_argument("--strict", action="store_true")
    report = commands.add_parser("report", help="Render a concise Markdown report from a result JSON")
    report.add_argument("--input", type=Path, required=True)
    report.add_argument("--output", type=Path, required=True)
    return root


def orm_dict(row: Any) -> dict[str, Any]:
    return {column.name: getattr(row, column.name) for column in row.__table__.columns}


async def dispatch(args: argparse.Namespace) -> Any:
    result: Any
    overrides = {}
    if args.data_dir is not None:
        overrides["data_dir"] = args.data_dir.resolve()
    if args.online:
        overrides["network_mode"] = "online"
    if args.selector is not None:
        overrides["selector_mode"] = args.selector
    if getattr(args, "parser", None):
        overrides["textbook_parser_backend"] = args.parser
    settings = load_settings(args.config, overrides=overrides)
    if args.command == "config":
        return settings.public_dict()
    if args.command == "import-evidence":
        from structured_math_retrieval.migration import import_evidence

        return await import_evidence(
            args.source, settings, artifacts_source=args.source_artifacts, expected_manifest=args.expected_manifest
        )
    if args.command in {"replay", "ablate"}:
        from structured_math_retrieval.benchmark import run_replay

        return await run_replay(settings, args.output.resolve(), ablations=args.command == "ablate")
    if args.command == "evaluate":
        from structured_math_retrieval.benchmark import run_evaluation

        result = await run_evaluation(settings, args.dataset, args.output.resolve(), profile=args.profile)
        return {
            k: v for k, v in result.items() if k not in {"case_metrics", "case_diagnostics", "case_payloads", "slices"}
        }
    if args.command == "report":
        require_new_output(args.output)
        report = json.loads(args.input.read_text(encoding="utf-8-sig"))
        metrics = report.get("pipeline") or {"result": report.get("overall", {})}
        lines = ["# Retrieval Results", "", "| Arm | Top-1 | Top-2 | Context Precision |", "|---|---:|---:|---:|"]
        for name, values in metrics.items():
            lines.append(
                f"| {name} | {values.get('top1_gold_accuracy', 0):.2%} | "
                f"{values.get('top2_gold_accuracy', 0):.2%} | "
                f"{values.get('context_precision', 0):.2%} |"
            )
        lines += ["", "Stored-score replay is not fresh API evidence or an online latency measurement.", ""]
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text("\n".join(lines), encoding="utf-8")
        return {"output": str(args.output)}
    if args.command not in {"init", "ingest"} and not settings.app_db_path.is_file():
        raise ValueError(
            "No retrieval database: use smr init for a new corpus or smr import-evidence for frozen assets"
        )
    from structured_math_retrieval.runtime import RetrievalRuntime, context_payload

    async with RetrievalRuntime(settings) as runtime:
        if args.command == "init":
            return {"database": str(settings.app_db_path), "schema": "retrieval-only-v1"}
        if args.command == "ingest":
            if args.pdf:
                result = await runtime.books.import_pdf(title=args.title, pdf_path=args.pdf, force=args.force)
            else:
                result = await runtime.books.import_parsed_directory(
                    title=args.title, parsed_dir=args.parsed_dir, force=args.force
                )
            return result.model_dump(mode="json")
        if args.command == "objects":
            if args.limit < 1 or args.limit > 500:
                raise ValueError("--limit must be between 1 and 500")
            return [orm_dict(value) for value in (await runtime.objects.list_for_book(args.book))[: args.limit]]
        if args.command == "object":
            obj = await runtime.objects.get(args.id)
            if obj is None:
                raise ValueError("Object not found")
            blocks = await runtime.blocks.get_many(obj.source_block_ids)
            result = {"object": orm_dict(obj), "source_blocks": [block.model_dump(mode="json") for block in blocks]}
            if args.output:
                require_new_output(args.output)
                json_write(args.output, result)
            return result
        if args.command == "index":
            if args.embedding:
                if settings.network_mode != "online" or not settings.has_siliconflow_api_key:
                    raise ValueError("Embedding rebuild requires --online and SILICONFLOW_API_KEY")
                blocks = await runtime.blocks.list_for_book(args.book)
                return {
                    "book_id": args.book,
                    "embedding_rows": await runtime.embeddings.index_book(book_id=args.book, blocks=blocks),
                }
            result = await runtime.books.rebuild_retrieval_assets(args.book)
            return result.model_dump(mode="json")
        if args.command == "search":
            result = context_payload(await runtime.search(book_id=args.book, query=args.query, profile=args.profile))
            if args.output:
                require_new_output(args.output)
                json_write(args.output, result)
            return result
        if args.command == "prewarm":
            if settings.network_mode != "online":
                raise ValueError("Prewarm requires explicit --online permission")
            dataset, cases = await runtime.validate_dataset(args.dataset, "v3")
            if args.max_queries < 1 or len(cases) * 3 > args.max_queries:
                raise ValueError("Worst-case query count exceeds --max-queries; adjust the explicit budget")
            require_new_output(args.output)
            grouped: dict[str, list[dict[str, object]]] = {}
            for case in cases:
                grouped.setdefault(case.book_id, []).append(
                    {
                        "user_message": case.user_message,
                        "chapter_id": case.chapter_id,
                        "focus_ref": case.focus_ref,
                        "source_requirement": case.source_requirement,
                    }
                )
            books = [
                await runtime.search_service.prewarm_v3_queries(book_id=book, cases=values)
                for book, values in grouped.items()
            ]
            result = {
                "phase": "explicit_prewarm",
                "dataset_id": dataset.id,
                "case_count": len(cases),
                "books": books,
                "warning": "These costs are outside the timed warm evaluation and must be reported separately.",
            }
            json_write(args.output, result)
            return result
        if args.command == "datasets":
            if args.dataset_command == "list":
                return [orm_dict(row) for row in await runtime.evaluations.list_datasets()]
            if args.dataset_command == "import":
                import yaml

                from structured_math_retrieval.dataset_authoring import import_authored_dataset

                payload = yaml.safe_load(args.file.read_text(encoding="utf-8-sig"))
                return await import_authored_dataset(runtime, payload, name=args.name, split=args.split)
            if args.dataset_command == "show":
                row = await runtime.dataset(args.dataset)
                require_new_output(args.output)
                data = [orm_dict(case) for case in await runtime.evaluations.list_cases(row.id)]
                json_write(args.output, {"dataset": orm_dict(row), "cases": data})
                return {"cases": len(data), "output": str(args.output)}
            if args.dataset_command == "review":
                if not args.note.strip():
                    raise ValueError("A real human review note is required")
                row = await runtime.evaluations.update_case(
                    args.case, {"review_status": args.status, "review_notes": args.note}
                )
                if row is None:
                    raise ValueError("Case not found")
                return {"id": row.id, "review_status": row.review_status}
            row = await runtime.dataset(args.dataset)
            cases = await runtime.evaluations.list_cases(row.id)
            if any(not (case.review_notes or "").strip() for case in cases):
                raise ValueError("Every independent case needs a nonempty human review note")
            from structured_math_retrieval.integrity import protocol_path, verify_corpus

            if protocol_path(settings, row.id).exists():
                raise FileExistsError("Preregistration already exists")
            if settings.selector_mode == "recorded":
                raise ValueError("Independent evaluation cannot use stored development selector scores")
            verify_corpus(settings)
            frozen = await runtime.evaluations.freeze_dataset(row.id)
            from structured_math_retrieval.integrity import register_independent_protocol

            protocol = register_independent_protocol(settings, frozen.id, args.profiles)
            import sqlite3

            from structured_math_retrieval.migration import freeze_case_triggers

            with closing(sqlite3.connect(settings.app_db_path)) as conn, conn:
                ids = [
                    value[0]
                    for value in conn.execute("SELECT id FROM retrieval_evaluation_datasets WHERE status='frozen'")
                ]
                # Recreate guards to cover the newly frozen set as well.
                for value in conn.execute(
                    "SELECT name FROM sqlite_master WHERE type='trigger' AND name LIKE 'smr_frozen_%'"
                ).fetchall():
                    conn.execute('DROP TRIGGER "' + value[0] + '"')
                freeze_case_triggers(conn, ids)
            return {"dataset_id": frozen.id, "status": frozen.status, "protocol": protocol}
        if args.command in {"status", "verify"}:
            from structured_math_retrieval.artifacts import sha256

            with readonly_db(settings.app_db_path) as connection:
                tables = [r[0] for r in connection.execute("SELECT name FROM sqlite_master WHERE type='table'")]
                forbidden = set(tables) & {
                    "study_sessions",
                    "conversation_messages",
                    "user_feedback",
                    "codex_threads",
                    "tutor_evaluation_runs",
                }
                if forbidden:
                    raise ValueError("Non-retrieval tables found in this project")
                books = [
                    dict(row)
                    for row in connection.execute(
                        "SELECT b.id,b.title,b.status,(SELECT count(*) FROM document_blocks d WHERE "
                        "d.book_id=b.id) blocks,(SELECT count(*) FROM textbook_objects o WHERE "
                        "o.book_id=b.id AND o.status='active') active_objects,(SELECT count(*) FROM "
                        "document_embeddings e WHERE e.book_id=b.id) embeddings FROM books b"
                    )
                ]
                datasets = [
                    dict(row)
                    for row in connection.execute(
                        "SELECT d.id,d.name,d.split,d.status,count(c.id) cases,sum(CASE WHEN "
                        "c.review_status='approved' THEN 1 ELSE 0 END) approved,(SELECT count(*) FROM "
                        "retrieval_evaluation_runs r WHERE r.dataset_id=d.id) runs FROM "
                        "retrieval_evaluation_datasets d LEFT JOIN retrieval_evaluation_cases c ON "
                        "c.dataset_id=d.id GROUP BY d.id"
                    )
                ]
            valid = True
            path = settings.evidence_dir / "imported-files.json"
            if path.exists():
                for name, digest in json.loads(path.read_text(encoding="utf-8"))["files"].items():
                    if sha256(settings.evidence_dir / name) != digest:
                        valid = False
            if args.command == "verify" and args.strict and not valid:
                raise ValueError("Imported evidence checksum mismatch")
            corpus_check = None
            if args.command == "verify" and args.strict:
                from structured_math_retrieval.integrity import verify_corpus

                corpus_check = verify_corpus(settings)
            return {
                "schema": "retrieval-only-v1",
                "books": books,
                "datasets": datasets,
                "evidence_hashes_valid": valid,
                "corpus_check": corpus_check,
                "forbidden_tables": [],
            }
    raise ValueError("Unknown command")


def main() -> None:
    args = parser().parse_args()
    try:
        result = asyncio.run(dispatch(args))
        print(json.dumps(result, ensure_ascii=False, indent=2, default=str))
    except (ValueError, OSError, RuntimeError) as exc:
        print(json.dumps({"error": str(exc)}, ensure_ascii=False), file=sys.stderr)
        raise SystemExit(2) from None


if __name__ == "__main__":
    main()
