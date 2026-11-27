"""Migration equivalence, development ablations and provenance-rich evaluation."""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from statistics import mean
from typing import Any
from unittest.mock import patch

from structured_math_retrieval.artifacts import (
    fingerprint,
    json_write,
    jsonl_read,
    now,
    require_new_output,
    sha256,
    source_fingerprint,
)
from structured_math_retrieval.config import Settings
from structured_math_retrieval.providers.recorded import RecordedSelector
from structured_math_retrieval.runtime import RetrievalRuntime


def aggregate_reports(reports: list[dict[str, Any]]) -> dict[str, Any]:
    metrics = {key: value for report in reports for key, value in report["case_metrics"].items()}
    diagnostics = {key: value for report in reports for key, value in report["case_diagnostics"].items()}
    payloads = {key: value for report in reports for key, value in report["case_payloads"].items()}
    return {
        "case_count": len(metrics),
        "case_metrics": metrics,
        "case_diagnostics": diagnostics,
        "case_payloads": payloads,
        "overall": {key: mean(value[key] for value in metrics.values()) for key in next(iter(metrics.values()))},
    }


def run_provenance(settings: Settings, *, kind: str, independent: bool = False) -> dict[str, Any]:
    benchmark_path = settings.evidence_dir / "benchmark.json"
    benchmark = json.loads(benchmark_path.read_text(encoding="utf-8")) if benchmark_path.exists() else {}
    return {
        "created_at_utc": now(),
        "evidence_kind": kind,
        "benchmark_id": benchmark.get("benchmark_id"),
        "corpus_id": benchmark.get("corpus_id"),
        "config_sha256": fingerprint(settings.behavioral_dict()),
        "code_sha256": source_fingerprint(),
        "config": settings.public_dict(),
        "remote_api_calls": 0 if settings.network_mode == "offline" else None,
        "call_count_note": (
            "Offline calls are prohibited; online retry-level HTTP counts are not inferred from cache statistics."
        ),
        "independent_validation": independent,
        "latency_is_live_measurement": kind == "online_enabled_run" and settings.selector_mode != "recorded",
        "scope_warning": "Development replay cannot establish unseen accuracy or live API latency"
        if not independent
        else "Frozen independent protocol required",
    }


async def run_replay(settings: Settings, output: Path, *, ablations: bool = False) -> dict[str, Any]:
    require_new_output(output)
    output.mkdir(parents=True)
    from structured_math_retrieval.integrity import verify_corpus

    verify_corpus(settings)
    historical = jsonl_read(settings.evidence_dir / "historical-final-runs.jsonl")
    if len(historical) != 54:
        raise ValueError("Expected the frozen 54-case development benchmark")
    inventory = json.loads((settings.evidence_dir / "imported-files.json").read_text(encoding="utf-8"))["files"]
    for name, digest in inventory.items():
        if sha256(settings.evidence_dir / name) != digest:
            raise ValueError("Imported benchmark inputs changed")
    arms = (
        ["v3_recorded_selector", "v3_no_selector", "v3_no_types_no_selector"] if ablations else ["v3_recorded_selector"]
    )
    protocol = {
        **run_provenance(settings, kind="frozen_vector_and_score_replay"),
        "arms": arms,
        "case_ids": sorted(item["case"]["id"] for item in historical),
        "remote_api_calls": 0,
        "old_code_origin": "2832804f667934919b7760e78017409834996147",
    }
    json_write(output / "protocol.json", protocol)
    results = {}
    network_attempts = []

    async def deny_http(*args: Any, **kwargs: Any) -> Any:
        network_attempts.append("httpx.send")
        raise RuntimeError("Network denied in migration replay")

    for arm in arms:
        directory = output / arm
        directory.mkdir()
        shutil.copyfile(settings.app_db_path, directory / "retrieval.sqlite3")
        local = settings.model_copy(
            update={
                "data_dir": directory.resolve(),
                "network_mode": "offline",
                "selector_mode": "off",
                "object_type_constraints": arm != "v3_no_types_no_selector",
            }
        )
        selector = RecordedSelector(settings.app_db_path, settings.evidence_dir / "historical-final-runs.jsonl")
        reports = []
        with patch("httpx.AsyncClient.send", new=deny_http):
            async with RetrievalRuntime(local) as runtime:
                if arm == "v3_recorded_selector":
                    runtime.search_service._dedicated_reranker = selector
                for dataset_id in sorted({item["case"]["dataset_id"] for item in historical}):
                    reports.append(await runtime.evaluate(dataset_id, profile="v3"))
                if runtime.offline_embedding.calls:
                    raise ValueError("Unexpected query vector cache miss")
        report = aggregate_reports(reports)
        if (
            report["case_count"] != 54
            or selector.misses
            or any(d["query_cache_misses"] for d in report["case_diagnostics"].values())
        ):
            raise ValueError("Replay failed closed: missing vectors/scores or cohort mismatch")
        if arm == "v3_recorded_selector" and selector.calls != 3:
            raise ValueError("Historical selector call count changed")
        report["recorded_selector_calls"] = selector.calls
        report["remote_api_calls"] = 0
        json_write(directory / "report.json", report)
        results[arm] = report
    if network_attempts:
        raise ValueError("Replay attempted a network call")
    full = results["v3_recorded_selector"]
    checks = {}
    mismatches = []
    for item in historical:
        case_id = item["case"]["id"]
        expected = json.loads(item["run"]["metrics_json"])
        payload = json.loads(item["run"]["result_payload"])
        metrics_match = all(
            abs(value - full["case_metrics"][case_id].get(key, float("inf"))) < 1e-9 for key, value in expected.items()
        )
        actual_payload = full["case_payloads"][case_id]
        rank_match = (
            payload["trace_summary"]["reranked_object_ids"] == actual_payload["trace_summary"]["reranked_object_ids"]
        )
        selected_match = [o["object_id"] for o in payload["primary_objects"]] == [
            o["object_id"] for o in actual_payload["primary_objects"]
        ]
        checks[case_id] = {"metrics_match": metrics_match, "rank_match": rank_match, "selected_match": selected_match}
        if not all(checks[case_id].values()):
            mismatches.append(case_id)
    summary = {
        "schema_version": "smr-migration-equivalence-1",
        "case_count": 54,
        "matched_cases": 54 - len(mismatches),
        "metrics_matches": sum(c["metrics_match"] for c in checks.values()),
        "candidate_order_matches": sum(c["rank_match"] for c in checks.values()),
        "selected_order_matches": sum(c["selected_match"] for c in checks.values()),
        "mismatches": mismatches,
        "remote_api_calls": 0,
        "independent_validation": False,
        "pipeline": {arm: report["overall"] for arm, report in results.items()},
        "protocol_sha256": sha256(output / "protocol.json"),
        "code_sha256": source_fingerprint(),
    }
    json_write(output / "identity-checks.json", checks)
    json_write(output / "summary.json", summary)
    if mismatches:
        raise ValueError("Migration equivalence failed; inspect the saved identity checks")
    return summary


async def run_evaluation(
    settings: Settings, dataset: str, output: Path, *, profile: str | None = None
) -> dict[str, Any]:
    require_new_output(output)
    profile = profile or settings.retrieval_profile
    async with RetrievalRuntime(settings) as runtime:
        row, cases = await runtime.validate_dataset(dataset, profile)
        if settings.selector_mode == "recorded":
            if row.split == "sealed":
                raise ValueError("Stored development scores are not an independent evaluation")
            runtime.search_service._dedicated_reranker = RecordedSelector(
                settings.app_db_path, settings.evidence_dir / "historical-final-runs.jsonl"
            )
        result = await runtime.evaluate(dataset, profile=profile)
        selector = runtime.search_service._dedicated_reranker
        if isinstance(selector, RecordedSelector) and selector.misses:
            raise ValueError("Stored selector identity mismatch")
    durations = sorted(float(d["latency_ms"]) for d in result["case_diagnostics"].values())
    misses = sum(int(d["query_cache_misses"]) for d in result["case_diagnostics"].values())
    selector_samples = [
        float(d["dedicated_reranker_latency_ms"])
        for d in result["case_diagnostics"].values()
        if d["dedicated_reranker_used"]
    ]
    result["timing"] = {
        "cases": len(durations),
        "p50_ms": durations[round((len(durations) - 1) * 0.5)],
        "p95_ms": durations[round((len(durations) - 1) * 0.95)],
        "percentile_definition": "sorted samples at round((n-1)*q)",
        "query_cache_misses": misses,
        "cache_condition": "warm_query_cache" if misses == 0 else "includes_cold_queries",
        "selector_sample_count": len(selector_samples),
        "selector_latency_samples_ms": selector_samples,
        "warning": (
            "Small selector samples do not establish a stable population p95. Recorded-score timings are not "
            "API latency."
        ),
    }
    output.mkdir(parents=True)
    result["provenance"] = run_provenance(
        settings,
        kind="online_enabled_run" if settings.network_mode == "online" else "cached_local_run",
        independent=row.split == "sealed",
    )
    result["provenance"]["case_count"] = len(cases)
    result["provenance"]["dataset_status"] = row.status
    json_write(output / "report.json", result)
    return result
