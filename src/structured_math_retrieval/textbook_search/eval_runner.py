"""Offline evaluation summaries, paired bootstrap, and leakage scans."""

from __future__ import annotations

import math
import random
from collections import defaultdict
from collections.abc import Iterable
from pathlib import Path
from statistics import mean

from structured_math_retrieval.db.schema import RetrievalEvaluationCase


def aggregate_metrics(
    rows: Iterable[tuple[RetrievalEvaluationCase, dict[str, float]]],
) -> dict[str, object]:
    materialized = list(rows)
    overall = _means([metrics for _, metrics in materialized])
    slices: dict[str, list[dict[str, float]]] = defaultdict(list)
    for case, metrics in materialized:
        slices[f"mode:{case.expected_mode}"].append(metrics)
        slices[f"status:{case.expected_status}"].append(metrics)
        for tag in case.tags:
            slices[f"tag:{tag}"].append(metrics)
    return {
        "case_count": len(materialized),
        "overall": overall,
        "slices": {name: _means(values) for name, values in sorted(slices.items())},
    }


def paired_bootstrap(
    baseline: dict[str, float],
    current: dict[str, float],
    *,
    iterations: int = 10_000,
    seed: int = 20260811,
) -> dict[str, float]:
    keys = sorted(set(baseline) & set(current))
    if not keys:
        raise ValueError("paired bootstrap requires at least one shared case id")
    differences = [current[key] - baseline[key] for key in keys]
    rng = random.Random(seed)
    samples = [mean(rng.choice(differences) for _ in differences) for _ in range(max(1, iterations))]
    samples.sort()
    return {
        "cases": float(len(keys)),
        "estimate": mean(differences),
        "ci95_lower": _percentile(samples, 0.025),
        "ci95_upper": _percentile(samples, 0.975),
    }


def mcnemar_exact(baseline: dict[str, bool], current: dict[str, bool]) -> dict[str, float]:
    """Two-sided exact McNemar test without a SciPy runtime dependency."""

    keys = sorted(set(baseline) & set(current))
    if not keys:
        raise ValueError("McNemar test requires at least one shared case id")
    baseline_only = sum(bool(baseline[key]) and not bool(current[key]) for key in keys)
    current_only = sum(not bool(baseline[key]) and bool(current[key]) for key in keys)
    discordant = baseline_only + current_only
    if discordant == 0:
        p_value = 1.0
    else:
        tail = sum(
            math.comb(discordant, value) * 0.5**discordant for value in range(0, min(baseline_only, current_only) + 1)
        )
        p_value = min(1.0, 2.0 * tail)
    return {
        "cases": float(len(keys)),
        "baseline_only": float(baseline_only),
        "current_only": float(current_only),
        "discordant": float(discordant),
        "p_value": p_value,
    }


def scan_query_literals(
    cases: Iterable[RetrievalEvaluationCase],
    *,
    roots: Iterable[Path],
) -> list[dict[str, object]]:
    legacy_boost_name = "_anchored_" + "query_boost"
    literals = {_normalize(case.user_message): case.id for case in cases if len(_normalize(case.user_message)) >= 12}
    findings: list[dict[str, object]] = []
    for root in roots:
        paths = [root] if root.is_file() else sorted(root.rglob("*"))
        for path in paths:
            if not path.is_file() or path.suffix.lower() not in {".py", ".md", ".txt", ".toml", ".yaml", ".yml"}:
                continue
            try:
                text = path.read_text(encoding="utf-8")
            except UnicodeDecodeError:
                continue
            normalized = _normalize(text)
            for literal, case_id in literals.items():
                if literal in normalized:
                    findings.append({"case_id": case_id, "path": str(path), "kind": "query_literal"})
            if legacy_boost_name in text:
                findings.append({"case_id": None, "path": str(path), "kind": "query_specific_boost"})
    return findings


def _means(rows: list[dict[str, float]]) -> dict[str, float]:
    keys = sorted({key for row in rows for key in row})
    return {key: mean(row.get(key, 0.0) for row in rows) for key in keys} if rows else {}


def _percentile(values: list[float], quantile: float) -> float:
    index = min(len(values) - 1, max(0, round((len(values) - 1) * quantile)))
    return values[index]


def _normalize(value: str) -> str:
    return " ".join(value.casefold().split())
