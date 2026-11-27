"""Historical selector-score replay, explicitly not fresh API evidence."""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path

from structured_math_retrieval.artifacts import jsonl_read, readonly_db
from structured_math_retrieval.providers.reranking import RerankResult, RerankScore


class RecordedSelector:
    def __init__(self, database: Path, historical_file: Path) -> None:
        self.calls = 0
        self.misses = 0
        self.lookups: dict[str, dict[str, float]] = {}
        with readonly_db(database) as connection:
            for item in jsonl_read(historical_file):
                if not item["diagnostics"]["dedicated_reranker_used"]:
                    continue
                scores = {}
                for trace in connection.execute(
                    "SELECT object_id,feature_scores FROM retrieval_candidate_traces WHERE run_id=?",
                    (item["run"]["id"],),
                ):
                    features = json.loads(trace["feature_scores"])
                    if "dedicated_reranker_relevance" not in features:
                        continue
                    obj = connection.execute(
                        "SELECT * FROM textbook_objects WHERE id=?", (trace["object_id"],)
                    ).fetchone()
                    prefix = (
                        f"Type: {obj['object_type']}; Label: {obj['canonical_label'] or 'none'}; "
                        f"Section: {' > '.join(json.loads(obj['heading_path']))}; Text: "
                    )
                    if prefix in scores:
                        raise ValueError("Ambiguous historical selector document identity")
                    scores[prefix] = float(features["dedicated_reranker_relevance"])
                self.lookups[item["case"]["user_message"]] = scores

    async def rerank(self, *, query: str, documents: Sequence[str]) -> RerankResult:
        self.calls += 1
        known = self.lookups.get(query, {})
        scores = []
        for index, document in enumerate(documents):
            found = [score for prefix, score in known.items() if document.startswith(prefix)]
            if len(found) != 1:
                self.misses += 1
                raise ValueError("Historical selector has no exact score for this query/document")
            scores.append(RerankScore(index=index, relevance_score=found[0]))
        if len(scores) != len(known):
            self.misses += 1
            raise ValueError("Selector candidate set differs from the historical run")
        return RerankResult(scores=tuple(scores), model="recorded-Qwen/Qwen3-Reranker-8B", latency_ms=0.0)
