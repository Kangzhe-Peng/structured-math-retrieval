"""Bounded SiliconFlow reranker used only for ambiguous cross-language selection."""

from __future__ import annotations

import time
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol

import httpx

from structured_math_retrieval.config import Settings


@dataclass(frozen=True)
class RerankScore:
    index: int
    relevance_score: float


@dataclass(frozen=True)
class RerankResult:
    scores: tuple[RerankScore, ...]
    model: str
    latency_ms: float


class RerankProvider(Protocol):
    async def rerank(self, *, query: str, documents: Sequence[str]) -> RerankResult: ...


class SiliconFlowRerankerClient:
    def __init__(self, settings: Settings, *, client: httpx.AsyncClient | None = None) -> None:
        if not settings.has_siliconflow_api_key:
            raise ValueError("SILICONFLOW_API_KEY 未配置，无法启用专用 reranker")
        self._model = settings.reranker_model
        self._timeout = settings.reranker_timeout
        self._authorization = f"Bearer {settings.siliconflow_api_key}"
        self._client = client or httpx.AsyncClient(
            base_url=settings.siliconflow_base_url.rstrip("/"),
            headers={"Authorization": f"Bearer {settings.siliconflow_api_key}"},
            timeout=settings.reranker_timeout,
        )

    async def rerank(self, *, query: str, documents: Sequence[str]) -> RerankResult:
        values = [value.strip() for value in documents]
        if not query.strip() or not values or any(not value for value in values):
            raise ValueError("rerank query/documents 不能为空")
        started = time.perf_counter()
        response = await self._client.post(
            "/rerank",
            headers={"Authorization": self._authorization},
            json={
                "model": self._model,
                "query": query,
                "documents": values,
                "top_n": len(values),
                "return_documents": False,
            },
        )
        response.raise_for_status()
        payload = response.json()
        raw_results = payload.get("results")
        if not isinstance(raw_results, list):
            raise ValueError("reranker 响应缺少 results")
        scores: list[RerankScore] = []
        seen: set[int] = set()
        for item in raw_results:
            if not isinstance(item, dict):
                continue
            index = item.get("index")
            score = item.get("relevance_score")
            if not isinstance(index, int) or index < 0 or index >= len(values) or index in seen:
                continue
            if not isinstance(score, int | float):
                continue
            seen.add(index)
            scores.append(RerankScore(index=index, relevance_score=max(0.0, min(1.0, float(score)))))
        if not scores:
            raise ValueError("reranker 响应没有有效评分")
        return RerankResult(
            scores=tuple(scores),
            model=self._model,
            latency_ms=(time.perf_counter() - started) * 1000.0,
        )
