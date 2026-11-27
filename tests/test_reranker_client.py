from __future__ import annotations

import httpx
import pytest

from structured_math_retrieval.config import Settings
from structured_math_retrieval.providers.reranking import SiliconFlowRerankerClient


@pytest.mark.asyncio
async def test_siliconflow_reranker_parses_and_bounds_scores(tmp_path) -> None:
    async def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/v1/rerank"
        assert request.headers["authorization"] == "Bearer secret"
        return httpx.Response(
            200,
            json={
                "results": [
                    {"index": 1, "relevance_score": 1.2},
                    {"index": 0, "relevance_score": 0.25},
                ]
            },
        )

    settings = Settings(
        data_dir=tmp_path,
        siliconflow_api_key="secret",
        siliconflow_base_url="https://example.test/v1",
    )
    http = httpx.AsyncClient(
        base_url=settings.siliconflow_base_url,
        transport=httpx.MockTransport(handler),
    )
    client = SiliconFlowRerankerClient(settings, client=http)

    result = await client.rerank(query="query", documents=["left", "right"])

    assert [(value.index, value.relevance_score) for value in result.scores] == [(1, 1.0), (0, 0.25)]
    await http.aclose()
