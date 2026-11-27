"""SiliconFlow Embedding Provider 单元测试（无网络、无密钥）。"""

from __future__ import annotations

import math
import random
from collections.abc import Callable, Sequence
from typing import Any

import httpx
import pytest
from openai import APIConnectionError, APIStatusError, AuthenticationError, RateLimitError

from structured_math_retrieval.config import Settings
from structured_math_retrieval.providers.embedding.client import SiliconFlowEmbeddingClient
from structured_math_retrieval.providers.embedding.errors import (
    EmbeddingAuthenticationError,
    EmbeddingConfigurationError,
    EmbeddingConnectionError,
    EmbeddingDimensionError,
    EmbeddingRateLimitError,
    EmbeddingResponseError,
)


class FakeItem:
    def __init__(self, index: int, embedding: list[float]) -> None:
        self.index = index
        self.embedding = embedding


class FakeUsage:
    def __init__(self, prompt_tokens: int, total_tokens: int) -> None:
        self.prompt_tokens = prompt_tokens
        self.total_tokens = total_tokens


class FakeResponse:
    def __init__(self, embeddings: list[list[float]], *, reverse: bool = False) -> None:
        self.data = [FakeItem(index, vector) for index, vector in enumerate(embeddings)]
        if reverse:
            self.data.reverse()
        self.usage = FakeUsage(
            prompt_tokens=sum(len(vector) for vector in embeddings),
            total_tokens=sum(len(vector) for vector in embeddings) + 1,
        )


def _deterministic_vector(text: str, dimensions: int = 3) -> list[float]:
    rng = random.Random(text)
    return [rng.random() for _ in range(dimensions)]


def _unit(vector: Sequence[float]) -> tuple[float, ...]:
    norm = math.sqrt(sum(value * value for value in vector))
    return tuple(value / norm for value in vector)


class FakeEmbeddings:
    def __init__(
        self,
        *,
        vector_fn: Callable[[str], list[float]] | None = None,
        error: Exception | None = None,
        error_count: int = 0,
        reverse: bool = False,
    ) -> None:
        self._vector_fn = vector_fn or _deterministic_vector
        self._error = error
        self._error_count = error_count
        self._reverse = reverse
        self.calls: list[dict[str, Any]] = []

    async def create(
        self,
        *,
        model: str,
        input: Sequence[str],
        dimensions: int | None = None,
    ) -> FakeResponse:
        self.calls.append({"model": model, "input": list(input), "dimensions": dimensions})
        if self._error is not None and self._error_count > 0:
            self._error_count -= 1
            raise self._error
        return FakeResponse([self._vector_fn(text) for text in input], reverse=self._reverse)


def _make_settings(**overrides: Any) -> Settings:
    values: dict[str, Any] = {
        "_env_file": None,
        "app_env": "test",
        "siliconflow_api_key": "sf-test-key",
        "siliconflow_base_url": "https://api.siliconflow.test/v1",
        "embedding_model": "Qwen/Qwen3-Embedding-8B",
        "embedding_dimensions": 3,
        "embedding_batch_size": 2,
        "embedding_timeout": 5.0,
        "embedding_retries": 2,
    }
    values.update(overrides)
    return Settings(**values)


async def _noop_sleep(_: float) -> None:
    return None


def _request() -> httpx.Request:
    return httpx.Request("POST", "https://api.siliconflow.test/v1/embeddings")


def _status_error(status: int) -> APIStatusError:
    return APIStatusError("server said no", response=httpx.Response(status, request=_request()), body=None)


async def test_embed_success_normalizes_and_preserves_order() -> None:
    settings = _make_settings()
    fake = FakeEmbeddings()
    provider = SiliconFlowEmbeddingClient(settings, api=fake)
    texts = ["alpha", "beta", "gamma"]
    result = await provider.embed(texts)

    assert result.model == "Qwen/Qwen3-Embedding-8B"
    assert result.dimensions == 3
    assert len(result.vectors) == len(texts)
    for text, vector in zip(texts, result.vectors, strict=True):
        assert vector == pytest.approx(_unit(_deterministic_vector(text)))
        assert math.sqrt(sum(value * value for value in vector)) == pytest.approx(1.0)


async def test_embed_batches_and_aggregates_usage() -> None:
    settings = _make_settings()
    fake = FakeEmbeddings()
    provider = SiliconFlowEmbeddingClient(settings, api=fake)
    texts = ["alpha", "beta", "gamma", "delta", "epsilon"]
    result = await provider.embed(texts)

    assert [call["input"] for call in fake.calls] == [
        ["alpha", "beta"],
        ["gamma", "delta"],
        ["epsilon"],
    ]
    assert all(call["model"] == "Qwen/Qwen3-Embedding-8B" for call in fake.calls)
    assert all(call["dimensions"] == 3 for call in fake.calls)
    assert len(result.vectors) == len(texts)
    for text, vector in zip(texts, result.vectors, strict=True):
        assert vector == pytest.approx(_unit(_deterministic_vector(text)))
    assert result.usage["prompt_tokens"] == 15
    assert result.usage["total_tokens"] == 18


async def test_embed_restores_response_index_order() -> None:
    settings = _make_settings()
    fake = FakeEmbeddings(reverse=True)
    provider = SiliconFlowEmbeddingClient(settings, api=fake)
    texts = ["one", "two", "three"]
    result = await provider.embed(texts)
    for text, vector in zip(texts, result.vectors, strict=True):
        assert vector == pytest.approx(_unit(_deterministic_vector(text)))


async def test_embed_normalizes_non_unit_vectors() -> None:
    settings = _make_settings(embedding_dimensions=2)
    fake = FakeEmbeddings(vector_fn=lambda _text: [3.0, 4.0])
    provider = SiliconFlowEmbeddingClient(settings, api=fake)
    result = await provider.embed(["x"])
    assert result.vectors == ((0.6, 0.8),)


async def test_embed_rejects_wrong_dimension() -> None:
    settings = _make_settings(embedding_dimensions=3)
    fake = FakeEmbeddings(vector_fn=lambda _text: [1.0, 2.0, 3.0, 4.0])
    provider = SiliconFlowEmbeddingClient(settings, api=fake)
    with pytest.raises(EmbeddingDimensionError):
        await provider.embed(["x"])


async def test_embed_rejects_zero_vector() -> None:
    settings = _make_settings(embedding_dimensions=2)
    fake = FakeEmbeddings(vector_fn=lambda _text: [0.0, 0.0])
    provider = SiliconFlowEmbeddingClient(settings, api=fake)
    with pytest.raises(EmbeddingResponseError):
        await provider.embed(["x"])


async def test_embed_rejects_blank_or_empty_input() -> None:
    provider = SiliconFlowEmbeddingClient(_make_settings(), api=FakeEmbeddings())
    with pytest.raises(ValueError):
        await provider.embed([])
    with pytest.raises(ValueError):
        await provider.embed([""])
    with pytest.raises(ValueError):
        await provider.embed(["   "])


def test_missing_api_key_raises() -> None:
    with pytest.raises(EmbeddingConfigurationError):
        SiliconFlowEmbeddingClient(_make_settings(siliconflow_api_key=""))


async def test_authentication_error_sanitized() -> None:
    error = AuthenticationError(
        "Incorrect API key provided: sf-test-key",
        response=httpx.Response(401, request=_request()),
        body=None,
    )
    fake = FakeEmbeddings(error=error, error_count=99)
    provider = SiliconFlowEmbeddingClient(_make_settings(), api=fake, sleep=_noop_sleep)
    with pytest.raises(EmbeddingAuthenticationError) as exc_info:
        await provider.embed(["x"])
    assert "sf-test-key" not in str(exc_info.value)


async def test_rate_limit_error_mapped() -> None:
    error = RateLimitError("rate limited", response=httpx.Response(429, request=_request()), body=None)
    fake = FakeEmbeddings(error=error, error_count=99)
    provider = SiliconFlowEmbeddingClient(_make_settings(), api=fake, sleep=_noop_sleep)
    with pytest.raises(EmbeddingRateLimitError):
        await provider.embed(["x"])


async def test_connection_error_mapped() -> None:
    fake = FakeEmbeddings(error=APIConnectionError(request=_request()), error_count=99)
    provider = SiliconFlowEmbeddingClient(_make_settings(), api=fake, sleep=_noop_sleep)
    with pytest.raises(EmbeddingConnectionError):
        await provider.embed(["x"])


async def test_server_error_mapped_to_connection_error() -> None:
    fake = FakeEmbeddings(error=_status_error(500), error_count=99)
    provider = SiliconFlowEmbeddingClient(_make_settings(), api=fake, sleep=_noop_sleep)
    with pytest.raises(EmbeddingConnectionError):
        await provider.embed(["x"])


async def test_bad_request_mapped_to_response_error() -> None:
    fake = FakeEmbeddings(error=_status_error(400), error_count=99)
    provider = SiliconFlowEmbeddingClient(_make_settings(), api=fake, sleep=_noop_sleep)
    with pytest.raises(EmbeddingResponseError):
        await provider.embed(["x"])


async def test_bounded_retries_then_success() -> None:
    settings = _make_settings(embedding_retries=2, embedding_batch_size=16)
    fake = FakeEmbeddings(error=APIConnectionError(request=_request()), error_count=2)
    provider = SiliconFlowEmbeddingClient(settings, api=fake, sleep=_noop_sleep)
    result = await provider.embed(["x"])
    assert len(result.vectors) == 1
    assert len(fake.calls) == 3


async def test_bounded_retries_exhaust() -> None:
    settings = _make_settings(embedding_retries=2, embedding_batch_size=16)
    fake = FakeEmbeddings(error=EmbeddingConnectionError("boom"), error_count=99)
    provider = SiliconFlowEmbeddingClient(settings, api=fake, sleep=_noop_sleep)
    with pytest.raises(EmbeddingConnectionError):
        await provider.embed(["x"])
    assert len(fake.calls) == 3


async def test_non_retryable_error_raises_immediately() -> None:
    settings = _make_settings(embedding_retries=5, embedding_batch_size=16)
    error = AuthenticationError("bad key", response=httpx.Response(401, request=_request()), body=None)
    fake = FakeEmbeddings(error=error, error_count=99)
    provider = SiliconFlowEmbeddingClient(settings, api=fake, sleep=_noop_sleep)
    with pytest.raises(EmbeddingAuthenticationError):
        await provider.embed(["x"])
    assert len(fake.calls) == 1
