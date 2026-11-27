"""SiliconFlow Embedding 客户端（v2.1）。

OpenAI-compatible ``POST /v1/embeddings``，默认模型 ``Qwen/Qwen3-Embedding-8B``（4096 维）。

- 批量请求与输入顺序保持、L2 归一化、维度校验、用量统计由本模块负责；
- 网络层重试按 ``EMBEDDING_RETRIES`` 有界指数退避（可注入 sleep 便于测试）；
- API Key 只从 ``SILICONFLOW_API_KEY`` 读取；所有异常文本均不包含 Key 或授权信息。
"""

from __future__ import annotations

import asyncio
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Protocol, cast

from openai import (
    APIConnectionError,
    APIError,
    APIStatusError,
    AsyncOpenAI,
    AuthenticationError,
    RateLimitError,
)

from structured_math_retrieval.config import Settings
from structured_math_retrieval.llm.retry import RetryPolicy, SleepFn, retry_async
from structured_math_retrieval.providers.embedding.errors import (
    EmbeddingAuthenticationError,
    EmbeddingConfigurationError,
    EmbeddingConnectionError,
    EmbeddingDimensionError,
    EmbeddingError,
    EmbeddingRateLimitError,
    EmbeddingResponseError,
)


class EmbeddingItem(Protocol):
    """OpenAI-compatible 响应中的单个向量条目。"""

    index: int
    embedding: list[float]


class EmbeddingUsage(Protocol):
    """OpenAI-compatible 响应中的用量统计。"""

    prompt_tokens: int
    total_tokens: int


class CreateEmbeddingResponseLike(Protocol):
    """``client.embeddings.create`` 返回值的最小结构（测试注入 fake）。"""

    data: list[EmbeddingItem]
    usage: EmbeddingUsage | None


class EmbeddingsAPI(Protocol):
    """OpenAI-compatible ``client.embeddings`` 最小接口（测试注入 fake）。"""

    async def create(
        self,
        *,
        model: str,
        input: Sequence[str],
        dimensions: int | None = None,
    ) -> CreateEmbeddingResponseLike: ...


@dataclass(frozen=True)
class EmbeddingResult:
    """一次 embed 调用的结果（向量与输入一一对应，顺序保持）。"""

    vectors: tuple[tuple[float, ...], ...]
    model: str
    usage: Mapping[str, int]
    dimensions: int


class EmbeddingProvider(Protocol):
    """业务代码依赖的最小 embedding 接口。"""

    async def embed(self, texts: Sequence[str]) -> EmbeddingResult: ...


class SiliconFlowEmbeddingClient:
    """OpenAI-compatible Embedding 客户端（默认 SiliconFlow Qwen3-Embedding-8B）。"""

    def __init__(
        self,
        settings: Settings,
        *,
        api: EmbeddingsAPI | None = None,
        sleep: SleepFn = asyncio.sleep,
    ) -> None:
        self._settings = settings
        self._sleep = sleep
        if api is None:
            if not settings.has_siliconflow_api_key:
                raise EmbeddingConfigurationError(
                    "SILICONFLOW_API_KEY 未配置（SiliconFlow Embedding）。请复制 .env.example 为 .env 并填写 API Key。"
                )
            api = cast(
                EmbeddingsAPI,
                AsyncOpenAI(
                    base_url=settings.siliconflow_base_url,
                    api_key=settings.siliconflow_api_key,
                    timeout=settings.embedding_timeout,
                    max_retries=0,
                ).embeddings,
            )
        self._api = api

    @property
    def model_name(self) -> str:
        return self._settings.embedding_model

    @property
    def dimensions(self) -> int:
        return self._settings.embedding_dimensions

    async def embed(self, texts: Sequence[str]) -> EmbeddingResult:
        items = list(texts)
        if not items:
            raise ValueError("embed 至少需要一个文本")
        for text in items:
            if not text.strip():
                raise ValueError("embed 文本不能为空白")
        vectors: list[tuple[float, ...]] = []
        prompt_tokens = 0
        total_tokens = 0
        batch_size = self._settings.embedding_batch_size
        for start in range(0, len(items), batch_size):
            batch = items[start : start + batch_size]
            batch_vectors, usage = await self._embed_batch_with_retry(batch)
            vectors.extend(batch_vectors)
            prompt_tokens += usage["prompt_tokens"]
            total_tokens += usage["total_tokens"]
        return EmbeddingResult(
            vectors=tuple(vectors),
            model=self._settings.embedding_model,
            usage={"prompt_tokens": prompt_tokens, "total_tokens": total_tokens},
            dimensions=self._settings.embedding_dimensions,
        )

    async def _embed_batch_with_retry(self, batch: Sequence[str]) -> tuple[list[tuple[float, ...]], dict[str, int]]:
        return await retry_async(
            lambda: self._embed_batch(batch),
            policy=RetryPolicy(
                max_attempts=self._settings.embedding_retries + 1,
                base_delay=1.0,
                backoff_factor=2.0,
                max_delay=30.0,
            ),
            is_retryable=_is_retryable,
            sleep=self._sleep,
        )

    async def _embed_batch(self, texts: Sequence[str]) -> tuple[list[tuple[float, ...]], dict[str, int]]:
        try:
            response = await self._api.create(
                model=self._settings.embedding_model,
                input=list(texts),
                dimensions=self._settings.embedding_dimensions,
            )
        except AuthenticationError as exc:
            raise EmbeddingAuthenticationError(
                "SiliconFlow Embedding 认证失败：SILICONFLOW_API_KEY 无效或缺少权限"
            ) from exc
        except RateLimitError as exc:
            raise EmbeddingRateLimitError("SiliconFlow Embedding 命中限流") from exc
        except APIConnectionError as exc:
            raise EmbeddingConnectionError("无法连接 SiliconFlow Embedding 服务") from exc
        except APIStatusError as exc:
            if exc.status_code >= 500:
                raise EmbeddingConnectionError(f"SiliconFlow Embedding 服务返回错误状态 {exc.status_code}") from exc
            raise EmbeddingResponseError(f"SiliconFlow Embedding 服务返回错误状态 {exc.status_code}") from exc
        except APIError as exc:
            raise EmbeddingResponseError("SiliconFlow Embedding API 调用失败") from exc
        return self._parse_response(response, texts)

    def _parse_response(
        self,
        response: CreateEmbeddingResponseLike,
        texts: Sequence[str],
    ) -> tuple[list[tuple[float, ...]], dict[str, int]]:
        ordered = sorted(response.data, key=lambda item: item.index)
        if len(ordered) != len(texts):
            raise EmbeddingResponseError("Embedding 响应条目数与请求文本数不一致")
        vectors: list[tuple[float, ...]] = []
        for item in ordered:
            vector = tuple(float(value) for value in item.embedding)
            if len(vector) != self._settings.embedding_dimensions:
                raise EmbeddingDimensionError(
                    f"Embedding 维度 {len(vector)} 与配置 {self._settings.embedding_dimensions} 不一致"
                )
            vectors.append(_normalize(vector))
        usage = response.usage
        return vectors, {
            "prompt_tokens": usage.prompt_tokens if usage else 0,
            "total_tokens": usage.total_tokens if usage else 0,
        }


def _normalize(vector: tuple[float, ...]) -> tuple[float, ...]:
    norm = math.sqrt(sum(value * value for value in vector))
    if norm == 0.0:
        raise EmbeddingResponseError("Embedding 返回零向量，无法归一化")
    return tuple(value / norm for value in vector)


def _is_retryable(exc: Exception) -> bool:
    return isinstance(exc, EmbeddingError) and exc.retryable
