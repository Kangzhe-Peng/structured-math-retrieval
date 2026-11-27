"""Embedding Provider 错误（v2.1）。

所有异常文本保持消毒：不得包含 API Key、请求头或其他授权信息。
"""

from __future__ import annotations

from structured_math_retrieval.providers.errors import ProviderError


class EmbeddingError(ProviderError):
    """Embedding 调用失败基类。"""

    retryable: bool = False


class EmbeddingConfigurationError(EmbeddingError):
    """Embedding 配置缺失或非法（例如未配置 SILICONFLOW_API_KEY）。"""


class EmbeddingAuthenticationError(EmbeddingError):
    """SILICONFLOW_API_KEY 无效或缺少权限。不可重试。"""


class EmbeddingRateLimitError(EmbeddingError):
    """命中 SiliconFlow 限流。可重试。"""

    retryable: bool = True


class EmbeddingConnectionError(EmbeddingError):
    """网络连接失败、超时或服务端 5xx。可重试。"""

    retryable: bool = True


class EmbeddingResponseError(EmbeddingError):
    """Embedding 服务返回了不可用内容（条目缺失、零向量等）。不可重试。"""


class EmbeddingDimensionError(EmbeddingError):
    """向量维度与配置不一致。不可重试。"""
