"""领域异常层次。

所有由应用自身抛出的可预期错误都应从 :class:`MathTutorError` 派生，
便于上层统一捕获、记录与呈现，保证错误信息可诊断。
"""

from __future__ import annotations

from typing import Any


class MathTutorError(Exception):
    """应用错误基类。"""

    def __init__(self, message: str, *, detail: Any | None = None) -> None:
        super().__init__(message)
        self.message = message
        self.detail = detail


class ConfigurationError(MathTutorError):
    """配置缺失或非法（例如 API Key 未配置但需要调用真实模型）。"""


class DatabaseError(MathTutorError):
    """数据库连接或操作失败。"""


class NotFoundError(DatabaseError):
    """按 ID 查询的实体不存在。"""


class LLMError(MathTutorError):
    """LLM 调用相关错误基类。"""

    retryable: bool = False


class LLMConnectionError(LLMError):
    """网络连接失败、超时或服务端 5xx。可重试。"""

    retryable = True


class LLMRateLimitError(LLMError):
    """命中限流。可重试。"""

    retryable = True


class LLMAuthenticationError(LLMError):
    """API Key 无效或缺少权限。不可重试，应提示用户检查配置。"""

    retryable = False


class LLMResponseError(LLMError):
    """模型返回了不可用内容（空内容、明显截断等）。可重试。"""

    retryable = True


class StructuredOutputError(LLMError):
    """结构化输出在达到重试上限后仍无法通过 Pydantic 校验。"""

    retryable = False
