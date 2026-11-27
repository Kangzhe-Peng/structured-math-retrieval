"""通用重试策略与指数退避。"""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
from typing import TypeVar

from pydantic import BaseModel, Field

T = TypeVar("T")

SleepFn = Callable[[float], Awaitable[None]]


class RetryPolicy(BaseModel):
    """重试策略（用于结构化输出失败后的退避）。"""

    max_attempts: int = Field(default=3, ge=1, description="总尝试次数（含首次）")
    base_delay: float = Field(default=1.0, ge=0.0)
    max_delay: float = Field(default=30.0, ge=0.0)
    backoff_factor: float = Field(default=2.0, ge=1.0)


def delay_for_attempt(policy: RetryPolicy, attempt: int) -> float:
    """第 attempt 次（1 起）失败后的等待时长。"""
    return min(policy.base_delay * (policy.backoff_factor ** (attempt - 1)), policy.max_delay)


async def retry_async[T](
    fn: Callable[[], Awaitable[T]],
    *,
    policy: RetryPolicy,
    is_retryable: Callable[[Exception], bool],
    sleep: SleepFn = asyncio.sleep,
) -> T:
    """按策略执行 fn；仅对 is_retryable 的异常退避重试，其余直接抛出。"""
    last_error: Exception | None = None
    for attempt in range(1, policy.max_attempts + 1):
        try:
            return await fn()
        except Exception as exc:
            last_error = exc
            if not is_retryable(exc) or attempt == policy.max_attempts:
                raise
            await sleep(delay_for_attempt(policy, attempt))
    if last_error is not None:
        raise last_error
    raise AssertionError("retry_async: max_attempts 必须 >= 1")
