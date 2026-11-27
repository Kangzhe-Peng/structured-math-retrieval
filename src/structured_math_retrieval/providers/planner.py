"""Optional generic OpenAI-compatible JSON planner, never used in offline mode."""

from __future__ import annotations

import json

import httpx

from structured_math_retrieval.config import Settings
from structured_math_retrieval.providers.base import GenerateRequest, GenerateResult, ProviderKind


class JsonPlannerProvider:
    kind = ProviderKind.DEEPSEEK

    def __init__(self, settings: Settings) -> None:
        if settings.network_mode != "online" or not settings.llm_api_key:
            raise ValueError("Online planner requires online mode and LLM_API_KEY")
        self.model_name = settings.llm_planner_model
        self._client = httpx.AsyncClient(
            base_url=settings.llm_base_url.rstrip("/") + "/",
            headers={"Authorization": f"Bearer {settings.llm_api_key}"},
            timeout=settings.llm_timeout,
        )
        self.calls = 0

    async def generate(self, request: GenerateRequest) -> GenerateResult:
        system = request.system_prompt
        if request.output_model is not None:
            system += "\nReturn JSON matching this schema:\n" + json.dumps(request.output_model.model_json_schema())
        self.calls += 1
        response = await self._client.post(
            "chat/completions",
            json={
                "model": self.model_name,
                "messages": [{"role": "system", "content": system}, {"role": "user", "content": request.user_prompt}],
                "response_format": {"type": "json_object"},
                "temperature": request.temperature or 0,
            },
        )
        if response.is_error:
            raise RuntimeError(f"Planner HTTP {response.status_code}")
        content = response.json()["choices"][0]["message"]["content"]
        parsed = request.output_model.model_validate_json(content) if request.output_model is not None else None
        return GenerateResult(content=content, model=self.model_name, parsed=parsed)

    async def close(self) -> None:
        await self._client.aclose()
