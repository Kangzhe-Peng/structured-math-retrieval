"""Validated YAML + dotenv configuration. CLI > environment > dotenv > YAML > defaults."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import AliasChoices, Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="SMR_", env_file=None, extra="ignore", populate_by_name=True)
    data_dir: Path = Path("data")
    config_path: Path | None = Field(default=None, validation_alias="SMR_CONFIG")
    app_env: Literal["development", "test", "production"] = "development"
    network_mode: Literal["offline", "online"] = "offline"
    selector_mode: Literal["off", "recorded", "live"] = "off"
    retrieval_profile: Literal["v3", "semantic_only", "ai_fts", "default", "lexical"] = "v3"
    object_type_constraints: bool = True
    siliconflow_api_key: str = Field(
        default="",
        exclude=True,
        repr=False,
        validation_alias=AliasChoices("SILICONFLOW_API_KEY", "SMR_SILICONFLOW_API_KEY"),
    )
    siliconflow_base_url: str = "https://api.siliconflow.com/v1"
    embedding_model: str = "Qwen/Qwen3-Embedding-8B"
    embedding_dimensions: int = Field(default=4096, ge=1)
    embedding_batch_size: int = Field(default=8, ge=1, le=128)
    embedding_timeout: float = Field(default=30.0, gt=0)
    embedding_retries: int = Field(default=2, ge=0, le=5)
    reranker_model: str = "Qwen/Qwen3-Reranker-8B"
    reranker_timeout: float = Field(default=3.0, gt=0)
    llm_base_url: str = "https://api.deepseek.com"
    llm_api_key: str = Field(
        default="", exclude=True, repr=False, validation_alias=AliasChoices("LLM_API_KEY", "SMR_LLM_API_KEY")
    )
    llm_planner_model: str = "deepseek-chat"
    llm_timeout: float = Field(default=30.0, gt=0)
    llm_term_extractor_thinking: str = "disabled"
    textbook_object_parser_version: str = "v2.0.1"
    textbook_language_sample_chars: int = Field(default=20000, ge=100)
    textbook_parser_backend: Literal["mineru", "pymupdf"] = "mineru"
    mineru_python: Path = Path(".mineru/Scripts/python.exe")
    mineru_model_dir: Path = Path(".mineru/models")
    mineru_backend: str = "pipeline"
    mineru_method: str = "auto"
    mineru_formula_enabled: bool = True
    mineru_table_enabled: bool = True
    mineru_model_source: str = "local"

    @property
    def has_siliconflow_api_key(self) -> bool:
        return bool(self.siliconflow_api_key.strip())

    @property
    def app_db_path(self) -> Path:
        return self.data_dir / "retrieval.sqlite3"

    @property
    def books_dir(self) -> Path:
        return self.data_dir / "books"

    @property
    def parsed_dir(self) -> Path:
        return self.data_dir / "parsed"

    @property
    def page_images_dir(self) -> Path:
        return self.data_dir / "page_images"

    @property
    def corrections_dir(self) -> Path:
        return self.data_dir / "corrections"

    @property
    def traces_dir(self) -> Path:
        return self.data_dir / "traces"

    @property
    def evidence_dir(self) -> Path:
        return self.data_dir / "evidence"

    def ensure_directories(self) -> None:
        for path in [
            self.data_dir,
            self.books_dir,
            self.parsed_dir,
            self.page_images_dir,
            self.corrections_dir,
            self.traces_dir,
        ]:
            path.mkdir(parents=True, exist_ok=True)

    def public_dict(self) -> dict[str, Any]:
        result = self.model_dump(mode="json")
        result.pop("config_path", None)
        result["siliconflow_api_key_configured"] = self.has_siliconflow_api_key
        result["llm_api_key_configured"] = bool(self.llm_api_key)
        return result

    def behavioral_dict(self) -> dict[str, Any]:
        return {
            key: value
            for key, value in self.public_dict().items()
            if key not in {"data_dir", "mineru_python", "mineru_model_dir"} and not key.endswith("_configured")
        }


def load_settings(config_path: Path | None = None, *, overrides: dict[str, Any] | None = None) -> Settings:
    requested = config_path or (Path(os.environ["SMR_CONFIG"]) if os.environ.get("SMR_CONFIG") else None)
    candidate = requested or Path.cwd() / "config/default.yaml"
    path = candidate.resolve() if candidate.is_file() else None
    if requested is not None and path is None:
        raise ValueError(f"Configuration file does not exist: {requested}")
    root = (path.parent.parent if path.parent.name == "config" else path.parent) if path else Path.cwd()
    values = yaml.safe_load(path.read_text(encoding="utf-8-sig")) if path else {}
    if values is None:
        values = {}
    if not isinstance(values, dict):
        raise ValueError("YAML root must be a mapping")
    unknown = set(values) - set(Settings.model_fields)
    if unknown:
        raise ValueError(f"Unknown YAML settings: {', '.join(sorted(unknown))}")
    for key in ("siliconflow_api_key", "llm_api_key"):
        if values.get(key):
            raise ValueError("API keys belong in .env or environment, not YAML")
    environment = Settings(_env_file=root / ".env", _env_file_encoding="utf-8")
    merged = {**values, **{key: getattr(environment, key) for key in environment.model_fields_set}, **(overrides or {})}
    settings = Settings(_env_file=None, **merged)
    update = {}
    for key in ("data_dir", "mineru_python", "mineru_model_dir"):
        value = getattr(settings, key)
        update[key] = (root / value).resolve() if not value.is_absolute() else value.resolve()
    update["config_path"] = path
    return settings.model_copy(update=update)


_settings: Settings | None = None


def get_settings() -> Settings:
    global _settings
    if _settings is None:
        _settings = load_settings()
    return _settings


def set_settings(value: Settings | None) -> None:
    global _settings
    _settings = value
