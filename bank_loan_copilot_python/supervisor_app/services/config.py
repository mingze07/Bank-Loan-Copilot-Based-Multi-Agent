from __future__ import annotations
import os
from functools import lru_cache
from typing import Optional

from pydantic import BaseModel, Field

try:
    from dotenv import load_dotenv

    load_dotenv()
except Exception:  # pragma: no cover
    pass


class Settings(BaseModel):
    app_name: str = "Bank Loan Copilot Python"
    app_version: str = "1.0.0"
    environment: str = Field(default="development")
    api_prefix: str = "/api/v1"

    redis_url: Optional[str] = None
    auth_enabled: bool = False
    api_key: Optional[str] = None
    api_keys: Optional[str] = None

    audit_log_path: str = "audit.log"
    tool_provider: str = "mock"
    tool_provider_base_url: Optional[str] = None
    tool_provider_api_key: Optional[str] = None
    tool_provider_timeout_seconds: float = 5.0
    tool_provider_retries: int = 2

    llm_api_provider: str = "openai"
    llm_api_model: str = "gpt-4o-mini"

    @property
    def is_production(self) -> bool:
        return self.environment.lower() in {"prod", "production"}

    def require_redis_url(self) -> str:
        if self.redis_url:
            return self.redis_url
        raise RuntimeError("REDIS_URL is required.")

    def require_api_key(self) -> Optional[str]:
        if self.auth_enabled and not self.api_key and not self.api_keys:
            raise RuntimeError("API_KEY or API_KEYS is required when AUTH_ENABLED=true.")
        return self.api_key


def _get_bool(name: str, default: bool = False) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


@lru_cache
def get_settings() -> Settings:
    settings = Settings(
        app_name=os.getenv("APP_NAME", "Bank Loan Copilot Python"),
        app_version=os.getenv("APP_VERSION", "1.0.0"),
        environment=os.getenv("APP_ENV", os.getenv("ENVIRONMENT", "development")),
        api_prefix=os.getenv("API_PREFIX", "/api/v1"),
        redis_url=os.getenv("REDIS_URL"),
        auth_enabled=_get_bool("AUTH_ENABLED", False),
        api_key=os.getenv("API_KEY"),
        api_keys=os.getenv("API_KEYS"),
        audit_log_path=os.getenv("AUDIT_LOG_PATH", "audit.log"),
        tool_provider=os.getenv("TOOL_PROVIDER", "mock"),
        tool_provider_base_url=os.getenv("TOOL_PROVIDER_BASE_URL"),
        tool_provider_api_key=os.getenv("TOOL_PROVIDER_API_KEY"),
        tool_provider_timeout_seconds=float(os.getenv("TOOL_PROVIDER_TIMEOUT_SECONDS", "5.0")),
        tool_provider_retries=int(os.getenv("TOOL_PROVIDER_RETRIES", "2")),
        llm_api_provider=os.getenv("LLM_API_PROVIDER", "openai"),
        llm_api_model=os.getenv("LLM_API_MODEL", "gpt-4o-mini"),
    )
    settings.require_api_key()
    return settings


def get_redis_url() -> str:
    """返回统一的 Redis URL；生产环境必须显式提供 REDIS_URL。"""
    return get_settings().require_redis_url()
