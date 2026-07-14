from __future__ import annotations

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class LLMServiceConfig(BaseSettings):
    model_config = SettingsConfigDict(
        env_file='.env',
        env_file_encoding='utf-8',
        extra='ignore',
    )

    # Core
    service_name: str = 'llm-service'
    service_port: int = 8008

    # Integrations
    redis_url: str = Field(default='redis://localhost:6379/0', alias='REDIS_URL')
    pg_connection_string: str = Field(
        default='postgresql://postgres:postgres@localhost:5432/itams',
        alias='PG_CONNECTION_STRING',
    )

    asset_service_url: str = Field(default='http://localhost:8001', alias='ASSET_SERVICE_URL')
    inventory_service_url: str = Field(default='http://localhost:8005', alias='INVENTORY_SERVICE_URL')
    tracking_service_url: str = Field(default='http://localhost:8004', alias='TRACKING_SERVICE_URL')

    # Providers
    openai_api_key: str | None = Field(default=None, alias='OPENAI_API_KEY')
    anthropic_api_key: str | None = Field(default=None, alias='ANTHROPIC_API_KEY')
    google_api_key: str | None = Field(default=None, alias='GOOGLE_API_KEY')
    ollama_base_url: str = Field(default='http://localhost:11434', alias='OLLAMA_BASE_URL')

    # Runtime
    request_timeout_seconds: float = 30.0
