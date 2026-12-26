import datetime as dt

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    database_url: str = "postgresql://api_app@127.0.0.1:5432/billing"
    redis_url: str = "redis://127.0.0.1:6379/0"
    db_pool_size: int = 10
    # The synthetic ledger is frozen in time, so "overdue" is judged against a fixed date.
    billing_as_of: dt.date = dt.date(2026, 12, 15)

    # Comma-separated, tried in order: local, openai, anthropic, simulated
    providers: str = "local"
    local_base_url: str = "http://127.0.0.1:8081/v1"
    local_model: str = "qwen3-1.7b-q4_K_M"
    openai_base_url: str = "https://api.openai.com/v1"  # or any OpenAI-compatible host
    openai_api_key: str = ""
    openai_model: str = ""
    anthropic_api_key: str = ""
    anthropic_base_url: str | None = None
    anthropic_model: str = "claude-opus-5-6"
    simulated_latency_ms: int = 0

    llm_timeout_s: float = 45
    llm_max_concurrency: int = 4
    llm_max_queue: int = 16
    llm_queue_timeout_s: float = 20
    breaker_failures: int = 3
    breaker_reset_s: float = 15

    cache_ttl_s: int = 600
    daily_token_quota: int = 5_000_000
    action_ttl_s: int = 900
    job_lease_s: int = 120
    job_max_attempts: int = 3
