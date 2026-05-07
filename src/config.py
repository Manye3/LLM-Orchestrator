"""Application configuration loaded from environment variables."""

from pydantic_settings import BaseSettings
from pydantic import Field
from typing import Optional


class Settings(BaseSettings):
    """Central configuration — every value comes from env vars or .env file."""

    # --- LLM ---
    openai_api_key: str = Field(default="sk-mock", description="OpenAI API key")
    model_name: str = Field(default="gpt-4o-mini", description="LLM model name")
    mock_llm: bool = Field(default=True, description="Use mock LLM for demo mode")

    # --- Database ---
    database_url: str = Field(
        default="postgresql+asyncpg://postgres:postgres@db:5432/orchestrator"
    )
    postgres_user: str = "postgres"
    postgres_password: str = "postgres"
    postgres_db: str = "orchestrator"

    # --- Redis ---
    redis_url: str = Field(default="redis://redis:6379/0")

    # --- API ---
    api_host: str = "0.0.0.0"
    api_port: int = 8000
    log_level: str = "INFO"

    # --- Agent Context Budgets (tokens) ---
    orchestrator_budget: int = 4000
    decomposition_budget: int = 2000
    retrieval_budget: int = 3000
    critique_budget: int = 2000
    synthesis_budget: int = 3000
    compression_budget: int = 1500
    meta_budget: int = 2000

    model_config = {"env_file": ".env", "env_file_encoding": "utf-8", "extra": "ignore"}


settings = Settings()
