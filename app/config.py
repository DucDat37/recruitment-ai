"""Settings read from environment variables and the optional ``.env`` file in the working directory."""

from __future__ import annotations

from functools import lru_cache
from typing import Optional

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """All configuration of the worker. Variable names are the upper-case field names (``DB_HOST``...)."""

    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    # MySQL shared with recruitment-be
    db_host: str = "localhost"
    db_port: int = Field(default=3306, gt=0)
    db_name: str = "recruitment_db"
    db_username: str = "root"
    db_password: SecretStr

    # Cloudinary, where recruitment-be stores resume files
    cloudinary_url: Optional[SecretStr] = None

    # Local LLM served by Ollama
    ollama_url: str = "http://localhost:11434"
    llm_model: str = "qwen3:8b"
    llm_num_ctx: int = Field(default=8192, gt=0)
    llm_timeout_seconds: float = Field(default=600, gt=0)

    # Vector store and embedding model
    qdrant_url: str = "http://localhost:6333"
    embedding_model: str = "intfloat/multilingual-e5-base"

    # Worker loop
    poll_interval_seconds: float = Field(default=3, gt=0)
    stale_job_minutes: int = Field(default=15, gt=0)
    max_text_chars: int = Field(default=15000, gt=0)

    # Matching (phase 7): score = alpha * skill score + (1 - alpha) * semantic score, see docs/plan-giai-doan-7.md
    match_alpha: float = Field(default=0.8, ge=0, le=1)
    match_low: float = 0.75
    match_high: float = 0.92
    match_optional_skill_factor: float = Field(default=0.5, ge=0)


@lru_cache
def get_settings() -> Settings:
    """The settings, read once per process."""
    return Settings()
