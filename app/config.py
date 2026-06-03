"""Application configuration via Pydantic Settings.

All configuration is loaded from environment variables or a .env file.
See .env.example for the full list of supported variables.
"""

from __future__ import annotations

from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Global application settings, loaded from environment variables."""

    # --- LLM API Configuration -----------------------------------------------
    llm_api_provider: Literal["openai", "groq", "together", "mistral", "custom"] = "openai"
    llm_api_key: str = ""
    llm_api_base_url: str = "https://api.openai.com/v1"
    llm_model_name: str = "gpt-4o-mini"
    llm_max_tokens: int = 2048
    llm_temperature: float = 0.3

    # --- RAG & Vector Store ---------------------------------------------------
    chroma_host: str = "chromadb"
    chroma_port: int = 8300
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"

    # --- External Search APIs -------------------------------------------------
    semantic_scholar_api_key: str | None = None

    # --- Agent Configuration --------------------------------------------------
    critic_threshold: float = 7.0
    max_iterations: int = 3

    # --- Observability --------------------------------------------------------
    log_level: str = "INFO"
    log_format: Literal["json", "console"] = "json"

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
    )


def get_settings() -> Settings:
    """Create and return a Settings instance (cached at module level)."""
    return Settings()
