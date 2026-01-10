# ============================================================
# src/core/config.py
# Application Configuration
# ============================================================

from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application settings from environment variables."""

    # App
    DEBUG: bool = False
    LOG_LEVEL: str = "INFO"

    # Server
    HOST: str = "0.0.0.0"
    PORT: int = 8000

    # Gemini (for LLM and embeddings)
    GEMINI_API_KEY: str = ""
    GEMINI_CHAT_MODEL: str = "gemini-2.0-flash"
    GEMINI_EMBED_MODEL: str = "models/gemini-embedding-exp-03-07"

    # Database
    DATABASE_URL: str = "postgresql+asyncpg://postgres:password@localhost:5432/kozoflow"

    # Pinecone (optional)
    PINECONE_API_KEY: str | None = None
    PINECONE_INDEX_NAME: str = "kozoflow-cv"

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=True,
        extra="ignore",
    )

    @property
    def is_pinecone_enabled(self) -> bool:
        """Check if Pinecone is configured."""
        return bool(self.PINECONE_API_KEY and len(self.PINECONE_API_KEY) > 10)


@lru_cache
def get_settings() -> Settings:
    """Get cached settings."""
    return Settings()
