"""
Type-safe configuration loaded from environment variables (or a local .env).
"""
from __future__ import annotations

from functools import lru_cache
from typing import Optional

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application settings, validated at startup."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # LLM provider
    openai_api_key: str = Field(default="", validation_alias="OPENAI_API_KEY")
    openai_chat_model: str = Field(default="gpt-4o-mini", validation_alias="OPENAI_CHAT_MODEL")
    openai_embedding_model: str = Field(
        default="text-embedding-3-small", validation_alias="OPENAI_EMBEDDING_MODEL"
    )

    # Web search provider (Tavily)
    tavily_api_key: str = Field(default="", validation_alias="TAVILY_API_KEY")

    # Vector DB (Chroma): remote server if CHROMA_HOST is set, else local disk
    chroma_host: Optional[str] = Field(default=None, validation_alias="CHROMA_HOST")
    chroma_port: int = Field(default=8000, validation_alias="CHROMA_PORT")
    chroma_persist_dir: str = Field(default="./chroma_data", validation_alias="CHROMA_PERSIST_DIR")
    chroma_collection_name: str = Field(
        default="crag_documents", validation_alias="CHROMA_COLLECTION_NAME"
    )

    # Retrieval / ingestion tuning
    retriever_top_k: int = Field(default=4, validation_alias="RETRIEVER_TOP_K")
    web_search_max_results: int = Field(default=3, validation_alias="WEB_SEARCH_MAX_RESULTS")
    chunk_size: int = Field(default=1000, validation_alias="CHUNK_SIZE")
    chunk_overlap: int = Field(default=150, validation_alias="CHUNK_OVERLAP")
    grading_max_workers: int = Field(default=4, validation_alias="GRADING_MAX_WORKERS")

    # Server
    app_host: str = Field(default="0.0.0.0", validation_alias="APP_HOST")
    app_port: int = Field(default=8080, validation_alias="APP_PORT")
    log_level: str = Field(default="INFO", validation_alias="LOG_LEVEL")


@lru_cache
def get_settings() -> Settings:
    """Return a process-wide memoized Settings instance."""
    return Settings()
