"""Archon's settings: one validated, read-once view of the environment and `.env`."""

from functools import cache
from pathlib import Path
from typing import Literal

from pydantic import (
    Field,
    NonNegativeInt,
    PositiveInt,
    SecretStr,
    ValidationInfo,
    field_validator,
)
from pydantic_settings import BaseSettings, SettingsConfigDict

type SearchMode = Literal["hybrid", "dense"]
type LogLevel = Literal["debug", "info", "warning", "error"]
type LogFormat = Literal["console", "json"]


class Settings(BaseSettings):
    """Every tunable value in Archon, read from the environment and `.env`."""

    model_config = SettingsConfigDict(
        env_prefix="ARCHON_",
        env_file=".env",
        extra="ignore",  # .env also holds variables for Docker Compose
        frozen=True,
        validate_by_name=True,  # the Langfuse fields can be set by name as well as by alias
        hide_input_in_errors=True,  # error messages never echo a value such as the secret key
    )

    books_dir: Path = Path("data/books")
    qdrant_url: str = "http://localhost:6333"
    collection_name: str = "library"
    ollama_base_url: str = "http://localhost:11434"
    chat_model: str = "qwen3.5:9b"
    # Ollama's default context (4096 tokens) truncates six sources plus a long answer.
    context_window_tokens: PositiveInt = 16384
    embedding_model: str = "BAAI/bge-m3"
    reranker_model: str = "BAAI/bge-reranker-v2-m3"
    # CPU by default: the chat model fills the 8 GB GPU.
    model_device: str = "cpu"
    chunk_max_tokens: PositiveInt = 800
    # candidate_count stays above source_count: a field validator sees only earlier fields.
    # The reranker reads each candidate in 1-2 s on CPU, so 20 candidates fit the latency budget.
    candidate_count: PositiveInt = 20
    source_count: PositiveInt = 6
    history_turns: NonNegativeInt = 4
    search_mode: SearchMode = "hybrid"
    rerank_enabled: bool = True
    judge_model: str = "qwen3.5:9b"
    api_url: str = "http://localhost:8000"
    chat_database_path: Path = Path("data/archon.db")
    # The level of Archon's own log events; outside libraries never go below warnings.
    log_level: LogLevel = "info"
    log_format: LogFormat = "console"  # json: one object per line, for a file or a log tool
    # Langfuse's own variable names, without the ARCHON_ prefix.
    langfuse_public_key: str | None = Field(default=None, validation_alias="LANGFUSE_PUBLIC_KEY")
    langfuse_secret_key: SecretStr | None = Field(
        default=None, validation_alias="LANGFUSE_SECRET_KEY"
    )
    langfuse_base_url: str = Field(
        default="http://localhost:3000", validation_alias="LANGFUSE_BASE_URL"
    )

    @field_validator("langfuse_public_key", "langfuse_secret_key", mode="before")
    @classmethod
    def _empty_key_means_no_key(cls, value: object) -> object:
        # .env.example ships the keys empty; tracing stays off until both are set.
        is_empty_key = value == ""
        if is_empty_key:
            return None
        return value

    # A field validator, not a model validator: a failing model validator puts every
    # raw input, the Langfuse secret included, into the error.
    @field_validator("source_count")
    @classmethod
    def _sources_come_from_candidates(cls, source_count: int, info: ValidationInfo) -> int:
        candidate_count = info.data.get("candidate_count")  # absent if it failed validation
        if candidate_count is None:
            return source_count
        wants_more_sources_than_candidates = source_count > candidate_count
        if wants_more_sources_than_candidates:
            message = (
                f"source_count ({source_count}) cannot exceed candidate_count ({candidate_count})"
            )
            raise ValueError(message)
        return source_count


@cache
def get_settings() -> Settings:
    """The process-wide Settings, read once. Only entry points call this; everything else
    receives values as arguments."""
    return Settings()
