from functools import cache
from pathlib import Path
from typing import Literal, Self

from pydantic import Field, NonNegativeInt, PositiveInt, SecretStr, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

type SearchMode = Literal["hybrid", "dense"]


class Settings(BaseSettings):
    """Every tunable value in Archon, read from the environment and `.env`."""

    model_config = SettingsConfigDict(
        env_prefix="ARCHON_",
        env_file=".env",
        extra="ignore",  # .env also holds variables for Docker Compose
        frozen=True,
        validate_by_name=True,  # the Langfuse fields can be set by name as well as by alias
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
    candidate_count: PositiveInt = 50
    source_count: PositiveInt = 6
    history_turns: NonNegativeInt = 4
    search_mode: SearchMode = "hybrid"
    rerank_enabled: bool = True
    judge_model: str = "qwen3.5:9b"
    api_url: str = "http://localhost:8000"
    # Langfuse's own variable names, without the ARCHON_ prefix.
    langfuse_public_key: str | None = Field(default=None, validation_alias="LANGFUSE_PUBLIC_KEY")
    langfuse_secret_key: SecretStr | None = Field(
        default=None, validation_alias="LANGFUSE_SECRET_KEY"
    )
    langfuse_host: str = Field(default="http://localhost:3000", validation_alias="LANGFUSE_HOST")

    @field_validator("langfuse_public_key", "langfuse_secret_key", mode="before")
    @classmethod
    def _empty_key_means_no_key(cls, value: object) -> object:
        # .env.example ships the keys empty; tracing stays off until both are set.
        return value or None

    @model_validator(mode="after")
    def _sources_come_from_candidates(self) -> Self:
        if self.source_count > self.candidate_count:
            message = (
                f"source_count ({self.source_count}) cannot exceed "
                f"candidate_count ({self.candidate_count})"
            )
            raise ValueError(message)
        return self


@cache
def get_settings() -> Settings:
    return Settings()
