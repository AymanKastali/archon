from pathlib import Path

import pytest
from pydantic import ValidationError

from archon.settings import Settings, get_settings

DEFAULTS = [
    ("books_dir", Path("data/books")),
    ("qdrant_url", "http://localhost:6333"),
    ("collection_name", "library"),
    ("ollama_base_url", "http://localhost:11434"),
    ("chat_model", "qwen3.5:9b"),
    ("context_window_tokens", 16384),
    ("embedding_model", "BAAI/bge-m3"),
    ("reranker_model", "BAAI/bge-reranker-v2-m3"),
    ("model_device", "cpu"),
    ("chunk_max_tokens", 800),
    ("candidate_count", 20),
    ("source_count", 6),
    ("history_turns", 4),
    ("search_mode", "hybrid"),
    ("rerank_enabled", True),
    ("judge_model", "qwen3.5:9b"),
    ("api_url", "http://localhost:8000"),
    ("chat_database_path", Path("data/archon.db")),
    ("log_level", "info"),
    ("log_format", "console"),
    ("langfuse_public_key", None),
    ("langfuse_secret_key", None),
    ("langfuse_base_url", "http://localhost:3000"),
]


@pytest.mark.parametrize(("field", "expected"), DEFAULTS)
def test_defaults_match_spec(field: str, expected: object) -> None:
    assert getattr(Settings(_env_file=None), field) == expected


def test_every_field_has_a_default_under_test() -> None:
    assert {field for field, _ in DEFAULTS} == set(Settings.model_fields)


@pytest.mark.parametrize("false_text", ["false", "False", "0"])
def test_environment_overrides_defaults(monkeypatch: pytest.MonkeyPatch, false_text: str) -> None:
    monkeypatch.setenv("ARCHON_SEARCH_MODE", "dense")
    monkeypatch.setenv("ARCHON_RERANK_ENABLED", false_text)
    monkeypatch.setenv("ARCHON_CANDIDATE_COUNT", "30")
    settings = Settings(_env_file=None)
    assert settings.search_mode == "dense"
    assert settings.rerank_enabled is False
    assert settings.candidate_count == 30


def test_langfuse_keys_are_read_without_prefix(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LANGFUSE_PUBLIC_KEY", "pk-test")
    monkeypatch.setenv("LANGFUSE_SECRET_KEY", "sk-test")
    settings = Settings(_env_file=None)
    assert settings.langfuse_public_key == "pk-test"
    assert settings.langfuse_secret_key is not None
    assert settings.langfuse_secret_key.get_secret_value() == "sk-test"


def test_empty_langfuse_keys_mean_tracing_is_off(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LANGFUSE_PUBLIC_KEY", "")
    monkeypatch.setenv("LANGFUSE_SECRET_KEY", "")
    settings = Settings(_env_file=None)
    assert settings.langfuse_public_key is None
    assert settings.langfuse_secret_key is None


def test_secret_key_is_hidden_when_printed(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LANGFUSE_SECRET_KEY", "sk-very-secret")
    settings = Settings(_env_file=None)
    for text in (repr(settings), str(settings), str(settings.model_dump())):
        assert "sk-very-secret" not in text


@pytest.mark.parametrize(
    ("variable", "bad_value"),
    [("ARCHON_SEARCH_MODE", "sparse"), ("ARCHON_SOURCE_COUNT", "60")],
)
def test_secret_key_is_hidden_in_validation_errors(
    monkeypatch: pytest.MonkeyPatch, variable: str, bad_value: str
) -> None:
    monkeypatch.setenv("LANGFUSE_SECRET_KEY", "sk-very-secret")
    monkeypatch.setenv(variable, bad_value)
    with pytest.raises(ValidationError) as error:
        Settings(_env_file=None)
    assert "sk-very-secret" not in str(error.value)
    assert "sk-very-secret" not in str(error.value.errors())


def test_tests_run_outside_the_repository_so_its_dotenv_file_is_never_read() -> None:
    repository_root = Path(__file__).parent.parent
    assert Path.cwd() != repository_root


def test_unknown_search_mode_is_rejected(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ARCHON_SEARCH_MODE", "sparse")
    with pytest.raises(ValidationError, match="search_mode"):
        Settings(_env_file=None)


@pytest.mark.parametrize(("field", "value"), [("log_level", "verbose"), ("log_format", "xml")])
def test_unknown_logging_choice_is_rejected(
    monkeypatch: pytest.MonkeyPatch, field: str, value: str
) -> None:
    monkeypatch.setenv(f"ARCHON_{field.upper()}", value)
    with pytest.raises(ValidationError, match=field):
        Settings(_env_file=None)


@pytest.mark.parametrize(
    "field", ["candidate_count", "source_count", "chunk_max_tokens", "context_window_tokens"]
)
def test_counts_must_be_positive(field: str) -> None:
    with pytest.raises(ValidationError, match=field):
        Settings(_env_file=None, **{field: 0})


def test_history_turns_may_be_zero() -> None:
    assert Settings(_env_file=None, history_turns=0).history_turns == 0


def test_source_count_cannot_exceed_candidate_count() -> None:
    with pytest.raises(ValidationError) as error:
        Settings(_env_file=None, candidate_count=50, source_count=60)
    assert "source_count" in str(error.value)
    assert "candidate_count" in str(error.value)


def test_settings_are_immutable() -> None:
    settings = Settings(_env_file=None)
    with pytest.raises(ValidationError):
        settings.search_mode = "dense"


def test_variant_copy_changes_only_the_update() -> None:
    settings = Settings(_env_file=None)
    variant = settings.model_copy(update={"search_mode": "dense"})
    assert variant.search_mode == "dense"
    unchanged = {"exclude": {"search_mode"}}
    assert variant.model_dump(**unchanged) == settings.model_dump(**unchanged)


def test_get_settings_returns_one_shared_instance() -> None:
    assert get_settings() is get_settings()


ENV_EXAMPLE = Path(__file__).parent.parent / ".env.example"


COMPOSE_FILE = ENV_EXAMPLE.parent / "compose.yaml"
COMPOSE_BLOCK_MARKER = "# compose"
# Read by Compose itself, not substituted into compose.yaml.
COMPOSE_OWN_KEYS = {"COMPOSE_PROFILES"}


def env_example_keys() -> tuple[list[str], list[str]]:
    """The keys above the compose block (Archon's settings) and the keys in it."""
    lines = ENV_EXAMPLE.read_text().splitlines()
    marker_line = next(
        index for index, line in enumerate(lines) if line.startswith(COMPOSE_BLOCK_MARKER)
    )
    return _keys_in(lines[:marker_line]), _keys_in(lines[marker_line:])


def _keys_in(lines: list[str]) -> list[str]:
    return [line.split("=", 1)[0] for line in lines if "=" in line and not line.startswith("#")]


def test_env_example_documents_every_field() -> None:
    settings_keys, _ = env_example_keys()
    expected = [
        field.validation_alias or f"ARCHON_{name.upper()}"
        for name, field in Settings.model_fields.items()
    ]
    assert settings_keys == expected  # same keys, same order as the fields


def test_env_example_compose_keys_are_used_by_compose() -> None:
    _, compose_keys = env_example_keys()
    compose_file = COMPOSE_FILE.read_text()
    assert compose_keys
    unused = [key for key in compose_keys if f"${{{key}:-" not in compose_file]
    assert [key for key in unused if key not in COMPOSE_OWN_KEYS] == []
