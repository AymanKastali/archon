import httpx
import pytest
from langchain_core.language_models import BaseChatModel
from langchain_ollama import ChatOllama
from ollama import ResponseError

from archon.answering.chat_model import (
    ANSWER_TEMPERATURE,
    build_chat_model,
    chat_model_failure_message,
)
from archon.settings import Settings

UNUSED_URL = "http://localhost:1"  # nothing listens here, so building must not contact Ollama
PROBE_TIMEOUT_SECONDS = 1.0
CONTEXT_WINDOW_TOKENS = 16384
SMALL_CONTEXT_WINDOW_TOKENS = 4096


def test_build_chat_model_uses_given_temperature() -> None:
    model = build_chat_model("qwen3.5:9b", UNUSED_URL, CONTEXT_WINDOW_TOKENS, temperature=0.0)

    assert isinstance(model, ChatOllama)
    assert model.temperature == 0.0


def test_chat_model_has_reasoning_off_and_context_window() -> None:
    model = build_chat_model("qwen3.5:9b", UNUSED_URL, CONTEXT_WINDOW_TOKENS, ANSWER_TEMPERATURE)

    assert isinstance(model, BaseChatModel)
    assert isinstance(model, ChatOllama)
    assert model.reasoning is False
    assert model.num_ctx == CONTEXT_WINDOW_TOKENS
    assert model.temperature == ANSWER_TEMPERATURE
    assert model.model == "qwen3.5:9b"
    assert model.base_url == UNUSED_URL


@pytest.mark.parametrize(
    ("error", "message"),
    [
        (
            ConnectionError("Failed to connect to Ollama."),
            f"Ollama is not reachable at {UNUSED_URL}; start it with: make services",
        ),
        (
            httpx.ConnectError("All connection attempts failed"),
            f"Ollama is not reachable at {UNUSED_URL}; start it with: make services",
        ),
        (
            ResponseError("model 'qwen3.5:9b' not found", 404),
            "Model qwen3.5:9b is not pulled; pull it with: make services",
        ),
    ],
    ids=["ollama_down", "ollama_down_while_streaming", "model_not_pulled"],
)
def test_failure_message_names_ollama_cause(error: Exception, message: str) -> None:
    assert chat_model_failure_message(error, "qwen3.5:9b", UNUSED_URL) == message


@pytest.mark.parametrize(
    "error",
    [ValueError("bad"), ResponseError("server error", 500)],
    ids=["other_error", "other_ollama_status"],
)
def test_failure_message_ignores_other_errors(error: Exception) -> None:
    assert chat_model_failure_message(error, "qwen3.5:9b", UNUSED_URL) is None


@pytest.fixture
def chat_model() -> BaseChatModel:
    settings = Settings(_env_file=None)
    try:
        response = httpx.get(f"{settings.ollama_base_url}/api/tags", timeout=PROBE_TIMEOUT_SECONDS)
    except httpx.HTTPError:
        pytest.skip(f"Ollama is not reachable at {settings.ollama_base_url}")
    pulled_models = {model["name"] for model in response.json().get("models", [])}
    if settings.chat_model not in pulled_models:
        pytest.skip(f"{settings.chat_model} is not pulled in Ollama")
    return build_chat_model(
        settings.chat_model,
        settings.ollama_base_url,
        SMALL_CONTEXT_WINDOW_TOKENS,
        ANSWER_TEMPERATURE,
    )


@pytest.mark.integration
def test_real_chat_model_answers_without_thinking(chat_model: BaseChatModel) -> None:
    reply = chat_model.invoke("Name one consensus algorithm. Reply in one short sentence.")

    assert str(reply.content).strip()
    assert "<think>" not in str(reply.content)
    assert "reasoning_content" not in reply.additional_kwargs
