import httpx
import pytest
from langchain_core.language_models import BaseChatModel
from langchain_ollama import ChatOllama

from archon.answering.chat_model import ANSWER_TEMPERATURE, build_chat_model
from archon.settings import Settings

UNUSED_URL = "http://localhost:1"  # nothing listens here, so building must not contact Ollama
PROBE_TIMEOUT_SECONDS = 1.0
CONTEXT_WINDOW_TOKENS = 16384
SMALL_CONTEXT_WINDOW_TOKENS = 4096


def test_chat_model_has_reasoning_off_and_context_window() -> None:
    model = build_chat_model("qwen3.5:9b", UNUSED_URL, CONTEXT_WINDOW_TOKENS)

    assert isinstance(model, BaseChatModel)
    assert isinstance(model, ChatOllama)
    assert model.reasoning is False
    assert model.num_ctx == CONTEXT_WINDOW_TOKENS
    assert model.temperature == ANSWER_TEMPERATURE
    assert model.model == "qwen3.5:9b"
    assert model.base_url == UNUSED_URL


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
        settings.chat_model, settings.ollama_base_url, SMALL_CONTEXT_WINDOW_TOKENS
    )


@pytest.mark.integration
def test_real_chat_model_answers_without_thinking(chat_model: BaseChatModel) -> None:
    reply = chat_model.invoke("Name one consensus algorithm. Reply in one short sentence.")

    assert str(reply.content).strip()
    assert "<think>" not in str(reply.content)
    assert "reasoning_content" not in reply.additional_kwargs
