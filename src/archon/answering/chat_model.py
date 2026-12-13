"""The chat model that condenses follow-ups and writes answers, served by Ollama. The rest of the
code sees only LangChain's `BaseChatModel`, so another provider can replace Ollama here alone."""

from http import HTTPStatus
from typing import TYPE_CHECKING

import httpx
from langchain_ollama import ChatOllama
from ollama import ResponseError

if TYPE_CHECKING:
    from langchain_core.language_models import BaseChatModel

# Low enough to keep answers close to the sources, high enough to read naturally.
ANSWER_TEMPERATURE = 0.2


def build_chat_model(
    model_name: str, base_url: str, context_window_tokens: int, temperature: float
) -> BaseChatModel:
    """The chat model, with thinking off. Building it contacts nothing: a model that is not pulled
    fails at its first call."""
    return ChatOllama(
        model=model_name,
        base_url=base_url,
        # False turns Qwen3.5's thinking off; None would leave <think> tags in the answer text.
        reasoning=False,
        # The only limit. No `num_predict`: Ollama then sets no token cap, so a long answer is
        # never cut short.
        num_ctx=context_window_tokens,
        temperature=temperature,
    )


def chat_model_failure_message(error: Exception, model_name: str, base_url: str) -> str | None:
    """A sentence telling the owner how to fix a failed chat-model call, or None when the failure
    is not one Ollama is known to cause."""
    # The Ollama client turns a refused connection into the built-in ConnectionError, except on
    # the streaming path every ChatOllama call takes, which lets httpx's ConnectError through.
    is_ollama_down = isinstance(error, ConnectionError | httpx.ConnectError)
    if is_ollama_down:
        return f"Ollama is not reachable at {base_url}; start it with: ollama serve"
    is_model_not_pulled = (
        isinstance(error, ResponseError) and error.status_code == HTTPStatus.NOT_FOUND
    )
    if is_model_not_pulled:
        return f"Model {model_name} is not pulled; run: ollama pull {model_name}"
    return None
