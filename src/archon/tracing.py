"""Langfuse tracing: the callbacks that turn each answered question into one trace, with a span
per step. Only this module imports Langfuse."""

from functools import cache
from typing import TYPE_CHECKING

from langfuse import Langfuse
from langfuse.langchain import CallbackHandler

if TYPE_CHECKING:
    from langchain_core.callbacks import BaseCallbackHandler
    from pydantic import SecretStr


def tracing_callbacks(
    public_key: str | None, secret_key: SecretStr | None, base_url: str
) -> list[BaseCallbackHandler]:
    """Callbacks that send traces to the Langfuse server at `base_url`; none while either key is
    unset, so tracing stays off until it is configured."""
    has_both_keys = public_key is not None and secret_key is not None
    if not has_both_keys:
        return []
    _start_langfuse_client_once(public_key, secret_key.get_secret_value(), base_url)
    # The handler finds the client started above by its public key.
    return [CallbackHandler(public_key=public_key)]


@cache  # one client per process: it owns the background thread that sends the spans
def _start_langfuse_client_once(public_key: str, secret_key: str, base_url: str) -> None:
    Langfuse(public_key=public_key, secret_key=secret_key, base_url=base_url)
