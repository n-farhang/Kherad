"""One JSON answer from a Claude model through the Anthropic Messages API.

The evaluators speak in chat-completions messages -- a system message and one
or more user messages -- and this translates one call of that shape. Kept to
the transport: retrying, JSON extraction and usage accounting stay in
``LLMClient``, the same for every provider.

Two choices that are deliberate:

* **Adaptive thinking on the reasoning models, no sampling temperature.** The
  current Claude models decide for themselves how long to think and refuse a
  temperature; ``reasoning_effort`` becomes ``output_config.effort``.
* **No server-side model fallback.** The API can re-run a declined request on
  another model inside the same call. Here that would put one model's name on
  another model's judgement and make three screeners' independence a statement
  about nothing, so a refusal is reported as a refusal.
"""
from __future__ import annotations

from typing import Any

from kherad.infrastructure.llm import LLMRefusedError, LLMSettings, LLMTruncatedError


def make_client(settings: LLMSettings) -> Any:
    try:
        import anthropic
    except ImportError as exc:  # pragma: no cover - depends on environment
        raise RuntimeError("the 'anthropic' package is required for Claude models: pip install anthropic") from exc
    # max_retries=0: LLMClient owns retrying, and two layers of it multiply.
    return anthropic.Anthropic(api_key=settings.api_key, timeout=settings.timeout, max_retries=0)


def request(messages: list[dict[str, str]], settings: LLMSettings) -> dict[str, Any]:
    """The ``messages.create`` arguments for one chat-shaped call."""
    system = "\n\n".join(m["content"] for m in messages if m["role"] == "system")
    turns = [{"role": m["role"], "content": m["content"]} for m in messages if m["role"] != "system"]
    kwargs: dict[str, Any] = {"model": settings.model, "max_tokens": settings.max_output_tokens,
                              "messages": turns}
    if system:
        kwargs["system"] = system
    if settings.reasoning:
        kwargs["thinking"] = {"type": "adaptive"}
        if settings.reasoning_effort:
            kwargs["output_config"] = {"effort": settings.reasoning_effort}
    else:
        kwargs["temperature"] = settings.temperature
    return kwargs


def answer_text(response: Any) -> str:
    """The text blocks of a response; thinking blocks are the model's, not the answer."""
    return "".join(getattr(block, "text", "") for block in getattr(response, "content", None) or []
                   if getattr(block, "type", None) == "text")


def complete(client: Any, messages: list[dict[str, str]], settings: LLMSettings) -> tuple[str, Any]:
    response = client.messages.create(**request(messages, settings))
    content = answer_text(response)
    stop = getattr(response, "stop_reason", None)
    if stop == "refusal":
        details = getattr(response, "stop_details", None)
        category = getattr(details, "category", None)
        raise LLMRefusedError(f"{settings.ref} declined to answer"
                              f"{f' ({category})' if category else ''}; nothing was recorded for this call")
    if stop == "max_tokens":
        used = getattr(getattr(response, "usage", None), "output_tokens", None)
        # Thinking counts against max_tokens, so an empty answer here means the
        # whole allowance went on deliberation.
        raise LLMTruncatedError(
            f"the model reached its output budget of {settings.max_output_tokens} tokens "
            f"({used} generated) and its answer was cut off"
            f"{' before it produced any output at all' if not content.strip() else ''}. "
            f"Raise it with KHERAD_LLM_MAX_OUTPUT_TOKENS.")
    return content, response
