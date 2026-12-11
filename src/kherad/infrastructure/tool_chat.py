"""One native function-calling turn; scheduling and persistence belong to the application."""
from __future__ import annotations

from typing import Any

from kherad.infrastructure.llm import LLMSettings


class ToolCallingClient:
    def __init__(self, settings: LLMSettings, transport: Any = None) -> None:
        self.settings = settings
        self.transport = transport
        self._client: Any = None

    def turn(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]], *,
             timeout: float, max_tokens: int) -> dict[str, Any]:
        """Return a message and usage without executing tools or silently retrying."""
        if self.transport is not None:
            return self.transport(messages, tools, timeout, max_tokens)
        if self._client is None:
            from openai import OpenAI
            self._client = OpenAI(base_url=self.settings.base_url, api_key=self.settings.api_key, max_retries=0)
        extra = {k: v for k, v in self.settings.extra.items()
                 if k not in {"messages", "tools", "tool_choice", "parallel_tool_calls", "response_format",
                              "model", "timeout", "max_tokens", "max_output_tokens", "temperature"}}
        response = self._client.chat.completions.create(
            model=self.settings.model, messages=messages, tools=tools, tool_choice="required",
            parallel_tool_calls=False, temperature=self.settings.temperature,
            max_tokens=min(max_tokens, self.settings.max_output_tokens), timeout=timeout, **extra)
        if not response.choices or response.choices[0].finish_reason == "length":
            raise ValueError("agent tool response was empty or truncated")
        if response.choices[0].finish_reason is None:
            # A server that cuts a reply off can still answer 200 -- Ollama does when
            # its runner stops before the final event, and OpenRouter reports late
            # failures inside a 200 -- and the missing reason is then the only sign.
            # A server that never sets one fails here on every call, so say that too.
            raise ValueError("the agent's reply has no finish reason: it may have been cut off, or the model server "
                             "does not follow the OpenAI response format")
        return {"message": response.choices[0].message.model_dump(exclude_none=True),
                "tokens": getattr(response.usage, "total_tokens", 0) or 0, "served_model": response.model}
