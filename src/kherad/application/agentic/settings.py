"""Deployment limits; these do not grant methodological authority."""
from __future__ import annotations

from dataclasses import dataclass

from kherad.infrastructure.config import config, settings

_DEFAULTS = config().runtime.agentic


@dataclass(frozen=True)
class AgentLimits:
    max_turns: int = _DEFAULTS.max_turns
    max_assessments: int = _DEFAULTS.max_assessments
    max_seconds: float = _DEFAULTS.max_seconds
    max_tokens: int = _DEFAULTS.max_tokens
    max_context_chars: int = _DEFAULTS.max_context_chars

    def __post_init__(self) -> None:
        if not (1 <= self.max_turns <= 30 and 1 <= self.max_assessments <= 3
                and 1 <= self.max_seconds <= 7200 and 1000 <= self.max_tokens <= 200000
                and 4000 <= self.max_context_chars <= 200000):
            raise ValueError("agent limits are outside supported bounds")

    @classmethod
    def from_env(cls) -> AgentLimits:
        chosen = settings().agentic
        return cls(max_turns=chosen.max_turns, max_assessments=chosen.max_assessments,
                   max_seconds=chosen.max_seconds, max_tokens=chosen.max_tokens,
                   max_context_chars=chosen.max_context_chars)
