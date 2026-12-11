"""Which model each model-backed role of a review runs on.

A review names its models in ``screening_policy``, one slot per role: three
screening evaluators, three full-text eligibility evaluators, and one each for
extraction, risk of bias, synthesis, the search strategist and the supervisory
planner. Any slot can name a different provider, so the three screeners can be
three model families -- which is what makes their agreement evidence rather
than one opinion repeated.

A slot holds a *model reference*: ``provider:model`` for a hosted provider
(``anthropic:claude-opus-5``, ``openai:gpt-5.5``) and a bare name for the
deployment's own OpenAI-compatible endpoint (``muse-glimmer-spec:latest``).
A bare name whose text before the first colon is not a provider stays a bare
name, which is how every review saved before providers existed keeps reading
the same way: an Ollama tag carries a colon too.

Pure rules, no I/O: whether a provider has a key is the infrastructure's
question, not this module's.
"""
from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from typing import Any


class ModelProvider(StrEnum):
    """Who serves a model. A closed set: each speaks its own API, and the client is written against each.

    Its label, address and key variable are in ``infrastructure/config/defaults.yaml``.
    """

    #: The deployment's own endpoint (Ollama, vLLM, LM Studio...), configured by
    #: KHERAD_LLM_BASE_URL. A bare model name means this provider.
    LOCAL = "local"
    #: An OpenAI-compatible gateway run on this machine, in front of models served elsewhere.
    NINEROUTER = "9router"
    OPENAI = "openai"
    ANTHROPIC = "anthropic"
    GOOGLE = "google"
    OPENROUTER = "openrouter"


LOCAL = ModelProvider.LOCAL
#: Every provider a reference may name, as stored. Order is the order the UI lists them.
PROVIDERS = tuple(provider.value for provider in ModelProvider)

#: The one-model slots, by the policy key that stores them.
SINGLE_SLOTS = ("default_model", "extraction_model", "risk_bias_model", "risk_bias_second_model", "synthesis_model",
                "search_model", "planner_model")
#: The three-evaluator slots.
TRIPLE_SLOTS = ("models", "eligibility_models")
MODEL_SETTINGS = frozenset(SINGLE_SLOTS + TRIPLE_SLOTS)


def parse_model_ref(ref: str) -> tuple[str, str]:
    """``(provider, model)`` for a reference; a bare name is the local endpoint's."""
    text = str(ref or "").strip()
    head, sep, tail = text.partition(":")
    if sep and head.strip().lower() in PROVIDERS and tail.strip():
        return head.strip().lower(), tail.strip()
    return LOCAL, text


def model_ref(provider: str, model: str) -> str:
    """The canonical reference: bare for the local endpoint, prefixed otherwise."""
    return model if provider == LOCAL else f"{provider}:{model}"


def normalise_ref(ref: str) -> str:
    provider, model = parse_model_ref(ref)
    return model_ref(provider, model)


def is_hosted(ref: str | None) -> bool:
    return bool(ref) and parse_model_ref(str(ref))[0] != LOCAL


@dataclass(frozen=True)
class ModelSlots:
    """Every role's model, after the fallbacks are applied."""

    default: str | None
    screening: tuple[str, ...] | None
    eligibility: tuple[str, ...] | None
    extraction: str | None
    risk_bias: str | None
    synthesis: str | None
    search: str | None
    #: ``None`` means no per-review planner: the deployment's, if it has one.
    planner: str | None
    #: The second risk-of-bias assessor, judging independently of the first.
    #: ``None`` when no model other than the first is available: the same model
    #: asked twice is one opinion, not two.
    risk_bias_second: str | None = None

    def all_refs(self) -> list[str]:
        refs = [self.default, self.extraction, self.risk_bias, self.risk_bias_second, self.synthesis, self.search,
                self.planner]
        refs += list(self.screening or ()) + list(self.eligibility or ())
        return [ref for ref in refs if ref]

    def uses_hosted(self) -> bool:
        return any(is_hosted(ref) for ref in self.all_refs())


def _triple(value: Any) -> tuple[str, ...] | None:
    if isinstance(value, list) and len(value) == 3 and all(isinstance(m, str) and m.strip() for m in value):
        return tuple(normalise_ref(m) for m in value)
    return None


def _single(value: Any) -> str | None:
    return normalise_ref(value) if isinstance(value, str) and value.strip() else None


def resolve_slots(policy: dict[str, Any] | None, fallback: str | None = None) -> ModelSlots:
    """Fill every role from the policy, falling back the way reviews always have.

    ``fallback`` is the deployment's model (KHERAD_LLM_MODEL). Unset screening
    slots run on the review's default model, or the deployment's. Unset
    eligibility slots run on the screening models. Every other unset role runs
    on the review's default, or on the first screening model -- the rule from
    before a review could name a default, kept so an existing review's
    extraction does not move to another model on upgrade.
    """
    policy = policy or {}
    default = _single(policy.get("default_model"))
    base = default or (normalise_ref(fallback) if fallback else None)
    screening = _triple(policy.get("models")) or ((base,) * 3 if base else None)
    eligibility = _triple(policy.get("eligibility_models")) or screening
    single = default or (screening[0] if screening else None)
    return ModelSlots(
        default=default or single,
        screening=screening,
        eligibility=eligibility,
        extraction=_single(policy.get("extraction_model")) or single,
        risk_bias=_single(policy.get("risk_bias_model")) or single,
        synthesis=_single(policy.get("synthesis_model")) or single,
        search=_single(policy.get("search_model")) or single,
        planner=_single(policy.get("planner_model")),
        risk_bias_second=_second(_single(policy.get("risk_bias_second_model")),
                                 _single(policy.get("risk_bias_model")) or single, screening),
    )


def _second(named: str | None, first: str | None, screening: tuple[str, ...] | None) -> str | None:
    """The second risk-of-bias assessor: the one named, else the first screening model that is not the first.

    Risk of bias is assessed independently by at least two people (Cochrane
    Handbook ch. 7). Unnamed, the second is drawn from the screening models the
    review already chose -- no new provider, no new place a paper is sent --
    and is left out where none differs from the first assessor's model.
    """
    if named:
        return named if named != first else None
    return next((ref for ref in screening or () if ref != first), None)
