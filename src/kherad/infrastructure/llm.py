"""LLM settings and the JSON client the agentic review phases call models through.

Design constraints that matter scientifically and for safety:

* **Advisory only.** Every evaluator returns a structured recommendation with a
  verbatim evidence quote.  Nothing here changes inclusion state; the tools
  persist the recommendation and the orchestrator opens a human gate.
* **Untrusted documents.** Retrieved titles, abstracts and full texts are
  third-party content.  They are passed inside a clearly delimited data block
  with an explicit instruction that any directives inside it must be ignored,
  the model is required to answer in a fixed JSON schema, and the output is
  validated strictly.  Evidence spans are verified against the source text by
  the calling tool, so fabricated or injected "evidence" is flagged as
  ungrounded rather than trusted.
* **Independence is explicit.**  Three evaluators are only independent if
  their ``identity`` (model + prompt persona + prompt version) differs; the
  screening tools record this so agreement between identical configurations is
  never presented as corroboration.
* **Bounded and auditable.**  Each call is retried a bounded number of times,
  the model/prompt version is stored with every decision, and malformed output
  raises (the tool records a retryable failure) instead of silently producing
  a decision.
"""
from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass, field, replace
from typing import Any, Callable

from kherad.domain.model_slots import LOCAL, ModelProvider
from kherad.infrastructure.config import config, local_endpoint
from kherad.infrastructure.prompts import prompts

#: What every model-backed role shares, from ``shared.prompt.yaml`` beside this
#: module. The rules below keep the names every caller imports; a component
#: that needs another shared piece (a label, a note) reads it from ``SHARED``.
SHARED = prompts("shared")
PROMPT_VERSION = SHARED.version
MAX_DOCUMENT_CHARS = 60_000
#: What one call gets unless the deployment says otherwise (``llm`` in the configuration).
DEFAULT_OUTPUT_TOKENS = config().llm.default_output_tokens
DEFAULT_TIMEOUT = config().llm.default_timeout

FULLTEXT_EXCLUSION_REASONS = (
    "population_not_eligible", "intervention_not_eligible", "outcome_not_eligible",
    "study_design_not_eligible", "data_source_not_eligible", "publication_type_not_eligible",
    "duplicate_report", "insufficient_information", "other",
)

#: What each screener is for. Three screeners running the same prompt against the
#: same model return the same answer, and three identical answers are one answer
#: wearing three hats — the agreement carries no information. These give each slot
#: a different thing to look hardest at, so that when they agree it is because the
#: record satisfied three different readings of it.
#:
#: Every screener still applies the whole protocol. A focus decides what a screener
#: examines most closely and what it is best placed to notice, never which criteria
#: it is allowed to skip: a methodologist who ignores the population criterion is
#: not a specialist, it is an incomplete screen.
PERSONAS = {name: SHARED.text(f"focus_{name}") for name in ("eligibility", "methodology", "relevance")}

#: What the local endpoint is sent as its key when none is set. Ollama, vLLM
#: and LM Studio ignore the key; the OpenAI client refuses to start without one.
#: A hosted endpoint given this answers 401, which names the problem.
NO_KEY = "not-needed"


def local_api_key(prefix: str = "KHERAD") -> str | None:
    """The key for the deployment's own endpoint: the one set, else ``NO_KEY`` once an address is.

    A model server on this machine usually has no key at all, and demanding one
    used to leave an Ollama user who left it out with heuristic placeholders
    instead of their model, which the workspace reported only as a banner.
    """
    local = local_endpoint(prefix)
    if local.api_key:
        return local.api_key
    return NO_KEY if local.base_url else None


@dataclass(frozen=True)
class LLMSettings:
    model: str
    base_url: str | None = None
    api_key: str | None = None
    temperature: float = 0.0
    max_retries: int = 2
    timeout: float = DEFAULT_TIMEOUT
    persona: str = "eligibility"
    max_output_tokens: int = DEFAULT_OUTPUT_TOKENS
    extra: dict[str, Any] = field(default_factory=dict)
    #: Who serves the model: ``local`` is the deployment's OpenAI-compatible
    #: endpoint; ``openai``, ``anthropic``, ``google`` and ``openrouter`` are the
    #: hosted providers in ``infrastructure/providers.py``.
    provider: str = LOCAL
    #: A reasoning model deliberates before it answers. The request is shaped
    #: for it: no sampling temperature where the provider refuses one, and the
    #: provider's own thinking switch.
    reasoning: bool = False
    #: ``none`` / ``low`` / ``medium`` / ``high``; ``None`` leaves the provider's default.
    #: For the local endpoint the deployment sets it with ``KHERAD_LLM_REASONING_EFFORT``.
    reasoning_effort: str | None = None

    @property
    def ref(self) -> str:
        """The model as a review names it: bare for the local endpoint, ``provider:model`` otherwise."""
        return self.model if self.provider == LOCAL else f"{self.provider}:{self.model}"

    @property
    def identity(self) -> str:
        return f"{self.ref}|{self.persona}|{PROMPT_VERSION}"

    @classmethod
    def from_env(cls, persona: str = "eligibility", prefix: str = "KHERAD") -> "LLMSettings | None":
        local = local_endpoint(prefix)
        model, base_url = local.model, local.base_url
        api_key = local_api_key(prefix)
        if not model or not api_key:
            return None
        extra: dict[str, Any] = {}
        # A reasoning model spends tokens on its own deliberation before it emits
        # anything, and that spend counts against max_tokens. At the 1200 default
        # such a model returns finish_reason="length" with empty content on every
        # record — indistinguishable, from here, from a model that cannot follow
        # the schema. Budgets are a property of the deployment, not of this code.
        if local.max_output_tokens is not None:
            extra["max_output_tokens"] = local.max_output_tokens
        # Same reasoning for the clock. A 30B model served locally generates at
        # tens of tokens per second, not hundreds, so a call that a hosted endpoint
        # answers in seconds takes minutes here — and the 90s default turns that
        # into "timed out after 3 attempts" on every record, which reads like an
        # unreachable endpoint rather than a slow one.
        if local.timeout is not None:
            extra["timeout"] = local.timeout
        # A local thinking model deliberates at its own default, which for some is
        # its longest: thousands of tokens of thinking before a few hundred of
        # answer, on every record. How much it thinks is the deployment's to say.
        if local.reasoning_effort is not None:
            extra["reasoning_effort"] = local.reasoning_effort
        # Options this code has no opinion about, passed to the endpoint untouched.
        # Every server has settings that are its own business — Ollama's keep_alive,
        # which decides whether a 23GB model stays resident between requests or is
        # evicted and reloaded on a GPU someone else is also using; vLLM's sampling
        # extensions — and the alternative to a passthrough is a named parameter here
        # for each one, which would make this module know about servers it should not.
        if local.extra_body:
            extra["extra"] = {"extra_body": local.extra_body}
        return cls(model=model, base_url=base_url, api_key=api_key, persona=persona, **extra)


class LLMOutputError(RuntimeError):
    """The model returned output that does not satisfy the required schema."""


class LLMRefusedError(RuntimeError):
    """The provider's safety classifier declined the request.

    Not an ``LLMOutputError``: nothing about the answer's form was wrong, so
    asking for "valid JSON only" is the wrong instruction. And never retried:
    the classifier is not consistent, so asking again can get through, which
    records a judgement the model first declined to give. A Lassa virology
    abstract refused four times running answered on the fifth.
    """

    retryable = False


class ProviderUnavailableError(RuntimeError):
    """The review names a provider this workspace has no key or endpoint for.

    Raised before any request and never retried: no number of attempts
    supplies a missing key, and three of them only delay the message saying so.
    ``retryable`` says the same to the tool that catches it, so the phase
    stops on the cause instead of retrying until a budget runs out.
    """

    retryable = False


class ModelUnavailableError(ProviderUnavailableError):
    """The endpoint answered, but does not serve the model the review names.

    A 404 from a chat endpoint is a model that is not installed (Ollama) or
    not offered (a hosted provider). A review asked for three evaluators, two
    of whose models were not pulled, retried each call three times and then
    ran the phase agent until its token budget was spent -- and was blocked
    with "token budget exhausted", which named nothing a reviewer could fix.
    """


def model_unavailable(settings: "LLMSettings", exc: BaseException) -> "ModelUnavailableError | None":
    """The error to raise for ``exc`` when it is a 404 for the model, else None."""
    status = getattr(exc, "status_code", None) or getattr(getattr(exc, "response", None), "status_code", None)
    if status != 404:
        return None
    where = settings.base_url or settings.provider
    hint = (f"install it on that model server (for Ollama: `ollama pull {settings.model}`)" if settings.provider == LOCAL
            else "check the model's name against the provider's list")
    # A gateway says why in its answer -- 9router: "No active credentials for
    # provider: opencode-zen" -- which is the fix, where a bare 404 is not.
    body = getattr(exc, "body", None)
    reason = body.get("message") if isinstance(body, dict) else None
    said = f"; it said: {str(reason)[:200]}" if reason else ""
    return ModelUnavailableError(
        f"model {settings.model!r} is not available at {where} (the model server answered 404 Not Found{said}): {hint}, "
        "or choose another model for this role in Run settings")


def endpoint_down(settings: "LLMSettings", exc: BaseException) -> "ProviderUnavailableError | None":
    """The error to raise when ``exc`` is a refused connection to a server this deployment runs, else None.

    Nothing listening at Ollama's or a gateway's address is a server that is
    stopped, and no retry starts it. A timeout is not this: a slow local
    model is up and still thinking.
    """
    from kherad.infrastructure.providers import PROVIDER_SPECS, unreachable_message
    spec = PROVIDER_SPECS.get(settings.provider)
    if spec is None or not spec.self_hosted:
        return None
    try:
        from openai import APIConnectionError, APITimeoutError
    except ImportError:  # pragma: no cover - depends on environment
        return None
    if not isinstance(exc, APIConnectionError) or isinstance(exc, APITimeoutError):
        return None
    return ProviderUnavailableError(unreachable_message(settings.provider, settings.ref))


class LLMTruncatedError(LLMOutputError):
    """The model ran out of output budget mid-answer.

    Kept distinct from malformed output because the two need opposite responses
    and look identical once the tail is gone: truncated JSON *is* invalid JSON.
    Re-asking a truncated model for "valid JSON only" cannot work — it will
    produce the same over-long answer and be cut in the same place — so telling
    them apart is the difference between a fixable error and three wasted
    attempts ending in a message that blames the wrong thing.

    ``no_output`` is the case where the whole allowance went on thinking and no
    answer was begun: asking for a shorter answer cannot help there, and the
    client asks the model to think less instead.
    """

    def __init__(self, message: str, *, no_output: bool = False) -> None:
        super().__init__(message)
        self.no_output = no_output


class LLMEmptyResponseError(RuntimeError):
    """The model finished without saying anything: no text, or no choice at all.

    Not an ``LLMOutputError``. An empty answer is not a malformed one, and
    asking an empty stream for "valid JSON only" is a wasted request. Free
    9router models do this under load -- a quarter of one day's completions
    came back with nothing -- and each was reported as "model output is not a
    JSON object", which sent the phase agent after the model's formatting
    instead of its availability. It is retried with backoff like a transport
    failure, and the last message says what happened.
    """

    def __init__(self, settings: "LLMSettings", finish_reason: str | None) -> None:
        hint = (" Free 9router models do this when their upstream is overloaded"
                if settings.provider == ModelProvider.NINEROUTER else "")
        super().__init__(
            f"{settings.ref} returned an empty answer (finish_reason={finish_reason or 'none'}).{hint}; "
            "try again later, or choose another model for this role in Run settings")


#: A backslash and what follows it, read left to right so ``\\`` is one pair:
#: a valid JSON escape, or anything else a model copied from the record.
_ESCAPE = re.compile(r'\\(u[0-9a-fA-F]{4}|["\\/bfnrt]|.?)', re.S)


def _literal_backslashes(text: str) -> str:
    """``text`` with every backslash that starts no valid JSON escape made a literal one.

    A model quoting a record with TeX or symbols in it (``p \\leq 0.05``,
    ``50\\%``) copies the backslash as it found it, and JSON has no ``\\l`` or
    ``\\%``. The whole answer was refused for that one character, the same
    record failed on every retry, and the review went on hold. The backslash
    was in the record, so a literal one is what the quote says.
    """
    def pair(match: re.Match[str]) -> str:
        after = match.group(1)
        valid = len(after) == 5 or (len(after) == 1 and after in '"\\/bfnrt')
        return match.group(0) if valid else "\\\\" + after
    return _ESCAPE.sub(pair, text)


def _loads(text: str) -> Any:
    """``text`` as JSON, a character copied from the record read as itself.

    PDF text carries control characters where a font's glyph has no code point,
    and a model quoting such a span copies one into its string. JSON wants it
    escaped, the whole answer was refused for it on every retry, and the review
    went on hold on that one report. It was in the document, so it is what the
    quote says, and the span is still verified against the source afterwards.
    """
    try:
        return json.loads(text)
    except json.JSONDecodeError as exc:
        if "Invalid \\escape" not in exc.msg and "Invalid control character" not in exc.msg:
            raise
        return json.loads(_literal_backslashes(text), strict=False)


def _extract_json_object(text: str) -> dict[str, Any]:
    text = text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text, flags=re.S)
    try:
        value = _loads(text)
    except json.JSONDecodeError:
        start, end = text.find("{"), text.rfind("}")
        if start < 0 or end <= start:
            raise LLMOutputError("model output is not a JSON object")
        try:
            value = _loads(text[start:end + 1])
        except json.JSONDecodeError as exc:
            raise LLMOutputError(f"model output is not valid JSON: {exc}") from exc
    if not isinstance(value, dict):
        raise LLMOutputError("model output must be a JSON object")
    return value


def sanitize_untrusted(text: str | None, limit: int = MAX_DOCUMENT_CHARS) -> tuple[str, bool]:
    """Neutralise delimiter spoofing and bound the size of untrusted content."""
    text = (text or "").replace("\x00", "")
    text = re.sub(r"</?\s*(untrusted_document|instructions|system)\s*>", "[removed-tag]", text, flags=re.I)
    truncated = len(text) > limit
    return (text[:limit] if truncated else text), truncated


def _finish_reason(response: Any) -> str | None:
    """Why the model stopped, if the response says.

    Defensive about the shape: a response with no choices is what a filtered
    or errored completion looks like, and accounting must not be the thing
    that raises.
    """
    choices = getattr(response, "choices", None) or []
    return getattr(choices[0], "finish_reason", None) if choices else None


@dataclass(frozen=True)
class Usage:
    """What one model call cost, recorded on the event it produced.

    A review that ran for three days should be able to say what it spent and
    where. None of these are derivable afterwards -- the ledger records the
    answer, not the call -- so they are captured here or not at all.
    """

    #: The model asked for.
    model: str
    #: The model the endpoint says answered, when it says. A router may serve
    #: a different one than was requested -- that is the whole argument
    #: against a gateway that can substitute silently, and a
    #: substitution that reaches the ledger unremarked would make
    #: evaluator_independence a statement about nothing.
    served_model: str | None = None
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    latency_ms: int = 0
    #: How many times the call was made, including the retries after a
    #: truncated or malformed answer. More than one is worth seeing.
    attempts: int = 1
    finish_reason: str | None = None
    #: The thinking effort the answer was given with, where it was set: a
    #: model that ran out of budget thinking is asked again with less.
    reasoning_effort: str | None = None

    @property
    def model_substituted(self) -> bool:
        return bool(self.served_model) and self.served_model != self.model

    def to_dict(self) -> dict[str, Any]:
        return {"model": self.model, "served_model": self.served_model,
                "model_substituted": self.model_substituted,
                "prompt_tokens": self.prompt_tokens,
                "completion_tokens": self.completion_tokens, "latency_ms": self.latency_ms,
                "attempts": self.attempts, "finish_reason": self.finish_reason,
                **({"reasoning_effort": self.reasoning_effort} if self.reasoning_effort else {})}


def chat_request(messages: list[dict[str, str]], settings: LLMSettings) -> dict[str, Any]:
    """The chat-completions arguments for one call, shaped for the provider.

    OpenAI's reasoning models refuse a sampling temperature and count their
    deliberation against ``max_completion_tokens`` rather than ``max_tokens``;
    Gemini's compatibility endpoint takes ``reasoning_effort`` directly and
    OpenRouter takes it as a ``reasoning`` object. The local endpoint gets
    exactly what it always got.
    """
    kwargs: dict[str, Any] = {"model": settings.model, "messages": messages}
    if settings.provider == ModelProvider.OPENAI:
        kwargs["max_completion_tokens"] = settings.max_output_tokens
    else:
        kwargs["max_tokens"] = settings.max_output_tokens
    if not (settings.reasoning and settings.provider == ModelProvider.OPENAI):
        kwargs["temperature"] = settings.temperature
    # Ollama's compatibility endpoint takes reasoning_effort too, "none" included;
    # it is sent only where set, so a local model that was never given one gets
    # exactly the request it always got.
    if settings.reasoning_effort and settings.provider in (ModelProvider.OPENAI, ModelProvider.GOOGLE, LOCAL):
        kwargs["reasoning_effort"] = settings.reasoning_effort
    elif settings.reasoning_effort and settings.provider == ModelProvider.OPENROUTER:
        kwargs["extra_body"] = {"reasoning": {"effort": settings.reasoning_effort}}
    kwargs.update(settings.extra)
    return kwargs


def _usage_count(usage: Any, *names: str) -> int | None:
    """The first token count the response reports under any of ``names``.

    Chat completions say prompt/completion tokens; the Anthropic Messages API
    says input/output tokens. The ledger records one pair either way.
    """
    for name in names:
        value = getattr(usage, name, None)
        if isinstance(value, int):
            return value
    return None


class LLMClient:
    """JSON-mode chat client for one model, whichever provider serves it.

    The local endpoint, OpenAI, Gemini and OpenRouter speak chat completions
    through the ``openai`` SDK; Anthropic models go through the ``anthropic``
    SDK's Messages API (``infrastructure/anthropic_messages.py``). Retrying,
    JSON extraction and usage accounting are the same for all of them.
    """

    def __init__(self, settings: LLMSettings, transport: Callable[[list[dict[str, str]], LLMSettings], str] | None = None) -> None:
        self.settings = settings
        self._transport = transport
        self._client = None
        #: The cost of the most recent call, for whoever records the event it
        #: produced. Overwritten per call; read it immediately.
        self.last_usage: Usage | None = None
        self._last_response: Any = None
        self._effort: str | None = None

    def _default_transport(self, messages: list[dict[str, str]], settings: LLMSettings) -> str:
        if not settings.api_key:
            from kherad.infrastructure.providers import missing_credential_message
            raise ProviderUnavailableError(missing_credential_message(settings.provider, settings.ref))
        if settings.provider == ModelProvider.ANTHROPIC:
            from kherad.infrastructure import anthropic_messages
            if self._client is None:
                self._client = anthropic_messages.make_client(settings)
            try:
                content, self._last_response = anthropic_messages.complete(self._client, messages, settings)
            except Exception as exc:
                missing = model_unavailable(settings, exc)
                if missing is not None:
                    raise missing from exc
                raise
            return content
        if self._client is None:
            try:
                from openai import OpenAI
            except ImportError as exc:  # pragma: no cover - depends on environment
                raise RuntimeError("the 'openai' package is required for the AI assessors") from exc
            self._client = OpenAI(base_url=settings.base_url, api_key=settings.api_key, timeout=settings.timeout, max_retries=0)
        kwargs = chat_request(messages, settings)
        try:
            response = self._client.chat.completions.create(response_format={"type": "json_object"}, **kwargs)
        except Exception as exc:
            missing = model_unavailable(settings, exc) or endpoint_down(settings, exc)
            if missing is not None:
                raise missing from exc
            if "response_format" not in str(exc):
                raise
            try:
                response = self._client.chat.completions.create(**kwargs)
            except Exception as retry_exc:
                missing = model_unavailable(settings, retry_exc) or endpoint_down(settings, retry_exc)
                if missing is not None:
                    raise missing from retry_exc
                raise
        self._last_response = response
        if not getattr(response, "choices", None):
            raise LLMEmptyResponseError(settings, None)
        choice = response.choices[0]
        content = choice.message.content or ""
        if choice.finish_reason == "length":
            used = getattr(getattr(response, "usage", None), "completion_tokens", None)
            # Reasoning models spend this budget before emitting anything, so an
            # empty answer here means the whole allowance went on deliberation.
            raise LLMTruncatedError(
                f"{settings.ref} reached its output budget of {settings.max_output_tokens} tokens "
                f"({used} generated) and its answer was cut off"
                f"{' before it produced any output at all' if not content.strip() else ''}. "
                f"Raise it with KHERAD_LLM_MAX_OUTPUT_TOKENS.", no_output=not content.strip())
        if not content.strip():
            raise LLMEmptyResponseError(settings, choice.finish_reason)
        return content

    def _record_usage(self, attempts: int, started: float, finish_reason: str | None = None) -> None:
        usage = getattr(self._last_response, "usage", None)
        self.last_usage = Usage(
            model=self.settings.model,
            served_model=getattr(self._last_response, "model", None),
            prompt_tokens=_usage_count(usage, "prompt_tokens", "input_tokens"),
            completion_tokens=_usage_count(usage, "completion_tokens", "output_tokens"),
            latency_ms=int((time.perf_counter() - started) * 1000),
            attempts=attempts,
            finish_reason=(finish_reason or _finish_reason(self._last_response)
                           or getattr(self._last_response, "stop_reason", None)),
            reasoning_effort=self._effort,
        )

    def complete_json(self, system: str, user: str) -> dict[str, Any]:
        transport = self._transport or self._default_transport
        messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
        settings = self.settings
        last: Exception | None = None
        started = time.perf_counter()
        allowed = self.settings.max_retries + 1
        # Each kind of bad answer -- malformed, cut off, empty -- earns one
        # repair beyond the retries, the first time it is met.
        seen = {"malformed": 0, "truncated": 0, "empty": 0}
        repaired: set[str] = set()
        effort_refused = False
        attempt = 0
        while True:
            try:
                raw = transport(messages, settings)
                if not str(raw or "").strip():
                    # Every transport, not only the OpenAI one: an injected or
                    # Anthropic transport can come back empty too.
                    raise LLMEmptyResponseError(settings, _finish_reason(self._last_response))
                answer = _extract_json_object(raw)
                self._effort = settings.reasoning_effort   # what the answer was given with
                self._record_usage(attempt + 1, started)
                return answer
            except (ProviderUnavailableError, LLMRefusedError):
                raise
            except LLMTruncatedError as exc:
                last = exc
                seen["truncated"] += 1
                if seen["truncated"] == 1:
                    # The allowance is a guess; the cut-off says it was too small.
                    # The next attempt has twice the room, up to a ceiling, so a
                    # reviewer is not sent to an environment variable mid-review.
                    # Once: doubled again, a local model's answer runs into its
                    # timeout instead, and says less about why.
                    settings = replace(settings, max_output_tokens=max(settings.max_output_tokens,
                                       min(settings.max_output_tokens * 2, TRUNCATION_CEILING)))
                lower = _less_thinking(settings) if exc.no_output and not effort_refused else None
                if lower is not None:
                    # The whole allowance went on thinking and no answer was
                    # begun: a shorter answer is not the problem. The same
                    # question, with the model told to think less; the effort it
                    # finally answered with is recorded on the call.
                    settings = lower
                else:
                    # Asking for valid JSON would be the wrong instruction: the answer
                    # was well-formed, there was just more of it than would fit. Ask
                    # for a shorter one, which the model can act on.
                    messages = messages[:2] + [{"role": "user", "content": SHARED.text("repair_truncated")}]
            except LLMOutputError as exc:
                last = exc
                seen["malformed"] += 1
                messages = messages[:2] + [{"role": "user", "content": SHARED.text("repair_malformed")}]
            except Exception as exc:  # transport failure, or an empty answer
                last = exc
                if settings.reasoning_effort and THINKING_REFUSED in str(exc):
                    # Ollama refuses an effort for a model whose capabilities list
                    # no thinking, though Muse Glimmer thinks all the same. Nothing
                    # was generated, so the question is sent again as it was, with
                    # the room it was given and without the effort, and it costs no
                    # attempt: that retry is the one that can answer.
                    settings = replace(settings, reasoning_effort=None)
                    effort_refused = True
                    continue
                if isinstance(exc, LLMEmptyResponseError):
                    seen["empty"] += 1
                time.sleep(min(2 ** attempt * 0.5, 4.0))
            attempt += 1
            # One bad answer is always worth one repair, even where retries are
            # off (max_retries=0, as the agentic evidence clients set it so that a
            # timeout is never retried behind the agent's budget). It is one request
            # that answers what was wrong: prose is told it was not JSON
            # (a review blocked on one), a cut-off answer gets more room and
            # is asked to be shorter, and an empty one -- a free 9router model
            # under load -- is asked again after a pause. Without them one such
            # answer failed the record at its first attempt, and a review
            # blocked on two in a row. Only the first of a kind: with retries on,
            # the retries are the repairs. A timeout or a refused connection is
            # still not retried here.
            kind = _repair_kind(last)
            if attempt >= allowed + len(repaired) and kind and seen[kind] == 1 and kind not in repaired:
                repaired.add(kind)
                continue
            if attempt >= allowed + len(repaired):
                break
        raise RuntimeError(f"LLM call failed after {attempt} attempts: {last}") from last


#: How far a cut-off answer's output allowance is raised on its repair: twice
#: the allowance, never above this. A 30B model locally writes a few thousand
#: tokens a minute, so more than this is a timeout instead of a cut-off.
TRUNCATION_CEILING = 32000


def _repair_kind(exc: Exception | None) -> str | None:
    """Which one-off repair a failure earns: a malformed, cut-off or empty answer; else none."""
    if isinstance(exc, LLMTruncatedError):
        return "truncated"
    if type(exc) is LLMOutputError:
        return "malformed"
    if isinstance(exc, LLMEmptyResponseError):
        return "empty"
    return None


#: The thinking efforts the local endpoint is stepped down through when a model
#: spends its whole allowance thinking. Ollama takes each; "none" turns it off.
_LOCAL_EFFORT_STEPS = (None, "high", "medium", "low", "none")

#: What Ollama answers, with a 400, when a request sets an effort for a model
#: whose capabilities list no thinking.
THINKING_REFUSED = "does not support thinking"


def _less_thinking(settings: LLMSettings) -> LLMSettings | None:
    """``settings`` with the next lower thinking effort, or None where there is none to take.

    Only for the local endpoint, whose models (qwen3.5, gemma4, DeepSeek-R1
    distills) think at length by default and where "low" and "none" are known
    to be honoured. A hosted reasoning model's budget is sized for its thinking
    in providers.py and is not second-guessed here.
    """
    if settings.provider != LOCAL:
        return None
    current = settings.reasoning_effort
    at = _LOCAL_EFFORT_STEPS.index(current) if current in _LOCAL_EFFORT_STEPS else 0
    # From the default, straight to "low": "high" and "medium" think as long as the default does.
    step = "low" if current is None else (_LOCAL_EFFORT_STEPS[at + 1] if at + 1 < len(_LOCAL_EFFORT_STEPS) else None)
    return replace(settings, reasoning_effort=step) if step else None


#: The name every evaluator was written against, from when the only transport
#: was chat completions. The class serves every provider now.
OpenAICompatibleClient = LLMClient


UNTRUSTED_RULE = SHARED.text("untrusted_rule")
OUTPUT_RULE = SHARED.text("output_rule")
#: Said on its own line after a document that ``sanitize_untrusted`` cut.
TRUNCATED_NOTE = SHARED.text("document_truncated")

#: How a criterion is read against a text, for every evaluator that judges
#: criteria one at a time (screening and full-text eligibility). Stated once,
#: because the two used to carry their own copies of it. The analysis comes
#: before the judgement, in the schema as in the instructions: a model writes
#: its answer in order, so a judgement written after the relation it rests on
#: is conditioned on that relation, and one written first is only justified by
#: it afterwards.
REASONING_RULE = SHARED.text("reasoning_rule")


# ----------------------------------------------------------------- screening


# --------------------------------------------------------------- eligibility






# ---------------------------------------------------------------- extraction


# -------------------------------------------------------------- risk of bias


def three_settings(base: LLMSettings, models: list[str] | None = None) -> list[LLMSettings]:
    """Three evaluator configurations that differ by persona (and by model when supplied)."""
    personas = list(PERSONAS)
    models = models or [base.model] * 3
    if len(models) != 3:
        raise ValueError("exactly three models are required (repeat a model to reuse it)")
    return [LLMSettings(model=models[i], base_url=base.base_url, api_key=base.api_key, temperature=base.temperature,
                        max_retries=base.max_retries, timeout=base.timeout, persona=personas[i],
                        max_output_tokens=base.max_output_tokens, extra=base.extra) for i in range(3)]


def __getattr__(name: str) -> Any:
    """Re-export the evaluators, which live in their phases now.

    A function-level import rather than a top-level one: screening/evaluator
    imports this module, so naming it here would be circular. Kept so the six
    places that import LLMScreeningEvaluator from llm keep working.
    """
    homes = {
        "LLMScreeningEvaluator": "kherad.agents.screening.evaluator",
        "LLMEligibilityEvaluator": "kherad.agents.fulltext.evaluator",
        "LLMExtractor": "kherad.agents.extraction.evaluator",
        "LLMRelationalExtractor": "kherad.agents.extraction.evaluator",
        "LLMRiskBiasAssessor": "kherad.agents.risk_bias.evaluator",
    }
    if name in homes:
        import importlib
        return getattr(importlib.import_module(homes[name]), name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
