"""What this deployment chose: the environment over ``defaults.yaml``, typed.

The only module that reads ``os.environ``. Everything else asks
``settings()`` for a value by what it means (``settings().fulltext.network``),
or ``credential()`` for a secret by the name the configuration gives it, so a
variable is named in one place and its default in one other
(``defaults.yaml``).

Read when asked, not when imported: ``.env`` is loaded by the command line
after this module is, an exported variable must win for one command, and a
test sets a variable around the call it is testing.

A value that does not fit -- ``KHERAD_AGENTIC_MAX_TURNS=many`` -- is a
``ConfigError`` that names the variable. Nothing falls back to the default in
silence: a review that ran with a setting its deployment did not ask for is a
review nobody can describe.
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from kherad.infrastructure.config.loader import ConfigError, config

#: What a switch may be set to. ``1`` and ``0``, as the documentation has always said.
_ON, _OFF = "1", "0"


def text(name: str) -> str | None:
    """The variable as it is set; ``None`` when it is not. The one place the environment is read."""
    return os.environ.get(name)


def credential(name: str | None) -> str | None:
    """A secret, or a contact address, by its variable's name; ``None`` when unset or blank. Never logged."""
    if not name:
        return None
    return (text(name) or "").strip() or None


def present(name: str | None) -> bool:
    """Whether a credential is there. All that may be said of one outside the call that uses it."""
    return credential(name) is not None


def provide(name: str, value: str) -> bool:
    """Set ``name`` unless it is already set; whether it was. For the ``.env`` loader and the command line."""
    if os.environ.get(name):
        return False
    os.environ[name] = value
    return True


def _switch(name: str, default: bool) -> bool:
    value = (text(name) or "").strip()
    if not value:
        return default
    if value not in (_ON, _OFF):
        raise ConfigError(f"{name} is a switch: set it to {_ON} or {_OFF}, not {value!r}")
    return value == _ON


def _whole(name: str, default: int) -> int:
    value = (text(name) or "").strip()
    if not value:
        return default
    try:
        return int(value)
    except ValueError:
        raise ConfigError(f"{name} must be a whole number, got {value!r}") from None


def _number(name: str, default: float) -> float:
    value = (text(name) or "").strip()
    if not value:
        return default
    try:
        return float(value)
    except ValueError:
        raise ConfigError(f"{name} must be a number, got {value!r}") from None


def _optional(convert: Any, name: str, kind: str) -> Any:
    value = (text(name) or "").strip()
    if not value:
        return None
    try:
        return convert(value)
    except ValueError:
        raise ConfigError(f"{name} must be {kind}, got {value!r}") from None


#: What a thinking effort may be set to. "none" turns thinking off where the server honours it.
REASONING_EFFORTS = ("none", "low", "medium", "high")


def _effort(name: str) -> str | None:
    value = (text(name) or "").strip().lower()
    if not value:
        return None
    if value not in REASONING_EFFORTS:
        raise ConfigError(f"{name} must be one of {', '.join(REASONING_EFFORTS)}, got {value!r}")
    return value


@dataclass(frozen=True)
class FullTextSettings:
    #: Whether retrieval may use the network at all. A contact address for Unpaywall says so too.
    network: bool
    unpaywall_email: str | None
    #: How much of a paper one eligibility request carries.
    eligibility_max_chars: int


@dataclass(frozen=True)
class SearchSettings:
    automated: bool


@dataclass(frozen=True)
class AgenticSettings:
    enabled: bool
    temperature: float
    max_turns: int
    max_assessments: int
    max_seconds: float
    max_tokens: int
    max_context_chars: int


@dataclass(frozen=True)
class VisionSettings:
    tables: bool
    max_pages: int


@dataclass(frozen=True)
class OcrSettings:
    #: ``paddle``, ``mistral``, ``vision`` or ``module:function``; ``None`` when the reviewer named none.
    backend: str | None
    mistral_key: str | None
    #: Every page of every PDF read by that backend, page by page, even where the PDF carries text.
    whole: bool


@dataclass(frozen=True)
class PanelSettings:
    external_concurrency: int
    #: Records whose three screeners are asked at once; each record is still written by its own step.
    parallel_records: int
    #: Analysis groups a targeted extraction asks of one report at once.
    parallel_groups: int


@dataclass(frozen=True)
class ProvenanceSettings:
    #: Whether a local model's weights digest is asked for and recorded.
    record_model_digests: bool


@dataclass(frozen=True)
class PathSettings:
    data_dir: str
    env_file: str
    ui_dir: Path | None


@dataclass(frozen=True)
class ServerSettings:
    token: str | None


@dataclass(frozen=True)
class Settings:
    fulltext: FullTextSettings
    search: SearchSettings
    agentic: AgenticSettings
    vision: VisionSettings
    ocr: OcrSettings
    panel: PanelSettings
    provenance: ProvenanceSettings
    paths: PathSettings
    server: ServerSettings


def settings() -> Settings:
    """Every runtime setting, as the environment has it now."""
    defaults = config().runtime
    email = text("UNPAYWALL_EMAIL") or None
    ui_dir = text("KHERAD_UI_DIR")
    return Settings(
        fulltext=FullTextSettings(
            network=_switch("KHERAD_FULLTEXT_NETWORK", defaults.fulltext.network) or bool(email),
            unpaywall_email=email,
            eligibility_max_chars=max(defaults.fulltext.eligibility_min_chars,
                                      _whole("KHERAD_ELIGIBILITY_MAX_CHARS", defaults.fulltext.eligibility_max_chars))),
        search=SearchSettings(automated=_switch("KHERAD_AUTOMATED_SEARCH", defaults.search.automated)),
        agentic=AgenticSettings(
            enabled=_switch("KHERAD_AGENTIC", defaults.agentic.enabled),
            temperature=_number("KHERAD_AGENTIC_TEMPERATURE", defaults.agentic.temperature),
            max_turns=_whole("KHERAD_AGENTIC_MAX_TURNS", defaults.agentic.max_turns),
            max_assessments=_whole("KHERAD_AGENTIC_MAX_ASSESSMENTS", defaults.agentic.max_assessments),
            max_seconds=_number("KHERAD_AGENTIC_MAX_SECONDS", defaults.agentic.max_seconds),
            max_tokens=_whole("KHERAD_AGENTIC_MAX_TOKENS", defaults.agentic.max_tokens),
            max_context_chars=defaults.agentic.max_context_chars),
        vision=VisionSettings(tables=_switch("KHERAD_VISION_TABLES", defaults.vision.tables),
                              max_pages=max(1, _whole("KHERAD_VISION_MAX_PAGES", defaults.vision.max_pages))),
        ocr=OcrSettings(backend=(text("KHERAD_OCR") or "").strip() or None, mistral_key=text("MISTRAL_API_KEY") or None,
                        whole=_switch("KHERAD_OCR_ALL", defaults.ocr.whole)),
        panel=PanelSettings(external_concurrency=max(1, _whole("KHERAD_EXTERNAL_CONCURRENCY",
                                                              defaults.panel.external_concurrency)),
                            parallel_records=max(1, _whole("KHERAD_SCREENING_PARALLEL_RECORDS",
                                                           defaults.panel.parallel_records)),
                            parallel_groups=max(1, _whole("KHERAD_EXTRACTION_PARALLEL_GROUPS",
                                                          defaults.panel.parallel_groups))),
        provenance=ProvenanceSettings(record_model_digests=_switch("KHERAD_RECORD_MODEL_DIGESTS", False)),
        paths=PathSettings(data_dir=text("KHERAD_DATA_DIR") or defaults.paths.data_dir,
                           env_file=defaults.paths.env_file, ui_dir=Path(ui_dir) if ui_dir else None),
        server=ServerSettings(token=text("KHERAD_TOKEN") or None),
    )


@dataclass(frozen=True)
class LocalEndpoint:
    """The deployment's own OpenAI-compatible endpoint, under one variable prefix.

    ``KHERAD`` for the evaluators, ``KHERAD_VISION`` for the vision reader. The
    ``OPENAI_*`` variables are honoured where the prefixed one is unset, as the
    OpenAI client itself honours them; ``own_*`` is the prefixed variable alone.
    """

    model: str | None
    own_model: str | None
    api_key: str | None
    base_url: str | None
    own_base_url: str | None
    max_output_tokens: int | None
    timeout: float | None
    #: How long a thinking model deliberates (``<PREFIX>_LLM_REASONING_EFFORT``); unset leaves the model's own default.
    reasoning_effort: str | None
    #: Options passed to the endpoint untouched (``<PREFIX>_LLM_EXTRA_BODY``, a JSON object).
    extra_body: dict[str, Any] | None


def local_endpoint(prefix: str = "KHERAD") -> LocalEndpoint:
    own_model, own_base_url = text(f"{prefix}_LLM_MODEL"), text(f"{prefix}_LLM_BASE_URL")
    body_name = f"{prefix}_LLM_EXTRA_BODY"
    body = text(body_name)
    extra: dict[str, Any] | None = None
    if body:
        try:
            parsed = json.loads(body)
        except ValueError as exc:
            raise ConfigError(f"{body_name} must be a JSON object: {exc}") from None
        if not isinstance(parsed, dict):
            raise ConfigError(f"{body_name} must be a JSON object")
        extra = parsed
    return LocalEndpoint(
        model=own_model or text("OPENAI_MODEL"), own_model=own_model,
        api_key=text(f"{prefix}_LLM_API_KEY") or text("OPENAI_API_KEY"),
        base_url=own_base_url or text("OPENAI_BASE_URL"), own_base_url=own_base_url,
        max_output_tokens=_optional(int, f"{prefix}_LLM_MAX_OUTPUT_TOKENS", "a whole number"),
        timeout=_optional(float, f"{prefix}_LLM_TIMEOUT", "a number of seconds"),
        reasoning_effort=_effort(f"{prefix}_LLM_REASONING_EFFORT"),
        extra_body=extra)


@dataclass(frozen=True)
class PlannerEndpoint:
    """The planner's own model: kept apart from the evaluators', because it samples and they must not."""

    model: str | None
    base_url: str | None
    api_key: str | None
    temperature: float
    timeout: float
    top_p: float | None


def planner_endpoint(prefix: str = "KHERAD_PLANNER") -> PlannerEndpoint:
    defaults = config().runtime.planner
    return PlannerEndpoint(
        model=text(f"{prefix}_MODEL"), base_url=text(f"{prefix}_BASE_URL"),
        api_key=text(f"{prefix}_API_KEY") or text("OPENAI_API_KEY"),
        temperature=_number(f"{prefix}_TEMPERATURE", defaults.temperature),
        timeout=_number(f"{prefix}_TIMEOUT", defaults.timeout),
        top_p=_optional(float, f"{prefix}_TOP_P", "a number"))
