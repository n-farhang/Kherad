"""The shape of ``defaults.yaml``: what a valid configuration is.

Every model is frozen and refuses a key it does not declare, so a typo in the
file is an error when it is read rather than a setting silently ignored. The
closed sets -- routes, databases, services, providers -- come from the domain:
the file may describe them, never add to them or leave one out.
"""
from __future__ import annotations

import re

from pydantic import BaseModel, ConfigDict, Field, model_validator

from kherad.domain.model_slots import LOCAL, PROVIDERS
from kherad.domain.services import ExternalService, RetrievalRoute, RouteAccess, SearchSource

_VARIABLE = re.compile(r"[A-Z][A-Z0-9_]*")
_PLACEHOLDER = re.compile(r"\{(\w+)\}")
#: A value that looks like a credential rather than the name of one.
_SECRET_SHAPED = re.compile(r"(sk-|Bearer |eyJ)[A-Za-z0-9_\-]{8,}")


class _Model(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


def _variable(name: str | None, where: str) -> None:
    if name is not None and not _VARIABLE.fullmatch(name):
        raise ValueError(f"{where} must be the NAME of an environment variable, got {name!r}: "
                         "a secret's value is never written in a configuration file")


class Http(_Model):
    user_agent: str = Field(min_length=1)
    connect_timeout: float = Field(gt=0)
    read_timeout: float = Field(gt=0)
    download_read_timeout: float = Field(gt=0)

    @property
    def timeout(self) -> tuple[float, float]:
        """For a request that returns an answer: a search, a lookup, a listing."""
        return (self.connect_timeout, self.read_timeout)

    @property
    def download_timeout(self) -> tuple[float, float]:
        """For a request that returns a document."""
        return (self.connect_timeout, self.download_read_timeout)


class Service(_Model):
    """One website or API: what it is called, where it is, and which variables hold its credentials."""

    label: str = Field(min_length=1)
    #: Where a person reads about it or gets a key; also what is cited as the source.
    site: str | None = None
    endpoints: dict[str, str] = Field(min_length=1)
    credentials: dict[str, str] = {}

    @model_validator(mode="after")
    def _check(self) -> "Service":
        for name, url in {**self.endpoints, **({"site": self.site} if self.site else {})}.items():
            if not url.startswith(("https://", "http://")):
                raise ValueError(f"the address {name!r} is not a web address: {url!r}")
        for role, variable in self.credentials.items():
            _variable(variable, f"credentials.{role}")
        return self

    def endpoint(self, name: str, **values: str) -> str:
        """The address ``name``, its placeholders filled from ``values``; a name the service lacks is an error."""
        if name not in self.endpoints:
            raise KeyError(f"{self.label} has no endpoint {name!r}; it has {', '.join(sorted(self.endpoints))}")
        template = self.endpoints[name]
        wanted = set(_PLACEHOLDER.findall(template))
        if wanted != set(values):
            raise KeyError(f"{self.label}.{name} takes {sorted(wanted) or 'nothing'}, was given {sorted(values) or 'nothing'}")
        return _PLACEHOLDER.sub(lambda match: str(values[match.group(1)]), template)

    def credential_variable(self, role: str) -> str:
        if role not in self.credentials:
            raise KeyError(f"{self.label} declares no credential {role!r}")
        return self.credentials[role]


class Route(_Model):
    """One way a full text can be had."""

    label: str = Field(min_length=1)
    access: RouteAccess
    service: ExternalService | None = None
    #: The variable that must be set for the route to be offered at all.
    credential: str | None = None
    #: What an attempt through the route records as the copy's licence, and a note beside it.
    licence: str | None = None
    note: str | None = None

    @model_validator(mode="after")
    def _check(self) -> "Route":
        _variable(self.credential, "credential")
        if (self.access is RouteAccess.SUPPLIED) != (self.service is None):
            raise ValueError("a network route names its service; the reviewer's own files have none")
        if self.access is RouteAccess.LICENSED and not self.credential:
            raise ValueError("a licensed route is offered only on the deployment's own credential: name its variable")
        return self


class FullText(_Model):
    routes: dict[RetrievalRoute, Route]

    @model_validator(mode="after")
    def _check(self) -> "FullText":
        _exactly(self.routes, RetrievalRoute, "fulltext.routes")
        return self

    def names(self, *access: RouteAccess) -> tuple[RetrievalRoute, ...]:
        """The routes of the given kinds of access, in the file's order; all of them when none is given."""
        return tuple(name for name, route in self.routes.items() if not access or route.access in access)


class Source(_Model):
    """One bibliographic database."""

    label: str = Field(min_length=1)
    live: bool
    service: ExternalService | None = None
    credential: str | None = None
    #: For an import-only database: what the workspace tells the reviewer, and why a search refuses.
    note: str | None = None
    reason: str | None = None

    @model_validator(mode="after")
    def _check(self) -> "Source":
        _variable(self.credential, "credential")
        if self.live != (self.service is not None):
            raise ValueError("a live database names its service; an import-only one has none")
        if not self.live and not (self.note and self.reason):
            raise ValueError("an import-only database says why: 'note' for the reviewer, 'reason' for the refusal")
        return self


class Search(_Model):
    sources: dict[SearchSource, Source]

    @model_validator(mode="after")
    def _check(self) -> "Search":
        _exactly(self.sources, SearchSource, "search.sources")
        return self


class ProviderEntry(_Model):
    label: str = Field(min_length=1)
    key_env: str | None = None
    base_url: str | None = None
    base_url_env: str | None = None
    reasons_by_default: bool = False
    self_hosted: bool = False
    offer_env: str | None = None
    offer_default: str | None = None

    @model_validator(mode="after")
    def _check(self) -> "ProviderEntry":
        for field in ("key_env", "base_url_env", "offer_env"):
            _variable(getattr(self, field), field)
        return self


class ModelEntry(_Model):
    provider: str
    model: str = Field(min_length=1)
    label: str = Field(min_length=1)
    reasoning: bool
    context_tokens: int | None = Field(default=None, gt=0)
    note: str = ""


class Llm(_Model):
    default_output_tokens: int = Field(gt=0)
    default_timeout: float = Field(gt=0)
    reasoning_output_tokens: int = Field(gt=0)
    hosted_output_tokens: int = Field(gt=0)
    reasoning_timeout: float = Field(gt=0)
    providers: dict[str, ProviderEntry]
    catalogue: tuple[ModelEntry, ...]

    @model_validator(mode="after")
    def _check(self) -> "Llm":
        if tuple(self.providers) != PROVIDERS:
            raise ValueError(f"llm.providers must be exactly {', '.join(PROVIDERS)}, in that order "
                             f"(domain.model_slots.PROVIDERS); got {', '.join(self.providers)}")
        if self.providers[LOCAL].key_env is not None:
            raise ValueError("the local endpoint's key is KHERAD_LLM_API_KEY; it takes no key_env")
        seen: set[tuple[str, str]] = set()
        for entry in self.catalogue:
            if entry.provider not in self.providers:
                raise ValueError(f"llm.catalogue: {entry.model} names an unknown provider {entry.provider!r}")
            if (entry.provider, entry.model) in seen:
                raise ValueError(f"llm.catalogue lists {entry.provider}:{entry.model} twice")
            seen.add((entry.provider, entry.model))
        return self


class FullTextDefaults(_Model):
    network: bool
    eligibility_max_chars: int = Field(gt=0)
    eligibility_min_chars: int = Field(gt=0)


class SearchDefaults(_Model):
    automated: bool


class AgenticDefaults(_Model):
    enabled: bool
    temperature: float = Field(ge=0)
    max_turns: int = Field(ge=1, le=30)
    max_assessments: int = Field(ge=1, le=3)
    max_seconds: float = Field(ge=1, le=7200)
    max_tokens: int = Field(ge=1000, le=200000)
    max_context_chars: int = Field(ge=4000, le=200000)


class PlannerDefaults(_Model):
    temperature: float = Field(ge=0)
    timeout: float = Field(gt=0)


class VisionDefaults(_Model):
    tables: bool
    max_pages: int = Field(ge=1)


class OcrDefaults(_Model):
    mistral_model: str = Field(min_length=1)
    whole: bool


class PanelDefaults(_Model):
    external_concurrency: int = Field(ge=1)
    parallel_records: int = Field(ge=1)
    parallel_groups: int = Field(ge=1)


class PathDefaults(_Model):
    data_dir: str = Field(min_length=1)
    env_file: str = Field(min_length=1)


class WorkspaceDefaults(_Model):
    host: str = Field(min_length=1)
    port: int = Field(ge=1, le=65535)

    @property
    def url(self) -> str:
        return f"http://{self.host}:{self.port}"


class Runtime(_Model):
    """The default of everything a deployment may change through the environment."""

    fulltext: FullTextDefaults
    search: SearchDefaults
    agentic: AgenticDefaults
    planner: PlannerDefaults
    vision: VisionDefaults
    ocr: OcrDefaults
    panel: PanelDefaults
    paths: PathDefaults
    workspace: WorkspaceDefaults


class Credential(_Model):
    name: str
    purpose: str = Field(min_length=1)
    description: str = Field(min_length=1)

    @model_validator(mode="after")
    def _check(self) -> "Credential":
        _variable(self.name, "name")
        return self


class Config(_Model):
    http: Http
    services: dict[ExternalService, Service]
    fulltext: FullText
    search: Search
    llm: Llm
    runtime: Runtime
    credentials: tuple[Credential, ...]

    @model_validator(mode="after")
    def _check(self) -> "Config":
        _exactly(self.services, ExternalService, "services")
        return self

    def service(self, name: ExternalService) -> Service:
        return self.services[name]


def _exactly(found: dict, members: type, where: str) -> None:
    """``found`` describes every member of the closed set, and nothing else."""
    missing = [member.value for member in members if member not in found]
    if missing:
        raise ValueError(f"{where} leaves out {', '.join(missing)}")


def secret_shaped(text: str) -> str | None:
    """The first thing in ``text`` that looks like a credential's value, if any."""
    match = _SECRET_SHAPED.search(text)
    return match.group(0) if match else None
