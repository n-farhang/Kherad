"""The providers a review's models can come from, and the models offered for each.

A review names one model per role (``domain/model_slots.py``); this module
turns each name into the settings that call it: which endpoint, which key,
whether it is a reasoning model and how much room it gets to think.

Keys come from the environment only (``.env`` included, see ``env.py``). They
are never written into a review, and the catalogue reports only whether a
provider's key is present.

The catalogue is an offer, not a limit: a review may name any model a
provider serves, and one the catalogue does not list is called the same way.
It is a snapshot of the state of the art when it was written (September 2026);
provider model lists move faster than this file, so check a provider's own
list before relying on an entry.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from fnmatch import fnmatchcase
from typing import Any

from kherad.domain.model_slots import LOCAL, PROVIDERS, model_ref, parse_model_ref
from kherad.infrastructure.config import config, credential, local_endpoint, present
from kherad.infrastructure.config.settings import text
from kherad.infrastructure.environment import endpoint
from kherad.infrastructure.llm import DEFAULT_TIMEOUT, LLMSettings, local_api_key

#: Output budget and timeout for a hosted or reasoning model, from the
#: configuration (``llm`` in ``config/defaults.yaml``, which says why).
REASONING_OUTPUT_TOKENS = config().llm.reasoning_output_tokens
HOSTED_OUTPUT_TOKENS = config().llm.hosted_output_tokens
REASONING_TIMEOUT = config().llm.reasoning_timeout


@dataclass(frozen=True)
class Provider:
    name: str
    label: str
    #: The environment variable holding the key; ``None`` for the local endpoint,
    #: whose key and URL are KHERAD_LLM_API_KEY and KHERAD_LLM_BASE_URL.
    key_env: str | None
    base_url: str | None
    #: Whether a model this catalogue does not list is assumed to reason. True
    #: where every current model the provider serves does.
    reasons_by_default: bool = False
    #: The variable that overrides ``base_url``, for an endpoint whose address
    #: is the deployment's choice.
    base_url_env: str | None = None
    #: A server this deployment runs itself (Ollama, a gateway such as 9router).
    #: It can be down, so the workspace asks it whether it is up and what it
    #: serves, and turns its models off while it does not answer. A hosted
    #: provider is not asked: its key is the whole of what can be known here.
    self_hosted: bool = False
    #: The variable holding which of the server's models to offer, as
    #: comma-separated shell patterns, and the patterns used when it is unset.
    #: A gateway lists its whole catalogue, most of it unusable without an
    #: account behind it; the local endpoint lists what is installed.
    offer_env: str | None = None
    offer_default: str | None = None


#: Each provider, as the configuration describes it (``llm.providers``). The
#: loader has already refused a file whose providers are not exactly the
#: domain's (``domain.model_slots.PROVIDERS``).
PROVIDER_SPECS: dict[str, Provider] = {
    name: Provider(name, entry.label, entry.key_env, entry.base_url, entry.reasons_by_default,
                   entry.base_url_env, entry.self_hosted, entry.offer_env, entry.offer_default)
    for name, entry in config().llm.providers.items()}
assert tuple(PROVIDER_SPECS) == PROVIDERS


@dataclass(frozen=True)
class ModelChoice:
    provider: str
    model: str
    label: str
    reasoning: bool
    #: Context window in tokens, where the provider publishes one.
    context_tokens: int | None = None
    note: str = ""

    @property
    def ref(self) -> str:
        return model_ref(self.provider, self.model)


#: The models offered, as the configuration lists them (``llm.catalogue``).
CATALOGUE: tuple[ModelChoice, ...] = tuple(
    ModelChoice(entry.provider, entry.model, entry.label, entry.reasoning, entry.context_tokens, entry.note)
    for entry in config().llm.catalogue)
_BY_REF = {choice.ref: choice for choice in CATALOGUE}


def lookup(ref: str) -> ModelChoice | None:
    provider, model = parse_model_ref(ref)
    return _BY_REF.get(model_ref(provider, model))


def provider_base_url(spec: Provider) -> str | None:
    """Where ``spec`` is called: its override variable when set, else its fixed address."""
    if spec.name == LOCAL:
        return local_endpoint().base_url or None
    return (text(spec.base_url_env) if spec.base_url_env else None) or spec.base_url


def _provider_key(spec: Provider) -> str | None:
    if spec.key_env is None:
        return local_api_key()
    return credential(spec.key_env)


def _local_ready() -> bool:
    local = local_endpoint()
    return bool(local_api_key() and (local.base_url or local.own_model))


def provider_available(name: str) -> bool:
    """Whether calls to ``name`` can be made from here: its key is set."""
    spec = PROVIDER_SPECS.get(name)
    if spec is None:
        return False
    if spec.key_env is None:
        return _local_ready()
    return present(spec.key_env)


def missing_credential_message(provider: str, ref: str) -> str:
    spec = PROVIDER_SPECS.get(provider)
    if spec is None:
        return f"{ref} names an unknown provider {provider!r}; known providers are {', '.join(PROVIDERS)}"
    if spec.key_env is None:
        return (f"{ref} runs on this workspace's own local model server, which is not set up: set KHERAD_LLM_BASE_URL "
                f"in .env (and KHERAD_LLM_API_KEY if that server wants a key) and restart the workspace")
    return (f"{ref} needs {spec.key_env}, which is not set: add it to .env and restart the workspace, "
            f"or choose a model from a provider this workspace has a key for")


def unreachable_message(provider: str, ref: str) -> str:
    """Why ``ref`` cannot be called while its self-hosted server does not answer."""
    spec = PROVIDER_SPECS[provider]
    return (f"{ref} runs on {spec.label}, which is not answering at {endpoint(provider_base_url(spec))}: start that server, "
            f"or choose a model from a provider that is running")


def settings_for(ref: str, base: LLMSettings | None, *, persona: str = "eligibility",
                 temperature: float | None = None) -> LLMSettings:
    """The settings that call ``ref``.

    A local reference borrows everything but the model name from the
    deployment's settings (``base``), so its budgets, timeout and server
    passthrough carry over. A hosted reference gets that provider's endpoint
    and key, and a budget sized for a reasoning model when it is one; the
    deployment's server passthrough is the local server's business and is not
    sent to anyone else. A missing key is not an error here -- the review
    might be configured before the key arrives -- but the first call says so.
    """
    provider, model = parse_model_ref(ref)
    chosen = temperature if temperature is not None else (base.temperature if base else 0.0)
    if provider == LOCAL:
        if base is not None and base.provider == LOCAL:
            return replace(base, model=model, persona=persona, temperature=chosen)
        local = local_endpoint()
        return LLMSettings(model=model, persona=persona, temperature=chosen,
                           api_key=local_api_key(), base_url=local.own_base_url or None,
                           reasoning_effort=local.reasoning_effort)
    spec = PROVIDER_SPECS[provider]
    entry = lookup(ref)
    reasoning = entry.reasoning if entry else spec.reasons_by_default
    budget = max(base.max_output_tokens if base else 0,
                 REASONING_OUTPUT_TOKENS if reasoning else HOSTED_OUTPUT_TOKENS)
    timeout = max(base.timeout if base else DEFAULT_TIMEOUT, REASONING_TIMEOUT if reasoning else DEFAULT_TIMEOUT)
    return LLMSettings(model=model, provider=provider, base_url=provider_base_url(spec),
                       api_key=(text(spec.key_env) if spec.key_env else None) or None, temperature=chosen,
                       max_retries=base.max_retries if base else 2, timeout=timeout, persona=persona,
                       max_output_tokens=budget, reasoning=reasoning)


UP, DOWN, UNKNOWN = "up", "down", "unknown"


@dataclass(frozen=True)
class EndpointState:
    """What a self-hosted server said when it was asked for its models.

    ``down`` is only a refused or timed-out connection: nothing is listening.
    An endpoint that answered something unexpected is ``unknown``, and that
    never turns its models off -- it may well serve them.
    """

    status: str
    models: list[str] | None = None


def probe_endpoint(base_url: str | None, api_key: str | None = None, *, get: Any = None,
                   timeout: float = 3.0) -> EndpointState:
    """Ask an OpenAI-compatible endpoint's ``/models`` whether it is up and what it serves."""
    if not base_url:
        return EndpointState(UNKNOWN)
    if get is None:
        import requests
        get = requests.get
    try:
        response = get(base_url.rstrip("/") + "/models",
                       headers={"Authorization": f"Bearer {api_key}"} if api_key else {}, timeout=timeout)
    except OSError:
        # requests' ConnectionError and Timeout are both OSErrors.
        return EndpointState(DOWN)
    except Exception:
        return EndpointState(UNKNOWN)
    try:
        if getattr(response, "status_code", None) != 200:
            return EndpointState(UNKNOWN)
        data = response.json().get("data")
    except Exception:
        return EndpointState(UNKNOWN)
    if not isinstance(data, list):
        return EndpointState(UNKNOWN)
    return EndpointState(UP, sorted({str(item.get("id")) for item in data if isinstance(item, dict) and item.get("id")}))


def offered(spec: Provider, models: list[str]) -> list[str]:
    """The ones among ``models`` the deployment offers from ``spec``: all, unless it names patterns.

    9router lists 773 models across every provider it knows, whether or not an
    account is connected for it; the menu offers its free ones unless
    NINEROUTER_MODELS says otherwise (``*`` for all of them).
    """
    raw = (text(spec.offer_env) if spec.offer_env else None) or spec.offer_default
    patterns = [p.strip().lower() for p in (raw or "").split(",") if p.strip()]
    if not patterns:
        return models
    return [m for m in models if any(fnmatchcase(m.lower(), p) for p in patterns)]


def endpoint_states(*, get: Any = None, timeout: float = 2.0) -> dict[str, EndpointState]:
    """Each configured self-hosted provider, asked now. Called by the running workspace only."""
    states = {}
    for spec in PROVIDER_SPECS.values():
        if spec.self_hosted and provider_available(spec.name):
            state = probe_endpoint(provider_base_url(spec), _provider_key(spec), get=get, timeout=timeout)
            if state.models is not None:
                state = EndpointState(state.status, offered(spec, state.models))
            states[spec.name] = state
    return states


def local_models(base_url: str | None = None, api_key: str | None = None, *, get: Any = None,
                 timeout: float = 3.0) -> list[str] | None:
    """The models the local endpoint serves, from its OpenAI-compatible ``/models``, or None if it cannot say.

    Ollama, vLLM and LM Studio all answer it. None -- the endpoint is not
    configured, not reachable, or answers something else -- means "unknown",
    never "none installed": a check built on this must let an unknown pass.
    """
    base = base_url or local_endpoint().base_url
    key = api_key or local_api_key()
    return probe_endpoint(base, key, get=get, timeout=timeout).models


def local_model_digests(base_url: str | None, api_key: str | None = None, *, get: Any = None,
                        timeout: float = 3.0) -> dict[str, str] | None:
    """Each model the local endpoint holds, by name, with the digest of its weights; None if it cannot say.

    From Ollama's native ``/api/tags`` beside the OpenAI-compatible ``/v1``: a
    tag such as ``qwen3:latest`` names whatever was pulled last, and the digest
    is what says which weights answered. vLLM, LM Studio and llama.cpp have no
    such listing, and for them this is None -- unknown, not unpinned.
    """
    if not base_url:
        return None
    root = base_url.rstrip("/")
    root = root[:-3] if root.endswith("/v1") else root
    if get is None:
        import requests
        get = requests.get
    try:
        response = get(root + "/api/tags", headers={"Authorization": f"Bearer {api_key}"} if api_key else {},
                       timeout=timeout)
        if getattr(response, "status_code", None) != 200:
            return None
        models = response.json().get("models")
    except Exception:
        return None
    if not isinstance(models, list):
        return None
    return {str(item["name"]): str(item["digest"]) for item in models
            if isinstance(item, dict) and item.get("name") and item.get("digest")}


def local_models_on_cpu(base_url: str | None = None, api_key: str | None = None, *, get: Any = None,
                        timeout: float = 2.0) -> list[dict[str, Any]] | None:
    """The models the local endpoint has loaded that are not wholly on a GPU; None if it cannot say.

    From Ollama's native ``/api/ps``, which gives each loaded model's size and
    how much of it sits in GPU memory. A model on the CPU answers, correctly
    and many times slower, so nothing fails and a run simply appears stuck;
    that is what happened after a reboot in which Ollama started before the
    GPU driver. Each entry is ``{"model", "gpu_percent"}``. An empty list means
    every loaded model is on the GPU, or none is loaded yet. vLLM, LM Studio
    and llama.cpp have no such listing, and for them this is None.
    """
    base = base_url or local_endpoint().base_url
    if not base:
        return None
    root = base.rstrip("/")
    root = root[:-3] if root.endswith("/v1") else root
    if get is None:
        import requests
        get = requests.get
    key = api_key or local_api_key()
    try:
        response = get(root + "/api/ps", headers={"Authorization": f"Bearer {key}"} if key else {}, timeout=timeout)
        if getattr(response, "status_code", None) != 200:
            return None
        models = response.json().get("models")
    except Exception:
        return None
    if not isinstance(models, list):
        return None
    slow = []
    for item in models:
        if not isinstance(item, dict) or not item.get("name"):
            continue
        size, on_gpu = item.get("size"), item.get("size_vram")
        if not isinstance(size, (int, float)) or size <= 0 or not isinstance(on_gpu, (int, float)):
            continue
        if on_gpu < size:
            slow.append({"model": str(item["name"]), "gpu_percent": int(100 * on_gpu / size)})
    return slow


def missing_local_models(refs: list[str], installed: list[str] | None) -> list[str]:
    """The local-endpoint models among ``refs`` that ``installed`` does not list; none when it is unknown."""
    if installed is None:
        return []
    have = set(installed)
    missing = []
    for ref in refs:
        provider, model = parse_model_ref(ref)
        if ref and provider == LOCAL and model and model not in have and model not in missing:
            missing.append(model)
    return missing


def catalogue_payload(local_model: str | None = None, installed: list[str] | None = None,
                      states: dict[str, EndpointState] | None = None) -> dict[str, Any]:
    """What the model drop-downs offer: every provider, whether it can be called now, and its models.

    ``local_model`` is the deployment's own model (KHERAD_LLM_MODEL), listed
    first under the local endpoint when the catalogue does not already carry it.
    ``installed`` is what the local endpoint serves, where it could be asked:
    each local model is then marked installed or not, and an installed model
    the catalogue does not list is offered too. The catalogue suggested two
    models nobody had pulled, and a review chose them.

    ``states`` is what each self-hosted server said just now
    (``endpoint_states``). One that is down is listed as unavailable, so its
    models are off until it is started again; a gateway's models are the ones
    it lists, since no catalogue can know what a gateway routes to.
    """
    states = states or {}
    if installed is None and LOCAL in states:
        installed = states[LOCAL].models
    choices = list(CATALOGUE)
    if local_model and lookup(local_model) is None:
        choices.insert(0, ModelChoice(LOCAL, local_model, local_model, False, None, "this workspace's configured model"))
    known = {c.model for c in choices if c.provider == LOCAL}
    for name in installed or []:
        if name not in known:
            choices.append(ModelChoice(LOCAL, name, name, False, None, "installed on this workspace's local model server"))
    served = {name: state.models for name, state in states.items() if name != LOCAL and state.models is not None}
    for provider, names in served.items():
        listed = {c.model for c in choices if c.provider == provider}
        choices.extend(ModelChoice(provider, name, name, False, None, f"served by {PROVIDER_SPECS[provider].label}")
                       for name in names if name not in listed)

    def is_installed(c: ModelChoice) -> bool | None:
        if c.provider == LOCAL:
            return (c.model in installed) if installed is not None else None
        return (c.model in served[c.provider]) if c.provider in served else None

    def status(name: str) -> str | None:
        return states[name].status if name in states else None

    return {
        "providers": [{"name": spec.name, "label": spec.label, "key_env": spec.key_env,
                       "configured": provider_available(spec.name), "status": status(spec.name),
                       "endpoint": endpoint(provider_base_url(spec)) if spec.self_hosted else None,
                       "available": provider_available(spec.name) and status(spec.name) != DOWN}
                      for spec in PROVIDER_SPECS.values()],
        "models": [{"ref": c.ref, "provider": c.provider, "model": c.model, "label": c.label,
                    "reasoning": c.reasoning, "context_tokens": c.context_tokens, "note": c.note,
                    "installed": is_installed(c)}
                   for c in choices],
        "installed_known": installed is not None,
        "local_model": local_model,
    }
