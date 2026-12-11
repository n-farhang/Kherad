"""What a run executes under: the code, the runtime and the model settings.

Every provenance event names its model and prompt version, and nothing named
the code. Two runs of one protocol on one model can still screen differently
because the evaluator code between them changed, and the ledger could not say
which build decided a record. This reads that identity once per process, which
is also the right granularity: a running server holds the code it started with,
whatever the working tree says later.

Reading git and the environment is I/O, so it lives here; deciding whether a
run's environment is new, and what the report says about it, is a pure rule in
``domain/run_environment.py``.
"""
from __future__ import annotations

import functools
import platform
import subprocess
import time
from importlib import metadata
from pathlib import Path
from typing import Any, Callable, Iterable
from urllib.parse import urlparse

from kherad.domain.model_slots import LOCAL
from kherad.infrastructure.config import settings as runtime_settings
from kherad.infrastructure.llm import LLMSettings

#: The checkout this package runs from, when it runs from one. An installed
#: package has no working tree, and its version is then the whole identity.
_PACKAGE_ROOT = Path(__file__).resolve().parents[3]


def _git(*args: str) -> str | None:
    try:
        done = subprocess.run(["git", "-C", str(_PACKAGE_ROOT), *args], capture_output=True, text=True, timeout=5)
    except (OSError, subprocess.SubprocessError):
        return None
    return done.stdout.strip() if done.returncode == 0 else None


@functools.lru_cache(maxsize=1)
def code_identity() -> dict[str, Any]:
    """The build that is running: package version, commit, and whether the tree was edited.

    ``git_dirty`` is what makes a commit worth citing: a commit with local edits
    on top is not the code that ran. Both are ``None`` outside a checkout, and
    for a checkout that is not this package's own (an enclosing repository would
    otherwise lend its commit to code it does not contain).
    """
    try:
        version: str | None = metadata.version("kherad")
    except metadata.PackageNotFoundError:
        version = None
    toplevel = _git("rev-parse", "--show-toplevel")
    commit = dirty = None
    if toplevel and Path(toplevel).resolve() == _PACKAGE_ROOT:
        commit = _git("rev-parse", "HEAD")
        # Untracked files count only inside the package: a new module that is
        # imported is code that ran and is in no commit, while the untracked
        # notes and assets beside a checkout are not code at all.
        status = _git("status", "--porcelain", "--untracked-files=normal", "--", "src", "pyproject.toml")
        dirty = None if status is None else bool(status)
    return {"kherad_version": version, "git_commit": commit, "git_dirty": dirty,
            # System and architecture, not the kernel release: a routine kernel
            # patch would otherwise split one run into two environments.
            "python": platform.python_version(), "platform": f"{platform.system()}-{platform.machine()}"}


def endpoint(base_url: str | None) -> str | None:
    """Scheme, host and port only: a URL can carry a user, a password or a key in its path or query."""
    if not base_url:
        return None
    parsed = urlparse(base_url)
    if not parsed.hostname:
        return None
    port = f":{parsed.port}" if parsed.port else ""
    return f"{parsed.scheme}://{parsed.hostname}{port}"


#: Keys of a passthrough request body whose values are not recorded.
_CREDENTIAL = ("key", "token", "secret", "auth", "password")


def _redacted(value: Any) -> Any:
    if isinstance(value, dict):
        return {k: "<redacted>" if any(c in str(k).lower() for c in _CREDENTIAL) else _redacted(v)
                for k, v in sorted(value.items())}
    if isinstance(value, list):
        return [_redacted(v) for v in value]
    return value


#: How long a digest listing is trusted. Long enough that a run does not ask
#: the endpoint before every step, short enough that a model pulled while the
#: workspace runs is noticed before many steps have run on it.
DIGEST_TTL_SECONDS = 60.0
_digests: dict[str, tuple[float, dict[str, str] | None]] = {}


def served_digest(settings: LLMSettings) -> str | None:
    """The digest of the weights a local model name currently means, when the endpoint says.

    Asked only when ``KHERAD_RECORD_MODEL_DIGESTS=1``, which the command line
    sets for every command it runs: the tests compose reviews against a local
    endpoint address, and must not reach whatever answers there.
    """
    if not runtime_settings().provenance.record_model_digests or settings.provider != LOCAL:
        return None
    if not settings.base_url:
        return None
    from kherad.infrastructure.providers import local_model_digests
    now = time.monotonic()
    cached = _digests.get(settings.base_url)
    if cached is None or now - cached[0] > DIGEST_TTL_SECONDS:
        cached = (now, local_model_digests(settings.base_url, settings.api_key))
        _digests[settings.base_url] = cached
    listing = cached[1] or {}
    name = settings.model
    return listing.get(name) or (listing.get(f"{name}:latest") if ":" not in name else None)


def model_identity(settings: LLMSettings, digest: str | None = None) -> dict[str, Any]:
    """The settings that change what a model answers. Never the key.

    ``extra_body`` is the deployment's passthrough (``KHERAD_LLM_EXTRA_BODY``):
    sampling parameters a server accepts beyond the standard ones change the
    answer as much as the temperature does.
    """
    body = ((settings.extra or {}).get("extra") or {}).get("extra_body")
    return {"ref": settings.ref, "provider": settings.provider, "persona": settings.persona,
            "endpoint": endpoint(settings.base_url), "temperature": settings.temperature,
            "max_output_tokens": settings.max_output_tokens, "reasoning": settings.reasoning,
            "reasoning_effort": settings.reasoning_effort, "extra_body": _redacted(body) if body else None,
            "digest": digest}


def switches() -> dict[str, Any]:
    """Deployment settings that change what the agents do or what a document is read with."""
    chosen = runtime_settings()
    return {"agentic": chosen.agentic.enabled, "ocr": chosen.ocr.backend, "automated_search": chosen.search.automated}


def capture_environment(models: Iterable[LLMSettings | None], *, heuristic: bool = False,
                        digest: Callable[[LLMSettings], str | None] | None = None) -> dict[str, Any]:
    """The whole identity of a run, in a canonical order so equal environments compare equal.

    ``digest`` resolves the weights behind each model name (``served_digest``);
    without it none is recorded.
    """
    seen = {}
    for settings in models:
        if settings is not None:
            identity = model_identity(settings, digest(settings) if digest else None)
            seen[tuple(sorted((k, str(v)) for k, v in identity.items()))] = identity
    return {"code": code_identity(), "models": [seen[key] for key in sorted(seen)],
            "heuristic_evaluators": heuristic, "switches": switches()}
