"""Say what a model needs before the workspace starts, and how to supply it.

A workspace with no model, or with one that does not answer, still starts: it
runs on placeholders, or turns the model off in the menu. Both are easy to miss
and neither says what to install. This asks the configured endpoints once and
prints one line per finding: ``ok`` for what is in place, ``fix`` for what is
not, with the command that supplies it. ``run-workspace.sh`` and the container
entrypoint run it before serving; it reports and never stops a start.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from typing import Any

from kherad.domain.model_slots import LOCAL
from kherad.infrastructure.config import local_endpoint, present
from kherad.infrastructure.environment import endpoint
from kherad.infrastructure.llm import local_api_key
from kherad.infrastructure.providers import DOWN, PROVIDER_SPECS, UP, probe_endpoint, provider_base_url


@dataclass(frozen=True)
class Finding:
    ok: bool
    text: str

    def line(self) -> str:
        return f"{'ok ' if self.ok else 'fix'}       : {self.text}"


def _not_answering(address: str | None, container: bool) -> str:
    text = (f"the local model server is not answering at {address}. If it is Ollama: check it is installed "
            "(`ollama --version`; the README's Models section says where to get it) and running (`ollama serve`, "
            "or open the Ollama app), then start the workspace again.")
    if container:
        text += (" From inside a container the host's server is host.docker.internal, not 127.0.0.1. On Linux an "
                 "Ollama listening on 127.0.0.1 only is out of the container's reach: start with "
                 "`docker compose -f compose.yaml -f compose.host.yaml up -d`, or run Ollama with OLLAMA_HOST=0.0.0.0.")
    return text


def _installed(model: str, models: list[str]) -> bool:
    # Ollama lists `name:latest` for a model asked for as `name`.
    return model in models or f"{model}:latest" in models


def _local(container: bool, get: Any) -> list[Finding]:
    local = local_endpoint()
    if not local.base_url:
        if local.model:
            return [Finding(False, f"KHERAD_LLM_MODEL is {local.model} but KHERAD_LLM_BASE_URL is not set: add the "
                                   "address of the server that runs it to .env")]
        return []
    address = endpoint(local.base_url)
    state = probe_endpoint(local.base_url, local_api_key(), get=get)
    if state.status == DOWN:
        return [Finding(False, _not_answering(address, container))]
    if state.status != UP or state.models is None:
        return [Finding(True, f"something answers at {address}, but not with a model list; "
                              "a model there cannot be checked before it is called")]
    have = ", ".join(state.models) or "none"
    if not local.model:
        return [Finding(False, f"the model server at {address} is up but KHERAD_LLM_MODEL is not set: "
                               f"set it in .env to one of the installed models ({have})")]
    if not _installed(local.model, state.models):
        return [Finding(False, f"the model server at {address} is up but does not have {local.model}. If it is "
                               f"Ollama: `ollama pull {local.model}`. Installed: {have}")]
    return [Finding(True, f"{local.model} is installed on the model server at {address}")]


def _others(get: Any) -> list[Finding]:
    """The providers beside the local endpoint: a gateway is asked, a hosted one only has a key."""
    found = []
    for spec in PROVIDER_SPECS.values():
        if spec.name == LOCAL or not present(spec.key_env):
            continue
        if not spec.self_hosted:
            found.append(Finding(True, f"{spec.key_env} is set: {spec.name}:<model> can be named in a review"))
            continue
        address = endpoint(provider_base_url(spec))
        if probe_endpoint(provider_base_url(spec), get=get).status == DOWN:
            found.append(Finding(False, f"{spec.key_env} is set but {spec.label} is not answering at {address}: "
                                        "start it (./run-workspace.sh does when it is installed) or its models show as off"))
        else:
            found.append(Finding(True, f"{spec.label} answers at {address}"))
    return found


def findings(*, container: bool = False, get: Any = None) -> list[Finding]:
    found = _local(container, get) + _others(get)
    if not found:
        found.append(Finding(False, "no model is configured, so the agents run on rule-based stand-ins (no AI model set up) and a review "
                                    "cannot be completed. Copy .env.example to .env and either set KHERAD_LLM_MODEL "
                                    "and KHERAD_LLM_BASE_URL for a local server such as Ollama, or set a provider key "
                                    "(the README's Models section has each step)"))
    return found


def cmd_doctor(args: argparse.Namespace, get: Any = None) -> None:
    found = findings(container=args.container, get=get)
    for finding in found:
        print(finding.line(), flush=True)
    if not all(finding.ok for finding in found):
        raise SystemExit(1)
