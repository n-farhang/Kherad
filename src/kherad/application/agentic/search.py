"""Draft, test and propose one query revision; applying it stays the reviewer's gate.

The search agent may probe as many candidate queries as its budget allows, read
what each returns, and compare them before choosing one. It cannot apply a query:
a proposal lands in ``pending_revision`` with the probe already attached, and the
search delegate takes it to the ``approve_search_revision`` gate exactly as it
does a strategist's proposal. A query the reviewer has not approved never runs
as a search -- probing asks for one page, and nothing it returns is ingested.
"""
from __future__ import annotations

from typing import Any

from kherad.agents.search.diagnostics import build_diagnostics, validate_query
from kherad.agents.search.strategist import MAX_RATIONALE, SearchProposal
from kherad.application.agentic.capabilities import schema
from kherad.domain.contracts import Action, Observation
from kherad.domain.state import utc_now
from kherad.infrastructure.prompts import prompts

#: The guidance and the tool descriptions, from ``search_revision.prompt.yaml`` beside this module.
PROMPTS = prompts("search_revision")

SEARCH_PROMPT_VERSION = PROMPTS.version
MAX_PROBES = 6
SAMPLE_SIZE = 5
SEARCH_TOOLS = frozenset({"probe_query", "propose_revision", "conclude_search"})

GUIDANCE = PROMPTS.text("guidance")


def search_capabilities(sources: list[str]) -> list[dict[str, Any]]:
    source = {"type": "string", "enum": list(sources)}
    query = {"type": "string", "minLength": 1, "maxLength": 8000}
    text = {"type": "string", "minLength": 1, "maxLength": MAX_RATIONALE}
    return [
        schema("probe_query", {"source": source, "query": query}, ["source", "query"], described_in=PROMPTS),
        schema("propose_revision",
               {"source": source, "proposed_query": query, "rationale": text,
                "concept_block": {"type": "string", "minLength": 1, "maxLength": 200},
                "change": {"type": "string", "enum": ["broaden", "narrow", "fix_syntax"]},
                "expected_effect": {"type": "string", "minLength": 1, "maxLength": 800}},
               ["source", "proposed_query", "rationale", "change"], described_in=PROMPTS),
        schema("conclude_search", {"rationale": text}, ["rationale"], described_in=PROMPTS),
    ]


def dispatch(tool: Any, adapters: dict[str, Any], state: dict[str, Any], action: Action,
             session: dict[str, Any], name: str, args: dict[str, Any],
             model: str) -> dict[str, Any] | Observation:
    """A dict is an observation for the model; an Observation is the task's result."""
    if name == "probe_query":
        return probe(adapters, action, session, args["source"], args["query"])
    if name == "propose_revision":
        return propose(tool, state, action, session, args, model)
    return conclude(state, action, args["rationale"])


def _sources(action: Action) -> list[str]:
    return list(action.input.get("sources") or [])


def _approved(action: Action, source: str) -> str | None:
    if source not in _sources(action):
        raise PermissionError(f"{source} is not a database in this review")
    return (action.input.get("queries") or {}).get(source)


def probe(adapters: dict[str, Any], action: Action, session: dict[str, Any],
          source: str, query: str) -> dict[str, Any]:
    approved = _approved(action, source)
    probes = session.setdefault("probes", [])
    if len(probes) >= MAX_PROBES:
        raise ValueError(f"probe budget of {MAX_PROBES} spent; propose a revision or conclude")
    adapter = adapters.get(source)
    if adapter is None or not getattr(adapter, "ready", True):
        raise PermissionError(f"{source} cannot be searched from here")
    entry: dict[str, Any] = {"source": source, "query": query.strip(),
                             "validation": validate_query(source, query, previous=approved)}
    if entry["validation"]:
        # A malformed query is not worth a request.
        entry.update(total_available=None, returned=0, sample_titles=[], error=None, probed_at=None)
    else:
        entry["probed_at"] = utc_now()
        try:
            page = adapter.search(entry["query"], page=1, page_size=SAMPLE_SIZE)
            entry.update(total_available=page.total_available, returned=len(page.records), error=None,
                         sample_titles=[str(r.title or "")[:200] for r in page.records[:SAMPLE_SIZE]])
        except Exception as exc:
            entry.update(total_available=None, returned=0, sample_titles=[], error=str(exc)[:500])
    probes.append(entry)
    return {**entry, "is_approved_query": entry["query"] == (approved or "").strip(),
            "probes_left": MAX_PROBES - len(probes)}


def propose(tool: Any, state: dict[str, Any], action: Action, session: dict[str, Any],
            args: dict[str, Any], model: str) -> Observation:
    source, query = args["source"], args["proposed_query"].strip()
    approved = _approved(action, source)
    diagnostics = build_diagnostics(state, _sources(action))
    if diagnostics.revisions_applied >= getattr(tool, "max_revisions", 3):
        raise ValueError("the agreed limit on query revisions has been reached; conclude instead")
    if source in {item.get("source") for item in diagnostics.rejected_revisions}:
        raise ValueError(f"the reviewer already rejected a revision for {source}; conclude instead")
    if query == (approved or "").strip():
        raise ValueError("the proposal is the approved query unchanged")
    problems = validate_query(source, query, previous=approved)
    if problems:
        raise ValueError("the proposal failed validation: " + "; ".join(problems))
    tested = [p for p in session.get("probes", [])
              if p["source"] == source and p["query"] == query and not p["error"] and not p["validation"]]
    if not tested:
        raise ValueError("probe this exact query successfully before proposing it")
    probe = tested[-1]
    proposal = SearchProposal(
        "revise", args["rationale"], source=source, proposed_query=query,
        concept_block=args.get("concept_block"), change=args["change"],
        expected_effect=args.get("expected_effect"), model_version=model,
        prompt_version=SEARCH_PROMPT_VERSION).to_dict()
    # The probe the reviewer sees is the one the agent chose on; the rest are its comparison.
    proposal["probe"] = {k: probe[k] for k in ("total_available", "returned", "probed_at", "error",
                                              "sample_titles")}
    proposal["agent_probes"] = list(session.get("probes", []))
    update = {"search_diagnostics": diagnostics.to_dict(), "pending_revision": proposal,
              "search_strategy_conclusion": None}
    return Observation(True, result={"state_update": update, "proposal": proposal},
                       source_references=[f"database://{source}"])


def conclude(state: dict[str, Any], action: Action, rationale: str) -> Observation:
    diagnostics = build_diagnostics(state, _sources(action))
    proposal = SearchProposal("conclude", rationale).to_dict()
    update = {"search_diagnostics": diagnostics.to_dict(), "pending_revision": None,
              "search_strategy_conclusion": rationale}
    return Observation(True, result={"state_update": update, "proposal": proposal},
                       source_references=[f"database://{name}" for name in _sources(action)])
