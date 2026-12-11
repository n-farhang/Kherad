"""Model-selected OA routes, with deterministic download and identity verification.

A copy that is not confirmed to be the record's paper is held, not discarded:
the agent keeps trying routes, and the held copy is assessed with a warning if
none of them has the record's own paper."""
from __future__ import annotations

import copy
from typing import Any

from kherad.application.agentic.capabilities import OA_ROUTES, SUPPLIED
from kherad.domain.contracts import Action, Observation
from kherad.domain.state.keys import Phase
from kherad.infrastructure.prompts import prompts

PROMPTS = prompts("retrieval_agent")


def try_route(tool: Any, state: dict, action: Action, session: dict, name: str) -> Observation:
    tried = session.setdefault("routes_tried", [])
    if name not in OA_ROUTES or name in tried:
        raise PermissionError("route is unavailable or has already been attempted")
    route = next((r for r in tool.routes if r.name == name), None)
    if route is None:
        raise PermissionError("route is not configured")
    tried.append(name)
    selected = copy.copy(tool)
    selected.routes = [route]
    selected.downloader = None
    observation = selected.execute(state, action)
    result = dict(observation.result)
    key = action.input["record_key"]
    entry = result["state_update"][Phase.RETRIEVAL.collection][key]
    attempts = session.setdefault("retrieval_attempts", [])
    attempts.extend(entry.get("attempts") or [])
    # A network copy that is not confirmed to be the record's paper does not end
    # the search: it is held while the agent tries the other routes, and is what
    # gets assessed -- with the mismatch as a warning -- if none has the paper.
    unconfirmed = name != SUPPLIED and entry["available"] and not entry.get("verified")
    if unconfirmed and "fallback_copy" not in session:
        session["fallback_copy"] = copy.deepcopy(result)
    if (unconfirmed or not entry["available"]) and "fallback_copy" in session:
        result = copy.deepcopy(session["fallback_copy"])
        entry = result["state_update"][Phase.RETRIEVAL.collection][key]
        result["available"] = False  # to the agent: keep looking for the record's own copy
        result["holding"] = PROMPTS.text("holding")
    entry["attempts"] = list(attempts)
    result["attempts"] = list(attempts)
    return Observation(True, result=result, source_references=observation.source_references,
                       uncertainty=entry.get("failure_reason") or entry.get("verification"))


def supplied_first(tool: Any, state: dict, action: Action, session: dict) -> Observation | None:
    """The reviewer's own file, tried before the model is asked; its observation when it was used.

    A file the reviewer supplied is the copy the review means to read, and the
    non-agentic retriever tries it first. Left to the model it was one route
    among six: a review whose reviewer had uploaded the paper two days earlier
    had it fetched from Europe PMC instead. So it is never the model's choice:
    it is taken here, and the model chooses among the open-access routes only.
    """
    if SUPPLIED in session.get("routes_tried", []) or not any(r.name == SUPPLIED for r in tool.routes):
        return None
    observation = try_route(tool, state, action, session, SUPPLIED)
    return observation if observation.result.get("available") else None


def unavailable(tool: Any, state: dict, action: Action, session: dict, reason: str) -> Observation:
    selected = copy.copy(tool)
    selected.routes = []
    selected.downloader = None
    observation = selected.execute(state, action)
    result = dict(observation.result)
    entry = result["state_update"][Phase.RETRIEVAL.collection][action.input["record_key"]]
    entry["failure_reason"] = reason
    entry["attempts"] = session.get("retrieval_attempts", [])
    result["attempts"] = entry["attempts"]
    return Observation(True, result=result, uncertainty=reason)
