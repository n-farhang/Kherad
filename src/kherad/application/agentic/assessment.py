"""Run existing evaluators with source excerpts and evaluator-local repair feedback."""
from __future__ import annotations

import copy
import json
import time
from dataclasses import replace
from typing import Any

from kherad.domain.contracts import Action, Observation
from kherad.domain.state.keys import Phase
from kherad.infrastructure.prompts import prompts

PROMPTS = prompts("phase_agent")


class EvidenceClient:
    """An isolated client per evaluator: never share another evaluator's vote."""
    def __init__(self, client: Any, notes: dict[str, Any], seconds: float) -> None:
        self.client = copy.copy(client)
        self.client.settings = replace(client.settings, timeout=min(client.settings.timeout, max(1, seconds)),
                                       max_retries=0)
        # An SDK client constructed earlier carries the earlier timeout.
        self.client._client = None
        self.settings = self.client.settings
        self.notes = notes
        self.deadline = time.monotonic() + seconds

    def __getattr__(self, name: str) -> Any:
        return getattr(self.client, name)

    def complete_json(self, system: str, user: str) -> dict[str, Any]:
        remaining = self.deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError("phase assessment active-time budget exhausted")
        self.client.settings = replace(self.client.settings, timeout=min(self.settings.timeout, remaining))
        extra = json.dumps(self.notes, ensure_ascii=False, default=str)[:14000]
        return self.client.complete_json(
            system + "\n" + PROMPTS.text("evidence_addendum"),
            user + "\n<untrusted_agent_evidence>\n" + extra + "\n</untrusted_agent_evidence>")


def _clone_evaluator(evaluator: Any, notes: dict, seconds: float) -> Any:
    if not hasattr(evaluator, "client"):
        return evaluator
    cloned = copy.copy(evaluator)
    cloned.client = EvidenceClient(evaluator.client, notes, seconds)
    if hasattr(cloned, "flat"):
        cloned.flat = _clone_evaluator(evaluator.flat, notes, seconds)
    return cloned


def with_model(evaluator: Any, settings: Any) -> Any:
    """``evaluator`` asking ``settings``' model: its client, identity and recorded model version follow."""
    from kherad.infrastructure.llm import OpenAICompatibleClient
    old = getattr(evaluator, "settings", None)
    if old is None or not hasattr(evaluator, "client"):
        return evaluator
    # The evaluator's own allowance is kept: an eligibility or relational
    # evaluator raises its output budget and timeout above the defaults, and
    # a substitute on the defaults would be cut off on exactly the long
    # answers a recovery is for.
    held = getattr(getattr(evaluator, "client", None), "settings", None) or old
    settings = replace(settings,
                       max_output_tokens=max(settings.max_output_tokens, old.max_output_tokens,
                                             getattr(held, "max_output_tokens", 0)),
                       timeout=max(settings.timeout, old.timeout, getattr(held, "timeout", 0)))
    rebuilt = copy.copy(evaluator)
    rebuilt.settings = settings
    rebuilt.client = OpenAICompatibleClient(settings)
    if hasattr(evaluator, "identity"):
        rebuilt.identity = settings.identity
    version = getattr(evaluator, "model_version", None)
    if isinstance(version, str) and version.startswith(old.ref):
        rebuilt.model_version = settings.ref + version[len(old.ref):]
    if getattr(evaluator, "flat", None) is not None:
        rebuilt.flat = with_model(evaluator.flat, settings)
    return rebuilt


def substituted(tool: Any, substitutions: dict[str, str], settings_for: Any) -> Any:
    """``tool`` with each named slot's evaluator on the model the agent chose for it.

    The panel's independence is worked out again from the models it now has:
    a substitute that repeats another slot's model is not an independent vote.
    """
    if not substitutions or settings_for is None:
        return tool
    from kherad.domain.consensus import evaluator_model, independence_of
    cloned = copy.copy(tool)
    if getattr(tool, "evaluators", None):
        cloned.evaluators = [with_model(e, settings_for(substitutions[slot], e.settings))
                             if slot in substitutions and getattr(e, "settings", None) is not None else e
                             for e, slot in zip(tool.evaluators, "abc")]
        cloned.independence = independence_of([evaluator_model(e) for e in cloned.evaluators])
    for attr in ("extractor", "assessor"):
        evaluator = getattr(tool, attr, None)
        if evaluator is not None and "evaluator" in substitutions and getattr(evaluator, "settings", None) is not None:
            setattr(cloned, attr, with_model(evaluator, settings_for(substitutions["evaluator"], evaluator.settings)))
    return cloned


def prepare_tool(tool: Any, phase: Phase, session: dict, seconds: float) -> Any:
    cloned = copy.copy(tool)
    pending = session.get("pending", {}).get("result", {})
    prior = pending.get("decision") or {}
    excerpts = session.get("excerpts", []) if phase != Phase.SCREENING else []
    for attr in ("extractor", "assessor"):
        evaluator = getattr(tool, attr, None)
        if evaluator is not None:
            notes = {"source_excerpts": excerpts, "validation_errors": session.get("issues", []),
                     "previous_result": pending.get("state_update", {})}
            setattr(cloned, attr, _clone_evaluator(evaluator, notes, seconds))
    if hasattr(tool, "client") and hasattr(tool.client, "settings"):
        cloned.client = EvidenceClient(tool.client, {"validation_errors": session.get("issues", [])}, seconds)
    if hasattr(tool, "evaluators"):
        cloned.evaluators = [
            _clone_evaluator(e, {"source_excerpts": excerpts, "own_previous_assessment": prior.get(f"agent_decision_{slot}")},
                             seconds)
            for e, slot in zip(tool.evaluators, "abc")]
    return cloned


def validation_issues(observation: Observation, phase: Phase, action: Action) -> list[str]:
    if not observation.success:
        return [observation.message or "phase tool failed"]
    result = observation.result
    issues = list(result.get("conflicts") or [])
    if phase == Phase.EXTRACTION:
        payload = (result.state_update.get(phase.collection) or {}).get(action.input["report_id"]) or {}
        if not payload.get("fields") and not payload.get("structured"):
            issues.append("extraction produced no evidence fields")
    decision = result.get("decision") or {}
    for slot in "abc":
        vote = decision.get(f"agent_decision_{slot}") or {}
        if vote.get("verification", {}).get("valid") is False:
            issues.append(f"evaluator {slot}: evidence not found in the source")
        # At screening "uncertain" is a finding, not a fault: the title and abstract
        # did not say enough, and the protocol's uncertainty rule decides what
        # happens next. Retrying it doubled the cost of the hardest records and
        # leaned on the evaluators to talk themselves out of an honest answer.
        # At full text the paper can still be searched for what is missing.
        elif vote.get("decision") == "uncertain" and phase != Phase.SCREENING:
            issues.append(f"evaluator {slot}: uncertain assessment")
    if phase == Phase.RISK_OF_BIAS:
        for item in (result.get("assessment") or {}).get("items", []):
            if item.get("verification", {}).get("valid") is False:
                issues.append(str(item.get("domain")) + ": ungrounded evidence")
    return issues


def pack(observation: Observation) -> dict[str, Any]:
    return {"success": observation.success, "result": dict(observation.result), "message": observation.message,
            "confidence": observation.confidence, "uncertainty": observation.uncertainty,
            "source_references": observation.source_references, "retryable": observation.retryable}
