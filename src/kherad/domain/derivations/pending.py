"""What the review is waiting for a person to answer.

An open checkpoint, typed by what it asks: a decision on a record, an
approval, an adjudication, a selection, a search revision, or a
planner escalation. Also what a runner resolved on a person's behalf,
which is counted apart because it is not a judgement."""
from __future__ import annotations

from typing import Any

from kherad.domain.derivations.summary import ACTION_STAGES, GATE_STAGES, GATE_TITLES
from kherad.domain.state.keys import Gate, StateKey


def pending_actions(state: dict[str, Any]) -> list[dict[str, Any]]:
    """Open human checkpoints, derived from the durable queue and pending gate."""
    actions: list[dict[str, Any]] = []
    pending_gate = state.get(StateKey.PENDING_GATE)
    for item in state.get(StateKey.HUMAN_REVIEW_QUEUE, []) or []:
        if item.get("status") != "open":
            continue
        gate = item.get("gate")
        inputs = item.get("input", {}) or {}
        target = inputs.get("target")
        target_id = inputs.get("target_id") or inputs.get("report_id")
        if gate == Gate.EVIDENCE_HUMAN_REVIEW:
            stage = "screening" if target == "screening" else "eligibility"
            kind = "evidence_decision"
            title = ("Title/abstract screening decision" if target == "screening"
                     else "Full-text eligibility decision")
        elif gate == Gate.RISK_BIAS_HUMAN_REVIEW:
            stage, kind, title = "risk_of_bias", "adjudication", GATE_TITLES[gate]
        elif gate == Gate.SELECT_RISK_FRAMEWORK:
            stage, kind, title = "risk_of_bias", "selection", GATE_TITLES[gate]
        elif gate == Gate.APPROVE_SEARCH_REVISION:
            stage, kind, title = "search", "search_revision", GATE_TITLES[gate]
        elif gate == Gate.PLANNER_ESCALATION:
            # The concern is about the action it held back, so it belongs to that stage.
            stage = ACTION_STAGES.get(inputs.get("deferred_action") or "", "planning")
            kind, title = "planner_escalation", GATE_TITLES[gate]
        else:
            stage = GATE_STAGES.get(gate, "planning")
            kind = "approval"
            title = GATE_TITLES.get(gate, gate.replace("_", " "))
        record = ((state.get(StateKey.RECORDS) or {}) or {}).get(target_id or "", {}) if target_id else {}
        entry = {
            "gate": gate, "gate_id": item.get("gate_id"), "stage": stage, "kind": kind,
            "title": title, "target": target, "target_id": target_id,
            "record_title": record.get("title"),
            "reason": inputs.get("reason"),
            "study_design": inputs.get("study_design"),
            "is_current": gate == pending_gate,
        }
        if gate == Gate.PLANNER_ESCALATION:
            planner = inputs.get("planner") or {}
            entry.update({"concern": inputs.get("concern"),
                          "deferred_action": inputs.get("deferred_action"),
                          "rationale": planner.get("rationale"),
                          "model_version": planner.get("model_version")})
        if kind == "search_revision":
            entry.update({key: inputs.get(key) for key in
                          ("source", "previous_query", "proposed_query", "concept_block",
                           "change", "rationale", "expected_effect", "probe", "model_version")})
            if inputs.get("agent_probes"):
                entry["agent_probes"] = inputs["agent_probes"]
        actions.append(entry)
    return actions

def automated_approvals(state: dict[str, Any]) -> list[dict[str, Any]]:
    """Checkpoints an unattended runner resolved rather than a reviewer.

    A review that ran unattended is a different scientific object from one a
    person walked through, and the difference has to be visible wherever the
    review is read: in the workspace, in the PRISMA automation disclosure, and
    in the completion audit.
    """
    return [
        {"gate": item.get("gate"), "stage": GATE_STAGES.get(str(item.get("gate")), "planning"),
         "title": GATE_TITLES.get(str(item.get("gate")), str(item.get("gate") or "").replace("_", " ")),
         "reviewer": item.get("reviewer"), "decision": item.get("decision"), "note": item.get("note")}
        for item in (state.get(StateKey.HUMAN_REVIEW_QUEUE) or [])
        if item.get("automated") is True and item.get("status") == "resolved"
    ]
