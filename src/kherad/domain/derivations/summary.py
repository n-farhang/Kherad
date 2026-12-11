"""What one event says, and what a phase's decisions add up to.

The event summary is what the provenance ledger is read through: it
turns a row into the stage it belongs to, the kind of thing it was, and
who did it. The screening summary counts a phase's decisions the way
PRISMA needs them counted."""
from __future__ import annotations

import json
from typing import Any

from kherad.domain.consensus import REPLICATED, recorded_independence
from kherad.domain.derivations.records import final_decision
from kherad.domain.state.keys import Gate, Phase, StateKey


def _loads(value: Any) -> Any:
    if isinstance(value, (dict, list)) or value is None:
        return value
    try:
        return json.loads(value)
    except (TypeError, ValueError):
        return None

#: The input keys under which an event names the record it is about. Each tool
#: named it under the key it grew up with; ``record_id`` is the uploads'.
TARGET_KEYS = ("record_key", "report_id", "target_id", "record_id")
RECORD_REFERENCE = "record://"


def event_targets(inputs: dict[str, Any], source_references: list[Any] | None = None) -> list[str]:
    """The records an event is about, first the one its input names.

    Its input, under any of ``TARGET_KEYS``, or a ``record://`` source
    reference. The record page listed only the first three keys, so a full
    text uploaded for a record -- which says ``record_id`` -- never appeared
    among that record's events.
    """
    found = [value for key in TARGET_KEYS if isinstance(value := (inputs or {}).get(key), str) and value]
    found += [ref[len(RECORD_REFERENCE):] for ref in source_references or []
              if isinstance(ref, str) and ref.startswith(RECORD_REFERENCE) and len(ref) > len(RECORD_REFERENCE)]
    return list(dict.fromkeys(found))


def _references(event: dict[str, Any]) -> list[Any]:
    references = _loads(event.get("source_references_json"))
    if references is None:
        references = event.get("source_references")
    return list(references) if isinstance(references, list) else []


def event_summary(event: dict[str, Any]) -> dict[str, Any]:
    """A researcher-readable, compact view of one provenance event."""
    inputs = _loads(event.get("input_json")) or {}
    output = _loads(event.get("output_json")) or {}
    decision = _loads(event.get("decision_json"))
    human = _loads(event.get("human_review_json"))
    action = event.get("action") or ""
    stage = ACTION_STAGES.get(action) or GATE_STAGES.get(action)
    if action in {"human_review_requested", "human_decision_applied", "human_queue_item_resolved",
                  "human_vote_recorded", "human_decision_attributed"}:
        gate = output.get("state_update", {}).get(StateKey.PENDING_GATE) or inputs.get("gate")
        if gate not in GATE_STAGES and gate != Gate.EVIDENCE_HUMAN_REVIEW:
            gate = inputs.get("action_name") or gate
        if gate == Gate.EVIDENCE_HUMAN_REVIEW or inputs.get("target") in {"screening", "fulltext_eligibility"}:
            stage = "screening" if inputs.get("target") == "screening" else (
                "eligibility" if inputs.get("target") == "fulltext_eligibility" else stage)
        else:
            stage = GATE_STAGES.get(gate, stage)
    if action == "tool_failed":
        stage = ACTION_STAGES.get(inputs.get("action_name", ""), stage)
    if action == "escalation_rejected":
        gate = inputs.get("gate")
        stage = GATE_STAGES.get(gate) or ("screening" if inputs.get("target") == "screening" else "eligibility" if inputs.get("target") else stage)
    targets = event_targets(inputs, _references(event))
    target_id = targets[0] if targets else None
    state_update = output.get("state_update", {}) if isinstance(output, dict) else {}
    correction = agent_correction(output)
    return {**({"agent_correction": correction} if correction else {}),
        "sequence": event.get("sequence"),
        "event_id": event.get("event_id"),
        "timestamp": event.get("timestamp"),
        "agent": event.get("agent"),
        "action": action,
        "tool": event.get("tool"),
        "stage": stage,
        "target_id": target_id,
        "status_after": state_update.get("status") if isinstance(state_update, dict) else None,
        "uncertainty": event.get("uncertainty"),
        "confidence": event.get("confidence"),
        "model_version": event.get("model_version"),
        "prompt_version": event.get("prompt_version"),
        "decision": decision,
        "human": human,
        "parent_event": event.get("parent_event"),
        "kind": (
            "human" if (human and (action in GATE_STAGES or action == Gate.EVIDENCE_HUMAN_REVIEW)) or action in {"human_decision_applied", "human_queue_item_resolved", "human_vote_recorded", "human_decision_attributed",
                                  "review_configuration_updated", "metadata_search",
                                  "review_resumed", "retrieval_retry_requested", "duplicate_resolved",
                                  "human_decision_revised"} or event.get("agent") == "human"
            else "failure" if action in {"tool_failed", "escalation_rejected"}
            else "checkpoint" if action in {"human_review_requested"} or action in GATE_STAGES
            else "system" if action == "review_created"
            else "agent"
        ),
    }

def agent_correction(output: Any) -> str | None:
    """What an agent turn had refused and handed back to correct, when it had.

    A turn whose reply or call was refused is committed as an ordinary step --
    it did not fail; the agent is told why and tries again -- so the event list
    showed it as a step like any other and said nothing. Only a turn that is
    still in progress: a session that closed says why in its own stop reason.
    """
    result = output.get("result") if isinstance(output, dict) else None
    if not isinstance(result, dict) or not result.get("agent_pending"):
        return None
    last = (result.get("agent_step") or {}).get("last_call") if isinstance(result.get("agent_step"), dict) else None
    if not isinstance(last, dict):
        return None
    if last.get("error"):
        return f"its reply was refused and returned to it to correct: {str(last['error'])[:300]}"
    answer = last.get("result")
    if isinstance(answer, dict) and answer.get("error"):
        return f"its call to {last.get('name') or 'a step'} was refused and returned to it to correct: " \
               f"{str(answer['error'])[:300]}"
    return None


def _consensus_bucket(agreement: str | None) -> str:
    if agreement == "3/3 agreement":
        return "unanimous"
    if agreement == "2/3 agreement":
        return "majority"
    if agreement:
        return "disagreement"
    return "unknown"

def screening_summary(state: dict[str, Any], key: str) -> dict[str, Any]:
    items = {k: v for k, v in (state.get(key, {}) or {}).items() if not v.get("withdrawn")}
    summary = {
        "assessed": len(items), "human_decided": 0, "automated_decided": 0, "awaiting_human": 0,
        "included": 0, "excluded": 0, "uncertain": 0, "not_retrieved": 0,
        "agreement": {"unanimous": 0, "majority": 0, "disagreement": 0, "unknown": 0},
        "human_overrides": 0, "ungrounded_evidence": 0, "non_independent": 0,
    }
    for item in items.values():
        consensus = item.get("automated_consensus") or {}
        summary["agreement"][_consensus_bucket(consensus.get("agreement"))] += 1
        # Read from the models that made the three assessments, not the stored label:
        # entries written before independence was decided by model say "independent"
        # for three personas of one model.
        if recorded_independence(item) == REPLICATED:
            summary["non_independent"] += 1
        for slot in ("agent_decision_a", "agent_decision_b", "agent_decision_c"):
            verification = (item.get(slot) or {}).get("verification") or {}
            if verification and verification.get("valid") is False:
                summary["ungrounded_evidence"] += 1
        human = item.get(StateKey.HUMAN_FINAL_DECISION)
        of_record = final_decision(item, state, "screening" if key == Phase.SCREENING.collection else "eligibility")
        if human:
            summary["human_decided"] += 1
            recommendation = consensus.get("recommendation")
            if recommendation and human.get("decision") and recommendation != human.get("decision"):
                summary["human_overrides"] += 1
        elif of_record:
            # Decided by the protocol's automated rule. Counted as decided — it is —
            # and counted apart, so a reviewed screen and an unattended one never
            # show the same number for different things.
            summary["automated_decided"] += 1
        else:
            summary["awaiting_human"] += 1
        bucket = {"include": "included", "exclude": "excluded", "uncertain": "uncertain",
                  "not_retrieved": "not_retrieved"}.get(of_record.get("decision"))
        if bucket:
            summary[bucket] += 1
    return summary

GATE_STAGES: dict[str, str] = {
    Gate.APPROVE_CRITERIA: "planning",
    Gate.SEARCH_COMPLETE: "search",
    Gate.SEARCH_SUFFICIENCY_ESCALATION: "search",
    Gate.APPROVE_SEARCH_REVISION: "search",
    Gate.SCREENING_COMPLETE: "screening",
    Gate.FULLTEXT_EXTRACTION_COMPLETE: "extraction",
    Gate.SELECT_RISK_FRAMEWORK: "risk_of_bias",
    Gate.RISK_BIAS_HUMAN_REVIEW: "risk_of_bias",
    Gate.RISK_OF_BIAS_COMPLETE: "risk_of_bias",
    Gate.SYNTHESIS_COMPLETE: "synthesis",
    Gate.REPORT_COMPLETE: "reporting",
    Gate.COMPLETE_REVIEW: "completion",
}

ACTION_STAGES: dict[str, str] = {
    "search": "search",
    "revise_search": "search",
    "metadata_search": "search",
    "plan_search_revision": "search",
    "probe_search_revision": "search",
    "deduplicate_records": "deduplication",
    "screen_title_abstract": "screening",
    "retrieve_full_text": "retrieval",
    "read_document_details": "retrieval",
    "assess_fulltext_eligibility": "eligibility",
    "extract_evidence": "extraction",
    "assess_risk_of_bias": "risk_of_bias",
    "synthesize_evidence": "synthesis",
    "generate_prisma_report": "reporting",
    "write_report_paragraph": "reporting",
}

GATE_TITLES: dict[str, str] = {
    Gate.APPROVE_CRITERIA: "Approve the review protocol and eligibility criteria",
    Gate.SEARCH_COMPLETE: "Confirm the search strategy is sufficient",
    Gate.APPROVE_SEARCH_REVISION: "Approve a change to a database search query",
    Gate.SEARCH_SUFFICIENCY_ESCALATION: "Search yield is below threshold after the maximum number of rounds",
    Gate.EVIDENCE_HUMAN_REVIEW: "Screening decision required",
    Gate.SCREENING_COMPLETE: "Confirm title/abstract screening is complete",
    Gate.FULLTEXT_EXTRACTION_COMPLETE: "Review extracted data and confirm extraction is complete",
    Gate.SELECT_RISK_FRAMEWORK: "Choose a risk-of-bias framework for a report with an ambiguous study design",
    Gate.RISK_BIAS_HUMAN_REVIEW: "Adjudicate a risk-of-bias assessment with uncertain domains",
    Gate.RISK_OF_BIAS_COMPLETE: "Confirm risk-of-bias assessment is complete",
    Gate.SYNTHESIS_COMPLETE: "Approve the evidence synthesis",
    Gate.REPORT_COMPLETE: "Approve the PRISMA report",
    Gate.COMPLETE_REVIEW: "Final approval: mark the review as complete",
    Gate.PLANNER_ESCALATION: "The supervising model raised a concern before the next action",
}

STATUS_LABELS: dict[str, str] = {
    "running": "Running",
    "awaiting_human": "Awaiting your decision",
    "awaiting_human_screening": "Awaiting screening decision",
    "awaiting_human_eligibility": "Awaiting eligibility decision",
    "awaiting_human_risk_bias": "Awaiting risk-of-bias adjudication",
    "awaiting_human_extraction_review": "Awaiting extraction review",
    "awaiting_human_synthesis_approval": "Awaiting synthesis approval",
    "blocked": "Blocked",
    "completed": "Completed",
}


def readable(key: object) -> str:
    """A stored identifier as a person reads it: ``records_screened`` is "records screened"."""
    return str(key or "").replace("_", " ")


def gate_title(gate: object) -> str:
    """What an approval point asks, in words, for a message that names one."""
    return GATE_TITLES.get(str(gate), readable(gate))


def status_label(status: object) -> str:
    """A review status in words, for a message that names one."""
    return STATUS_LABELS.get(str(status), readable(status))


def run_state(status: str | None, control: str | None, working: bool) -> dict[str, str]:
    """What a review is doing right now: a key the page styles and the words it shows.

    The stored status says where the workflow stands, and ``running`` there
    means only that the review is neither waiting for a person, blocked nor
    finished. Shown as it is, every review nobody had started that day read
    "running". Whether anything is executing is a fact about the process, not
    the state document, so the caller says it; a pause or a stop is in the
    state, and outlives the process that honoured it.
    """
    status = status or "unknown"
    if status != "running":
        key = "awaiting_human" if status.startswith("awaiting") else status
        return {"key": key, "label": STATUS_LABELS.get(status, status)}
    pausing, stopping = control in {"pause_requested", "paused"}, control in {"stop_requested", "stopped"}
    if working:
        return {"key": "active", "label": "Pausing after the current item" if pausing
                else "Stopping after the current item" if stopping else "Agents working"}
    if stopping:
        return {"key": "stopped", "label": "Stopped"}
    if pausing:
        return {"key": "paused", "label": "Paused"}
    return {"key": "idle", "label": "Not running"}
