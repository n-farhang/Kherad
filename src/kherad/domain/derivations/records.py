"""Where one record has got to, and what was decided about it."""
from __future__ import annotations

from typing import Any

from kherad.domain.state.keys import Phase, StateKey


def _live_phase_items(state: dict[str, Any], key: str) -> list[dict[str, Any]]:
    """Phase entries that still count: a withdrawn entry has been superseded."""
    return [item for item in (state.get(key) or {}).values() if not item.get("withdrawn")]

def automated_screening_allowed(state: dict[str, Any], phase: str = "screening") -> bool:
    """True when the execution policy makes record decisions in ``phase`` automated.

    A review run this way is a different scientific object, and everything that
    reports on it has to be able to say so. The answer comes from one place —
    :class:`~kherad.domain.execution.ExecutionPolicy` — because six components each
    reading ``human_required`` for themselves is how a setting ends up honoured
    everywhere except the component that was reached last.
    """
    from kherad.domain.execution import ExecutionPolicy
    return ExecutionPolicy.from_state(state).decides_records(phase) == "automated"

def final_decision(item: dict[str, Any], state: dict[str, Any], phase: str | None = None) -> dict[str, Any]:
    """The decision of record for one entry.

    A reviewer's decision always wins. An automated one counts only where the
    policy makes that phase automated, and it is kept in its own field so that no
    reading of the state can mistake it for a person's judgment.
    """
    from kherad.domain.execution import decision_of_record
    return decision_of_record(item, state, phase)

def row_count(extraction: dict[str, Any]) -> int:
    """How many rows a report's extraction holds, over every repeating group of the form.

    A paper that estimates six parameters has six rows of one group; they are stored
    beside the fields, and counted nowhere, so the review showed one value for it.
    """
    rows = extraction.get("rows")
    return sum(len(found or []) for found in rows.values()) if isinstance(rows, dict) else 0


def record_pipeline_status(state: dict[str, Any], record_id: str) -> dict[str, Any]:
    """Where one record sits in the workflow, with the authoritative decisions."""
    record = ((state.get(StateKey.RECORDS) or {}) or {}).get(record_id, {})
    screening = ((state.get(Phase.SCREENING.collection) or {}) or {}).get(record_id)
    retrieval = ((state.get(Phase.RETRIEVAL.collection) or {}) or {}).get(record_id)
    eligibility = ((state.get(Phase.ELIGIBILITY.collection) or {}) or {}).get(record_id)
    if retrieval and retrieval.get("withdrawn"):
        retrieval = None
    if eligibility and eligibility.get("withdrawn"):
        eligibility = None
    extraction = ((state.get(Phase.EXTRACTION.collection) or {}) or {}).get(record_id)
    rob = ((state.get(Phase.RISK_OF_BIAS.collection) or {}) or {}).get(record_id)

    def decision_view(item: dict[str, Any] | None, phase: str = "screening") -> dict[str, Any] | None:
        if not item:
            return None
        human = item.get(StateKey.HUMAN_FINAL_DECISION) or None
        of_record = final_decision(item, state, phase)
        consensus = item.get("automated_consensus") or {}
        return {
            "ai_recommendation": consensus.get("recommendation"),
            "agreement": consensus.get("agreement"),
            "human_decision": human.get("decision") if human else None,
            "reviewer": human.get("reviewer") if human else None,
            "reason": (of_record or {}).get("standardized_reason"),
            # Three states, not two: a reviewer decided, the protocol's automated
            # rule decided, or nobody has. Collapsing the last two into
            # "awaiting_human" is what showed an unattended review as waiting on a
            # person who was never coming.
            "decision": of_record.get("decision"),
            "decided_by": "human" if human else ("automated" if of_record else None),
            "status": "human_decided" if human else ("automated_decided" if of_record else "awaiting_decision"),
        }

    stage = "search"
    if screening:
        stage = "screening"
        if final_decision(screening, state, "screening").get("decision") == "include":
            stage = "retrieval"
    if retrieval:
        stage = "retrieval"
    if eligibility:
        stage = "eligibility"
    if extraction:
        stage = "extraction"
    if rob:
        stage = "risk_of_bias"
    return {
        "record_id": record_id,
        "title": record.get("title"),
        "source": record.get("source"),
        "year": (record.get("publication_date") or record.get("year") or "")[:4] or None,
        "doi": record.get("doi"), "pmid": record.get("pmid"),
        "has_abstract": bool(record.get("abstract")),
        "stage": stage,
        "screening": decision_view(screening, "screening"),
        # ``verified`` says the retrieved file was confirmed to be this record's
        # full text. An unverified one is still assessed by the eligibility
        # agents and still decided by a reviewer, so it has to travel with the
        # document rather than sit unread in state.
        "retrieval": {"available": bool(retrieval.get("available")),
                      "verified": bool(retrieval.get("verified")),
                      "verification": retrieval.get("verification"),
                      "source": retrieval.get("source"),
                      "failure_reason": retrieval.get("failure_reason")} if retrieval else None,
        "eligibility": decision_view(eligibility, "eligibility"),
        "extraction": {"fields": len(extraction.get("fields", [])), "rows": row_count(extraction),
                       "conflicts": len(extraction.get("conflicts", []))} if extraction else None,
        "risk_of_bias": {
            "framework": rob.get("framework"),
            "uncertain_domains": sum(1 for i in rob.get("items", []) if i.get("judgment") in {"unclear", "high"}),
            "adjudicated": bool(rob.get("final_adjudication"))
                            and (rob.get("final_adjudication") or {}).get("automated") is not True,
            "auto_adjudicated": (rob.get("final_adjudication") or {}).get("automated") is True,
        } if rob else None,
    }
