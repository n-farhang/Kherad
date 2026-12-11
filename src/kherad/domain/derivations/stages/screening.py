"""Title and abstract screening: who decided what, and what still waits."""
from __future__ import annotations

from typing import Any

from kherad.domain.derivations.context import StageContext, stage
from kherad.domain.state.keys import StateKey


def reviewer_conflicts(state: dict[str, Any], collection: str) -> int:
    """Records several named reviewers voted on and disagree about, unresolved."""
    return sum(1 for entry in (state.get(collection) or {}).values()
               if isinstance(entry, dict) and entry.get("human_conflict")
               and not entry.get(StateKey.HUMAN_FINAL_DECISION) and not entry.get("withdrawn"))


def build(context: StageContext) -> dict[str, Any]:
    total_records = len(context.records)
    if context.state.get(StateKey.SCREENING_COMPLETE):
        screening_status = "completed_with_warnings" if context.screening["non_independent"] or context.screening["ungrounded_evidence"] else "completed"
    elif "screening" in context.pending_stages:
        screening_status = "awaiting_human"
    elif context.failed_stage == "screening":
        screening_status = "blocked" if context.status == "blocked" else "retrying"
    elif context.screening["assessed"] and context.status == "running":
        screening_status = "active"
    elif context.screening["assessed"]:
        screening_status = "active"
    else:
        screening_status = "pending"
    screen = stage("screening", "Title/abstract screening", screening_status, metrics={
        "records": total_records, **context.screening,
    })
    if context.screening["non_independent"]:
        screen["warnings"].append(
            f"{context.screening['non_independent']} record(s) were screened by one model three times (three viewpoints "
            "from one model); their agreement is not evidence from independent assessors.")
    if context.screening["ungrounded_evidence"]:
        screen["warnings"].append(
            f"{context.screening['ungrounded_evidence']} AI recommendation(s) cite evidence that is not present in the record.")
    # A record known to belong that this review threw away is the one error no
    # agreement metric can see, so it is a warning on the phase that made it.
    from kherad.domain.recall import recall_warnings
    for warning in recall_warnings(context.state):
        screen["warnings"].append(warning)
    conflicts = reviewer_conflicts(context.state, "screening")
    if conflicts:
        screen["warnings"].append(f"{conflicts} record(s) where the reviewers disagree; one of them must resolve each before screening can complete.")
    if context.failure_message and context.failed_stage == "screening":
        screen["warnings"].append(context.failure_message)
    return screen
