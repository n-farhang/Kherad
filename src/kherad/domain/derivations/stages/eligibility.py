"""Full-text eligibility: the decision that decides what the review is about."""
from __future__ import annotations

from typing import Any

from kherad.domain.derivations.context import StageContext, stage
from kherad.domain.state.keys import Phase, StateKey


def build(context: StageContext) -> dict[str, Any]:
    if context.state.get(StateKey.FULLTEXT_COMPLETE):
        eligibility_status = "completed"
    elif "eligibility" in context.pending_stages:
        eligibility_status = "awaiting_human"
    elif context.failed_stage == "eligibility":
        eligibility_status = "blocked" if context.status == "blocked" else "retrying"
    elif context.eligibility["assessed"]:
        eligibility_status = "active"
    else:
        eligibility_status = "pending"
    elig = stage("eligibility", "Full-text eligibility", eligibility_status, metrics=context.eligibility)
    if context.eligibility["uncertain"]:
        elig["warnings"].append(f"{context.eligibility['uncertain']} report(s) carry an 'uncertain' full-text "
                                "decision, recorded before full-text review had to decide. Full text is the final "
                                "decision: revise each to include or exclude before the review can complete.")
    flagged = sum(1 for item in (context.state.get(Phase.ELIGIBILITY.collection) or {}).values()
                  if not item.get("withdrawn") and not item.get(StateKey.HUMAN_FINAL_DECISION)
                  and (item.get(StateKey.AUTOMATED_FINAL_DECISION) or {}).get("needs_verification")
                  and (item.get(StateKey.AUTOMATED_FINAL_DECISION) or {}).get("decision") in {"include", "exclude"})
    if flagged:
        elig["warnings"].append(f"{flagged} automated eligibility decision(s) should be checked by a person: an "
                                "assessor excluded a report the others kept, it was kept though the paper did not show "
                                "every criterion met, or an assessor cited text not in the document.")
    if context.eligibility["non_independent"]:
        elig["warnings"].append(
            f"{context.eligibility['non_independent']} report(s) were assessed by one model three times (three viewpoints "
            "from one model); their agreement is not evidence from independent assessors.")
    if context.eligibility["ungrounded_evidence"]:
        elig["warnings"].append(f"{context.eligibility['ungrounded_evidence']} AI assessment(s) cite evidence not found in the document.")
    from kherad.domain.derivations.stages.screening import reviewer_conflicts
    conflicts = reviewer_conflicts(context.state, "fulltext_eligibility")
    if conflicts:
        elig["warnings"].append(f"{conflicts} report(s) where the reviewers disagree; one of them must resolve each before eligibility can complete.")
    return elig
