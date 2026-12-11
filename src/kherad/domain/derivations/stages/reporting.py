"""The PRISMA report: whether it exists, and whether it agrees with the flow."""
from __future__ import annotations

from typing import Any

from kherad.domain.derivations.context import StageContext, stage
from kherad.domain.state.keys import StateKey


def build(context: StageContext) -> dict[str, Any]:
    from kherad.domain.derivations.prisma import reconcile_prisma
    reconciliation = reconcile_prisma(context.state)
    if context.state.get(StateKey.REPORT_APPROVED):
        report_status = "completed_with_warnings" if reconciliation else "completed"
    elif "reporting" in context.pending_stages:
        report_status = "awaiting_human"
    elif context.failed_stage == "reporting":
        report_status = "blocked" if context.status == "blocked" else "failed"
    elif context.report:
        report_status = "needs_verification" if reconciliation else "active"
    else:
        report_status = "pending"
    reporting = stage("reporting", "PRISMA report", report_status, metrics={
        "reconciliation_errors": len(reconciliation), "generated": bool(context.report),
    })
    reporting["warnings"].extend(reconciliation)
    narrative = {key: written for key, written in (context.state.get(StateKey.REPORT_NARRATIVE) or {}).items()
                 if isinstance(written, dict) and not written.get("withdrawn")}   # a reset withdrew the rest
    left = sorted(key for key, written in narrative.items() if isinstance(written, dict) and written.get("status") == "code")
    if left:
        # A narrative the agents were asked to write and did not is not a finished one that happens to read plainly.
        reporting["warnings"].append(
            f"{len(left)} of {len(narrative)} paragraph(s) of the results that agents were asked to write are the "
            f"software's own wording instead ({', '.join(left)}): a model could not be used, or the draft still failed "
            "a check after its revisions")
    if context.failure_message and context.failed_stage == "reporting":
        reporting["warnings"].append(context.failure_message)
    return reporting
