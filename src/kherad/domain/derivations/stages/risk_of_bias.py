"""Risk of bias: which reports were assessed, and by whom the judgment was made."""
from __future__ import annotations

from typing import Any

from kherad.domain.derivations.context import StageContext, stage
from kherad.domain.state.document import assessments_by_framework
from kherad.domain.state.keys import StateKey
from kherad.domain.state.policy import risk_bias_left_by_old_form_default, risk_of_bias_not_assessed


def build(context: StageContext) -> dict[str, Any]:
    if context.state.get(StateKey.RISK_BIAS_COMPLETE):
        rob_status = "completed_with_warnings" if context.rob_uncertain > context.rob_adjudicated else "completed"
    elif "risk_of_bias" in context.pending_stages:
        rob_status = "awaiting_human"
    elif context.failed_stage == "risk_of_bias":
        rob_status = "blocked" if context.status == "blocked" else "retrying"
    elif context.rob_uncertain > context.rob_adjudicated:
        rob_status = "needs_verification"
    elif context.rob:
        rob_status = "active"
    else:
        rob_status = "pending"
    rob_stage = stage("risk_of_bias", "Risk of bias", rob_status, metrics={
        "eligible_reports": len(context.eligible), "assessed": len(context.rob),
        "with_uncertain_domains": context.rob_uncertain, "human_adjudicated": context.rob_adjudicated,
        "auto_adjudicated": context.rob_auto_adjudicated,
        "frameworks": sorted({name for item in context.rob.values() if isinstance(item, dict)
                              for name in assessments_by_framework(item)}),
        # One row per report, so the page can show which frameworks each was
        # judged under. Frameworks are chosen from the study design, and where
        # the design was ambiguous that choice is a reviewer's to check.
        "assessments": [_row(report_id, item) for report_id, item in sorted(context.rob.items())
                        if isinstance(item, dict)],
    })
    # A phase that assessed nothing because the protocol said so is not a quiet success:
    # the reader of the review has to be told its studies were not appraised.
    not_assessed = risk_of_bias_not_assessed(context.state.get(StateKey.REVIEW_CONFIG))
    rob_stage["metrics"]["not_assessed"] = not_assessed
    if not_assessed:
        rob_stage["warnings"].append(
            f"Risk of bias is not assessed in this review, by its protocol: {not_assessed} "
            "No included study was appraised, and the report says so.")
    if context.rob and context.rob_uncertain > context.rob_adjudicated:
        rob_stage["warnings"].append("AI risk-of-bias assessments with unclear/high domains are provisional until a reviewer adjudicates them.")
    if not context.state.get(StateKey.RISK_BIAS_COMPLETE) and risk_bias_left_by_old_form_default(
            context.state.get(StateKey.REVIEW_CONFIG)):
        rob_stage["warnings"].append(
            "Risk of bias is not one of this review's approval points, so the runner will adjudicate uncertain domains "
            "from the worst assessed one. Its approval points (screening, eligibility, final) are what the run settings "
            "ticked by default before 28 September 2026. If Risk of bias was not unticked on purpose, tick it under "
            "Run settings; if it was, say so in the protocol's \"Uncertain domains\" while the criteria are "
            "open, which also clears this warning.")
    reassessed = sorted(report_id for report_id, item in context.rob.items() if isinstance(item, dict)
                        and any(a.get("reassessed_after_adjudication") for a in assessments_by_framework(item).values()))
    if reassessed:
        rob_stage["warnings"].append(
            f"{len(reassessed)} report(s) were assessed again after a reviewer adjudicated them ("
            + ", ".join(reassessed[:5]) + ("…" if len(reassessed) > 5 else "") + "). The reviewer's judgement "
            "stands; check it against the newer assessment.")
    diffuse = sorted(report_id for report_id, item in context.rob.items() if isinstance(item, dict)
                     and any(a.get("multiple_some_concerns") and not (a.get("final_adjudication") or {})
                             for a in assessments_by_framework(item).values()))
    if diffuse:
        rob_stage["warnings"].append(
            f"{len(diffuse)} RoB 2 assessment(s) have some concerns in several domains ("
            + ", ".join(diffuse[:5]) + ("…" if len(diffuse) > 5 else "") + "). RoB 2 rates such a result high when "
            "the concerns together substantially lower confidence in it, which is a reviewer's judgement.")
    if context.rob_auto_adjudicated:
        rob_stage["warnings"].append(
            f"{context.rob_auto_adjudicated} risk-of-bias adjudication(s) were derived automatically from the assessed "
            "domains, not judged by a reviewer.")
    return rob_stage


def _row(report_id: str, item: dict[str, Any]) -> dict[str, Any]:
    """One report on the risk-of-bias page: each framework it was assessed under, and how settled it is."""
    each = assessments_by_framework(item)
    items = [entry for assessed in each.values() for entry in assessed.get("items") or []]
    return {"report_id": report_id, "framework": item.get("framework"), "frameworks": list(each),
            "not_applicable": list(item.get("not_applicable") or []),
            "uncertain_domains": sum(1 for entry in items if str(entry.get("judgment", "")).lower() in {"unclear", "high"}),
            "domains": len(items),
            "adjudicated": bool(item.get("human_review") or item.get("overall_judgment"))}
