"""The whole workflow view: eleven stages, the counts, and where it is.

The composition of everything else in this package."""
from __future__ import annotations

from typing import Any

from kherad.domain.derivations.activity import current_activity
from kherad.domain.derivations.context import build_context
from kherad.domain.derivations.pending import automated_approvals
from kherad.domain.derivations.prisma import prisma_counts
from kherad.domain.derivations.stages import build_all
from kherad.domain.derivations.summary import STATUS_LABELS
from kherad.domain.state.keys import StateKey


def derive_workflow(state: dict[str, Any], events: list[dict[str, Any]] | None = None,
                    repository_counts: dict[str, int] | None = None,
                    event_count: int | None = None) -> dict[str, Any]:
    """Build the state-driven workflow view.

    ``repository_counts`` may supply ``occurrences``/``records`` from the search
    repository so PRISMA identification counts come from the database rather
    than the (already deduplicated) state records.
    """
    events = events or []
    context = build_context(state, events, repository_counts)
    stages = build_all(context)

    if context.status == "blocked":
        blocked_stage = context.failed_stage or next((s["key"] for s in stages if s["status"] in {"awaiting_human", "active", "pending"}), None)
        for stage in stages:
            if stage["key"] == blocked_stage:
                stage["status"] = "blocked"
                if context.last_error and context.last_error not in stage["warnings"]:
                    stage["warnings"].append(context.last_error)

    activity = current_activity(context.summaries, stages, context.status, context.last_error)
    config = state.get(StateKey.REVIEW_CONFIG, {}) or {}
    search_metrics = next(s["metrics"] for s in stages if s["key"] == "search")
    return {
        "review_id": state.get("review_id"),
        "title": config.get("title") or state.get("review_id"),
        "research_question": config.get("research_question"),
        "status": context.status,
        "status_label": STATUS_LABELS.get(context.status, context.status),
        StateKey.WORKFLOW_VERSION: state.get(StateKey.WORKFLOW_VERSION, 1),
        StateKey.PENDING_GATE: state.get(StateKey.PENDING_GATE),
        "pending_actions": context.pending,
        "stages": stages,
        "active_stage": activity.active_stage,
        "working_stage": activity.working_stage,
        "activity": activity.sentence,
        "last_error": context.last_error,
        "retry_counts": context.retry_counts,
        "last_event": activity.last_event,
        "last_agent_event": activity.last_agent_event,
        "event_count": event_count if event_count is not None else len(events),
        "automated_approvals": automated_approvals(state),
        "warnings": [{"stage": s["key"], "label": s["label"], "message": w} for s in stages for w in s["warnings"]],
        "prisma": prisma_counts(state, repository_counts),
        "counts": {
            # Read back off the stage that computed them, rather than
            # recomputed here: two answers to one question is how a summary
            # comes to disagree with the stage it summarises.
            "records_identified": search_metrics["records_identified"],
            "unique_records": search_metrics["unique_records"],
            "duplicates_removed": context.prisma.get("duplicate_occurrences"),
            "screened_by_human": context.screening["human_decided"],
            "awaiting_human": len(context.pending) if context.pending else context.screening["awaiting_human"] + context.eligibility["awaiting_human"],
            "included_title_abstract": context.screening["included"],
            "excluded_title_abstract": context.screening["excluded"],
            "full_texts_obtained": context.obtained,
            "full_texts_missing": context.missing,
            "eligible_reports": len(context.eligible),
            "excluded_full_text": context.eligibility["excluded"],
            "extraction_done": len(context.extraction),
            "extraction_total": len(context.eligible),
            "risk_of_bias_done": len(context.rob),
            "risk_of_bias_total": len(context.eligible),
            "synthesis_status": next(s["status"] for s in stages if s["key"] == "synthesis"),
        },
    }
