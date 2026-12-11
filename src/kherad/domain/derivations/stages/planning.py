"""Protocol and criteria: the stage a review cannot start without."""
from __future__ import annotations

from typing import Any

from kherad.domain.derivations.context import StageContext, stage
from kherad.domain.state.keys import StateKey


def build(context: StageContext) -> dict[str, Any]:
    state = context.state
    if state.get(StateKey.CRITERIA_APPROVED):
        planning = stage("planning", "Protocol & criteria", "completed")
    elif "planning" in context.pending_stages:
        planning = stage("planning", "Protocol & criteria", "awaiting_human")
    else:
        planning = stage("planning", "Protocol & criteria", "pending")
    config = state.get(StateKey.REVIEW_CONFIG, {}) or {}
    planning["metrics"] = {
        "inclusion_criteria": len(state.get("inclusion_criteria", []) or []),
        "exclusion_criteria": len(state.get("exclusion_criteria", []) or []),
        "sources": len(config.get("search_sources", []) or []),
    }
    if not (config.get("research_question") or "").strip():
        planning["warnings"].append("Research question is empty.")
    if not state.get("inclusion_criteria"):
        planning["warnings"].append("No inclusion criteria are defined.")
    return planning
