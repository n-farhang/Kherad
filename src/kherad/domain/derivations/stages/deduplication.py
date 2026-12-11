"""Deduplication: one record per study, and what was merged to get there."""
from __future__ import annotations

from typing import Any

from kherad.domain.derivations.context import StageContext, stage
from kherad.domain.state.keys import StateKey


def build(context: StageContext) -> dict[str, Any]:
    candidates = (context.state.get(StateKey.DEDUPLICATION_CANDIDATES) or []) or []
    if context.state.get(StateKey.DEDUPLICATED):
        dedup_status = "needs_verification" if any(not c.get("resolved") for c in candidates) else "completed"
    elif context.failed_stage == "deduplication":
        dedup_status = "blocked" if context.status == "blocked" else "retrying"
    elif context.records and context.state.get(StateKey.SEARCH_SUFFICIENT):
        dedup_status = "active" if context.status == "running" else "pending"
    else:
        dedup_status = "pending"
    dedup = stage("deduplication", "Deduplication", dedup_status, metrics={
        "unique_records": context.prisma.get("unique_records"),
        "duplicates_removed": context.prisma.get("duplicate_occurrences"),
        "ambiguous_candidates": len([c for c in candidates if not c.get("resolved")]),
        "method": context.state.get("deduplication_method"),
    })
    if dedup_status == "needs_verification":
        dedup["warnings"].append("Possible duplicates by title similarity need a reviewer decision.")
    return dedup
