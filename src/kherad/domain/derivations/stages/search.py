"""Search: what was looked for, where, and whether it is finished."""
from __future__ import annotations

from typing import Any

from kherad.domain.derivations.context import StageContext, stage
from kherad.domain.state.keys import StateKey


def build(context: StageContext) -> dict[str, Any]:
    searched = context.state.get(StateKey.SEARCHED_SOURCES, []) or []
    identified = context.repo.get("occurrences", context.prisma.get("records_identified"))
    search_metrics = {
        "sources_searched": len(searched), "sources": searched,
        "records_identified": identified,
        "unique_records": context.repo.get("records", len(context.records) if context.records else context.prisma.get("unique_records")),
        "rounds": context.state.get("search_round", 0),
        "last_query": context.state.get("last_query"), "last_query_version": context.state.get("last_query_version"),
        "last_yield": context.state.get("last_yield"),
        "search_dates": context.state.get("search_dates"),
        "sufficiency_basis": context.state.get("search_sufficiency_basis"),
        "history": context.state.get(StateKey.SEARCH_HISTORY, []) or [],
    }
    if context.state.get(StateKey.SEARCH_SUFFICIENT):
        search_status = "completed"
        if context.state.get("search_sufficiency_basis") == "record_count_threshold":
            search_status = "completed_with_warnings"
    elif "search" in context.pending_stages:
        search_status = "awaiting_human"
    elif context.failed_stage == "search":
        search_status = "blocked" if context.status == "blocked" else "retrying"
    elif searched:
        search_status = "active" if context.status == "running" else "completed_with_warnings"
    else:
        search_status = "pending"
    search = stage("search", "Search", search_status, metrics=search_metrics)
    if search_status == "completed_with_warnings" and context.state.get("search_sufficiency_basis") == "record_count_threshold":
        search["warnings"].append("Search was marked sufficient by a record-count threshold, not by a reviewer.")
    if searched and not context.state.get(StateKey.SEARCH_SUFFICIENT) and context.status != "running":
        search["warnings"].append("Records were imported but the search strategy has not been confirmed as complete.")
    if context.state.get("search_truncated"):
        search["warnings"].append("At least one source returned more results than were imported; the search is incomplete.")
    if context.failure_message and context.failed_stage == "search":
        search["warnings"].append(context.failure_message)
    return search
