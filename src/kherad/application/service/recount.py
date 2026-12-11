"""Recompute the PRISMA counters a decision changes.

Shared by the decision path and the records path, and kept out of both
so neither has to import the other.
"""
from __future__ import annotations

from typing import Any

from kherad.domain.state.keys import StateKey


def _recount_prisma(state: dict[str, Any], target: str, record_id: str, revised: dict[str, Any]) -> dict[str, Any]:
    """Recompute the human-decision PRISMA counters from authoritative decisions."""
    prisma = dict(state.get(StateKey.PRISMA, {}))
    items = dict(state.get(target) or {})
    items[record_id] = revised
    from kherad.domain.execution import decision_of_record
    phase = "screening" if target == "screening" else "eligibility"
    decisions = [decision_of_record(item, state, phase).get("decision")
                 for item in items.values() if not item.get("withdrawn")]
    if target == "screening":
        prisma["records_screened"] = sum(1 for d in decisions if d in {"include", "exclude"})
        prisma["title_abstract_excluded"] = decisions.count("exclude")
        prisma["records_requiring_full_text"] = decisions.count("include")
    else:
        prisma["reports_assessed"] = sum(1 for d in decisions if d in {"include", "exclude"})
        prisma["reports_excluded"] = decisions.count("exclude")
        prisma["studies_included"] = decisions.count("include")
    return prisma


# ------------------------------------------------------------------ server
