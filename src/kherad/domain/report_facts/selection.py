"""Study selection: the counts of the flow and the reasons reports were excluded."""
from __future__ import annotations

from typing import Any, Mapping

from kherad.domain.report_facts.ledger import Fact, fmt

#: The counts of the flow a selection paragraph states. A flow that exists reads
#: an absent count as zero, as the flow diagram does.
FLOW_COUNTS = ("records_identified", "identified_from_databases", "identified_from_hand_search",
               "duplicate_occurrences", "unique_records", "records_screened", "title_abstract_excluded",
               "records_requiring_full_text", "reports_not_retrieved", "reports_assessed", "reports_excluded",
               "reports_included", "studies_included")

#: Counts whose absence means the review has not reached them, not that they are zero.
_NOT_YET = frozenset({"unique_records", "studies_included"})


def selection_facts(counts: Mapping[str, Any] | None,
                    exclusion_reasons: Mapping[str, Any] | None = None) -> list[Fact]:
    """The flow's counts and the full-text exclusion reasons; nothing before any record is identified."""
    counts = counts or {}
    if not counts.get("records_identified"):
        return []
    facts = []
    for key in FLOW_COUNTS:
        if key in _NOT_YET and counts.get(key) is None:
            continue
        value = counts.get(key) or 0
        facts.append(Fact(f"selection.{key}", value, fmt(value), source=f"prisma.counts.{key}"))
    for reason, n in sorted((exclusion_reasons or {}).items(), key=lambda kv: -kv[1]):
        facts.append(Fact(f"selection.excluded.{reason}", n, str(n),
                          source=f"prisma.full_text_exclusion_reasons.{reason}"))
    return facts
