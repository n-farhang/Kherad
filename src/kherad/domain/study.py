"""Which reports are the same study: the pure questions.

Registration identifiers are strong evidence and bibliographic similarity
is weak; the *judgement* of a link lives with the study agent. What is here
is only what the state document already says: which study a report
belongs to, and which candidate links nobody has resolved."""
from __future__ import annotations

from typing import Any

from kherad.domain.state.keys import StateKey


def study_of(state: dict[str, Any], report_id: str) -> str:
    """The study a report describes. A report with no link is its own study."""
    return (state.get(StateKey.REPORT_STUDY_LINKS) or {}).get(report_id, report_id)


def studies_of(state: dict[str, Any], report_ids: list[str]) -> dict[str, list[str]]:
    """``{study_id: [report_id, …]}`` over the reports given, in a stable order."""
    grouped: dict[str, list[str]] = {}
    for report_id in report_ids:
        grouped.setdefault(study_of(state, report_id), []).append(report_id)
    return {study: sorted(reports) for study, reports in sorted(grouped.items())}


def unresolved_candidates(state: dict[str, Any]) -> list[dict[str, Any]]:
    return [c for c in (state.get(StateKey.STUDY_LINK_CANDIDATES) or []) if not c.get("resolved")]


def merged_links(state: dict[str, Any], pairs: list[tuple[str, str]]) -> dict[str, str]:
    """Existing links plus these pairs, resolved so a chain lands on one study.

    The study id is the report whose key sorts first, chosen for no reason
    beyond being stable: what matters is that every report of one study agrees
    on which id that is, however many links were recorded and in what order.
    """
    links = dict(state.get(StateKey.REPORT_STUDY_LINKS) or {})
    parent: dict[str, str] = {}

    def root(key: str) -> str:
        seen = set()
        while key in parent and key not in seen:
            seen.add(key); key = parent[key]
        return key

    for report_id, study_id in links.items():
        parent[report_id] = study_id
    for left, right in pairs:
        a, b = root(left), root(right)
        if a == b:
            continue
        primary, secondary = sorted((a, b))
        parent[secondary] = primary
    resolved: dict[str, str] = {}
    for report_id in set(list(links) + [r for pair in pairs for r in pair]):
        study = root(report_id)
        if study != report_id:
            resolved[report_id] = study
    return resolved
