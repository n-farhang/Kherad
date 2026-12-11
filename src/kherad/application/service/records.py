"""Study identity: which reports are the same study, and who decided.

A report with no link is its own study, so the study set is derived from
the links rather than held in a second table -- and a link a reviewer
made is reversible, because a wrong one silently halves a meta-analysis."""
from __future__ import annotations

from typing import Any

from kherad.domain.state.keys import Phase, StateKey


def study_links(service) -> dict[str, Any]:
    """The included reports grouped into studies, with the open questions."""
    from kherad.agents.study import studies_of, unresolved_candidates
    from kherad.domain.execution import included_keys
    state = service._state()
    included = included_keys(state, Phase.ELIGIBILITY.collection)
    grouped = studies_of(state, included)
    records = state.get(StateKey.RECORDS) or {}
    return {
        "studies": [{"study_id": study, "reports": reports,
                     "titles": [(records.get(r) or {}).get("title") or r for r in reports]}
                    for study, reports in grouped.items()],
        "reports_included": len(included), "studies_included": len(grouped),
        "candidates": state.get(StateKey.STUDY_LINK_CANDIDATES) or [],
        "unresolved": unresolved_candidates(state),
        "resolutions": service.STUDY_LINK_RESOLUTIONS,
    }

def resolve_study_link(service, report_id: str, matched_report: str, resolution: str,
                       note: str = "") -> dict[str, Any]:
    """Say whether two reports describe one study. Reversible, and recorded.

    A link is evidence about what the papers are, not a merge of the records:
    both keep their own decisions and provenance either way. Saying
    ``distinct`` about a pair the agents linked undoes the link, which is
    the point — a registration number can be quoted in a paper that reports
    a different arm of the trial, and only a reader can tell.
    """
    from kherad.agents.study import merged_links, study_of
    if resolution not in service.STUDY_LINK_RESOLUTIONS:
        raise ValueError(f"resolution must be one of {sorted(service.STUDY_LINK_RESOLUTIONS)}")
    if not note.strip():
        raise ValueError("say why these reports do or do not describe the same study")
    if report_id == matched_report:
        raise ValueError("a report cannot be linked to itself")
    with service._exclusive():
        state = service._state()
        records = state.get(StateKey.RECORDS) or {}
        for key in (report_id, matched_report):
            if key not in records:
                raise KeyError(f"{key} is not a record in this review")
        if resolution == "same_study":
            links = merged_links(state, [(report_id, matched_report)])
        else:
            links = dict(state.get(StateKey.REPORT_STUDY_LINKS) or {})
            study = study_of(state, report_id)
            if study_of(state, matched_report) == study:
                # Separate them: the report that is not the study id stands alone.
                links.pop(matched_report if study != matched_report else report_id, None)
        candidates = [
            {**c, "resolved": resolution, "automated": False, "reviewer": service.reviewer, "note": note}
            if {c.get("report_id"), c.get("matched_report")} == {report_id, matched_report} else c
            for c in (state.get(StateKey.STUDY_LINK_CANDIDATES) or [])
        ]
        if not any({c.get("report_id"), c.get("matched_report")} == {report_id, matched_report}
                   for c in candidates):
            candidates = candidates + [{"report_id": report_id, "matched_report": matched_report,
                                        "method": "reviewer_judgment", "confidence": 1.0,
                                        "human_required": False, "evidence": [], "reason": note,
                                        "resolved": resolution, "automated": False,
                                        "reviewer": service.reviewer, "note": note}]
        update = {StateKey.REPORT_STUDY_LINKS: links or None, StateKey.STUDY_LINK_CANDIDATES: candidates}
        service.store.record_event(
            service.review_id, event_id=service._event_id("study-link"),
            action="study_link_resolved", agent="human", tool="study_linking",
            input={"report_id": report_id, "matched_report": matched_report,
                   "resolution": resolution, "note": note},
            output={"state_update": update, "links": len(links)},
            state_update=update, source_references=[f"report://{report_id}", f"report://{matched_report}"],
            human_review={"reviewer": service.reviewer, "note": note},
        )
    return service.study_links()
