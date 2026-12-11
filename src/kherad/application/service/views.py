"""Read-only views: the overview, the records list, and the ledger.

Nothing here writes. They are the answers the workspace polls for while a
review is worked on, which is why they are cheap and why they read the
derived workflow rather than deriving status a second way."""
from __future__ import annotations

import json
import logging
import sqlite3
from pathlib import Path
from typing import Any

from kherad.domain.consensus import recorded_independence
from kherad.domain.derivations import event_summary, prisma_counts, record_pipeline_status
from kherad.domain.errors import NotFound
from kherad.domain.state.keys import Phase, StateKey

logger = logging.getLogger(__name__)


def records(service, stage: str | None = None, decision: str | None = None, query: str | None = None) -> dict[str, Any]:
    state = service._state()
    rows = [record_pipeline_status(state, key) for key in sorted((state.get(StateKey.RECORDS) or {}) or {})]
    if stage:
        rows = [row for row in rows if row["stage"] == stage]
    if decision:
        rows = [row for row in rows if (row.get("screening") or {}).get("human_decision") == decision
                or (row.get("eligibility") or {}).get("human_decision") == decision]
    if query:
        needle = query.lower()
        rows = [row for row in rows if needle in (row.get("title") or "").lower() or needle in row["record_id"].lower()]
    return {"records": rows, "total": len((state.get(StateKey.RECORDS) or {}) or {})}

def record_detail(service, record_id: str) -> dict[str, Any]:
    state = service._state()
    record = ((state.get(StateKey.RECORDS) or {}) or {}).get(record_id)
    if record is None:
        raise NotFound(f"record not found: {record_id}")
    try:
        occurrences = service._repository().occurrences_for(record_id)
    except sqlite3.OperationalError as exc:  # a hand-built state has no search repository
        logger.warning("search repository unreadable review_id=%s: %s", service.review_id, exc)
        occurrences = []
    events = [_redact_vote(service, event_summary(event), event)
              for event in service.store.events_for_target(service.review_id, record_id)]
    duplicates = [c for c in (state.get(StateKey.DEDUPLICATION_CANDIDATES) or []) if record_id in {c.get("record_key"), c.get("matched_key")}]
    from kherad.application.service import reviewers as panel
    screening = ((state.get(Phase.SCREENING.collection) or {}) or {}).get(record_id)
    eligibility = ((state.get(Phase.ELIGIBILITY.collection) or {}) or {}).get(record_id)
    if screening and panel.is_multi(service, state, "screening"):
        screening = panel.redact(screening, service.reviewer)
    if eligibility and panel.is_multi(service, state, "eligibility"):
        eligibility = panel.redact(eligibility, service.reviewer)
    return {
        "record_id": record_id,
        "record": record,
        "pipeline": record_pipeline_status(state, record_id),
        "screening": screening,
        "retrieval": ((state.get(Phase.RETRIEVAL.collection) or {}) or {}).get(record_id),
        "eligibility": eligibility,
        # Whether each phase's three assessments are independent evidence, read from
        # the models that made them rather than the label the entry was stored with.
        "independence": {Phase.SCREENING.checkpoint: recorded_independence(screening) if screening else None,
                         Phase.ELIGIBILITY.checkpoint: recorded_independence(eligibility) if eligibility else None},
        "extraction": ((state.get(Phase.EXTRACTION.collection) or {}) or {}).get(record_id),
        "risk_of_bias": ((state.get(Phase.RISK_OF_BIAS.collection) or {}) or {}).get(record_id),
        # The full text the reviewer supplied for it, and how far it has got.
        "supplied_upload": _supplied_upload(state, record_id),
        "occurrences": occurrences,
        # Which searches retrieved this paper, in order — the answer to "when
        # and how was this discovered", which a repeat search adds to rather
        # than overwrites.
        "searches": service._searches_for(record_id),
        "duplicate_candidates": duplicates,
        "events": events,
    }

def _supplied_upload(state: dict[str, Any], record_id: str) -> dict[str, Any] | None:
    from kherad.application.service.uploads import progress
    supplied = (state.get(StateKey.SUPPLIED_FULLTEXT) or {}).get(record_id) or {}
    if not supplied or supplied.get("withdrawn"):
        return None
    return {"filename": supplied.get("original_filename"), "sha256": supplied.get("sha256"),
            "progress": progress(state, {"attached_to": record_id, "sha256": supplied.get("sha256")})}

def document(service, record_id: str, limit: int = 20000) -> dict[str, Any]:
    state = service._state()
    retrieval = ((state.get(Phase.RETRIEVAL.collection) or {}) or {}).get(record_id) or {}
    path = retrieval.get("artifact_path")
    if not path or not Path(path).is_file():
        return {"record_id": record_id, "available": False, "text": None, "reason": retrieval.get("failure_reason") or "full text not retrieved"}
    target = Path(path)
    from kherad.infrastructure.documents import DocumentTextUnavailable, document_text
    try:
        doc = document_text(target)   # what the agents read: a PDF's Markdown, not its bytes
    except DocumentTextUnavailable as exc:
        return {"record_id": record_id, "available": True, "text": None, "binary": True, "path": target.name,
                "hash": retrieval.get("artifact_hash"), "reason": str(exc)}
    text = doc.text
    return {"record_id": record_id, "available": True, "text": text[:limit], "truncated": len(text) > limit,
            "hash": retrieval.get("artifact_hash"), "path": target.name, "chars": len(text),
            "text_path": doc.text_path.name, "converted": doc.converted}

def events(service, limit: int = 200, kind: str | None = None, stage: str | None = None) -> dict[str, Any]:
    limit = max(1, min(int(limit), 2000))
    # Filtering by kind or stage has to look past the requested page, but not
    # past the whole ledger; the window is generous and still bounded.
    window = limit if not (kind or stage) else min(limit * 20, 20000)
    events = service.store.events(service.review_id, limit=window)
    summaries = [_redact_vote(service, event_summary(event), event) for event in events]
    if kind:
        summaries = [item for item in summaries if item["kind"] == kind]
    if stage:
        summaries = [item for item in summaries if item["stage"] == stage]
    return {"events": summaries[-limit:][::-1], "total": service.store.event_count(service.review_id)}

def _vote_hidden(service, event: dict[str, Any], state: dict[str, Any] | None = None) -> dict[str, Any] | None:
    """The vote's inputs, where this event is another reviewer's vote this reviewer may not see yet; else None.

    Every reading of the ledger goes through this -- the activity list, a
    record's history, the overview's recent events, one event opened on its
    own -- because a vote shown in any one of them is a vote shown.
    """
    if event.get("action") != "human_vote_recorded":
        return None
    import json

    from kherad.application.service import reviewers as panel
    try:
        inputs = json.loads(event.get("input_json") or "{}") or {}
    except (TypeError, ValueError):
        inputs = {}
    target, record_id = inputs.get("target"), inputs.get("target_id")
    state = service._state() if state is None else state
    entry = ((state.get(target) or {}) if target else {}).get(record_id) or {}
    return None if panel.redact(entry, service.reviewer) is entry else inputs


def recent_summaries(service, events: list[dict[str, Any]], state: dict[str, Any]) -> list[dict[str, Any]]:
    """Event summaries for the overview, with votes this reviewer may not see hidden."""
    return [_redact_vote(service, event_summary(event), event, state) for event in events]


def _redact_vote(service, summary: dict[str, Any], event: dict[str, Any],
                 state: dict[str, Any] | None = None) -> dict[str, Any]:
    """Another reviewer's vote, while this reviewer has not voted on that record, shows only that a vote was cast."""
    inputs = _vote_hidden(service, event, state)
    if inputs is None:
        return summary
    hidden = dict(summary)
    hidden["decision"] = None
    hidden["human"] = {"reviewer": inputs.get("reviewer") or "another reviewer", "hidden": True}
    hidden["hidden"] = "another reviewer's vote; shown once you have voted on this record"
    return hidden


def event_detail(service, event_id: str) -> dict[str, Any]:
    event = service.store.event(service.review_id, event_id)
    if event is None:
        raise NotFound(f"audit-trail entry not found: {event_id}")
    detail = dict(event)
    for key in ("input_json", "output_json", "source_references_json", "decision_json", "human_review_json"):
        if detail.get(key):
            try:
                detail[key.replace("_json", "")] = json.loads(detail.pop(key))
            except (TypeError, ValueError):
                pass
    detail["summary"] = _redact_vote(service, event_summary(event), event)
    if _vote_hidden(service, event) is not None:
        # Opened on its own, the event would carry the vote three times over:
        # its decision, its review, and the record's whole state as it wrote it.
        for key in ("decision", "output", "human_review", "decision_json", "output_json", "human_review_json"):
            detail.pop(key, None)
        detail["hidden"] = "another reviewer's vote; shown once you have voted on this record"
    return detail

def prisma(service) -> dict[str, Any]:
    state = service._state()
    payload = prisma_counts(state, service._repository_counts())
    payload["report"] = state.get(StateKey.PRISMA_REPORT)
    payload[StateKey.REPORT_APPROVED] = bool(state.get(StateKey.REPORT_APPROVED))
    # The results section, written from the same counts the flow diagram shows,
    # so the prose and the figure cannot disagree.
    from kherad.agents.reporting import Paragraphs, narrative_report
    payload["narrative"] = narrative_report(state, payload.get("counts"), payload,
                                            Paragraphs(state.get(StateKey.REPORT_NARRATIVE)))
    return payload
