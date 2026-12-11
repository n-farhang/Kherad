"""What every stage builder shares, computed once.

``derive_workflow`` opened with sixty lines of derivation that all eleven
stages read from: which stage failed and whether a later run cleared it,
which stages are waiting on a person, the screening and eligibility
summaries, the retrieval counts. Splitting the stages without naming that
would mean either recomputing it eleven times or passing eleven arguments.

:class:`StageContext` is that preamble, named. Each stage builder takes one
and returns one stage dictionary.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from kherad.domain.derivations.pending import pending_actions
from kherad.domain.derivations.summary import event_summary, screening_summary
from kherad.domain.state.document import ReviewState, assessments_by_framework
from kherad.domain.state.keys import Phase, StateKey

#: The statuses a stage may report. Anything else is a programming error, so
#: :func:`stage` refuses it rather than letting the UI render a blank. Moved
#: verbatim from the module this package replaced.
STAGE_STATUSES = (
    "pending", "active", "completed", "completed_with_warnings", "awaiting_human",
    "needs_verification", "retrying", "failed", "blocked",
)


def stage(key: str, label: str, status: str, **extra: Any) -> dict[str, Any]:
    """One stage of the workflow, in the shape the UI's rail reads."""
    if status not in STAGE_STATUSES:
        raise ValueError(f"unknown stage status: {status}")
    payload: dict[str, Any] = {"key": key, "label": label, "status": status,
                               "warnings": [], "metrics": {}}
    payload.update(extra)
    return payload


@dataclass(frozen=True)
class StageContext:
    """Everything the eleven stage builders read, derived once.

    Frozen because a stage builder describes the review; it does not change
    what the next builder sees. The dictionaries inside are the state
    document's own and are not copied, so nothing here may write to them.
    """

    #: The raw state document, for the keys no accessor covers yet.
    state: dict[str, Any]
    document: ReviewState
    events: list[dict[str, Any]] = field(default_factory=list)
    summaries: list[dict[str, Any]] = field(default_factory=list)
    status: str = "running"
    pending: list[dict[str, Any]] = field(default_factory=list)
    pending_stages: frozenset[str] = frozenset()
    last_error: str | None = None
    retry_counts: dict[str, Any] = field(default_factory=dict)

    #: The stage whose last action failed, and what it said -- unless a later
    #: action in the same stage succeeded, which clears both.
    failed_stage: str | None = None
    failure_message: str | None = None

    records: dict[str, Any] = field(default_factory=dict)
    prisma: dict[str, Any] = field(default_factory=dict)
    #: Counts from the search repository, which knows about occurrences the
    #: deduplicated state document no longer does.
    repo: dict[str, Any] = field(default_factory=dict)

    screening: dict[str, Any] = field(default_factory=dict)
    eligibility: dict[str, Any] = field(default_factory=dict)
    retrieval: dict[str, Any] = field(default_factory=dict)
    obtained: int = 0
    missing: int = 0
    included_for_fulltext: list[str] = field(default_factory=list)
    #: Full texts a reviewer supplied that no retrieval has read yet: for a report
    #: sought for full text, and for a record still waiting for title/abstract
    #: screening (one made from an uploaded paper). Counted so an upload is never
    #: in no category between the upload and the run that reads it.
    awaiting_read: list[str] = field(default_factory=list)
    awaiting_screening: list[str] = field(default_factory=list)
    #: Reports whose decision of record at full text is include. Computed once
    #: because three stages and the summary count it; it was a local in the
    #: extraction block that two of them reached back into.
    eligible: list[str] = field(default_factory=list)
    extraction: dict[str, Any] = field(default_factory=dict)
    extraction_conflicts: int = 0
    rob: dict[str, Any] = field(default_factory=dict)
    rob_uncertain: int = 0
    #: Adjudications a person made, and ones a runner derived. Counted apart
    #: so an unattended run cannot report a risk-of-bias table as adjudicated
    #: that nobody looked at.
    rob_adjudicated: int = 0
    rob_auto_adjudicated: int = 0
    synthesis: Any = None
    report: Any = None


def build_context(state: dict[str, Any], events: list[dict[str, Any]],
                  repository_counts: dict[str, int] | None = None) -> StageContext:
    """Derive, once, everything the eleven stage builders read.

    This was the opening sixty lines of ``derive_workflow``. Most of it is
    counting; the part that is not is the failure marker, which has to be
    cleared when a later action in the same stage succeeded, or a transient
    error would sit on the stage for the rest of the review.
    """
    events = events or []
    summaries = [event_summary(event) for event in events]
    status = state.get("status", "running")
    pending = pending_actions(state)
    pending_stages = {item["stage"] for item in pending}
    last_error = state.get("last_error")
    retry_counts = state.get("retry_counts", {}) or {}
    failed_stage: str | None = None
    failure_message: str | None = None
    for summary in reversed(summaries):
        if summary["kind"] == "failure":
            failed_stage = summary["stage"]
            failure_message = summary.get("uncertainty") or last_error
            break
        if summary["kind"] == "agent" and summary["stage"] == failed_stage:
            break
    # A later successful action in the same stage clears the transient failure marker.
    if failed_stage and status != "blocked":
        later_success = False
        seen_failure = False
        for summary in summaries:
            if summary["kind"] == "failure" and summary["stage"] == failed_stage:
                seen_failure = True
            elif seen_failure and summary["kind"] == "agent" and summary["stage"] == failed_stage:
                later_success = True
        if later_success:
            failed_stage, failure_message = None, None

    records = (state.get(StateKey.RECORDS) or {}) or {}
    prisma = state.get(StateKey.PRISMA, {}) or {}
    repo = repository_counts or {}
    screening = screening_summary(state, Phase.SCREENING.collection)
    eligibility = screening_summary(state, Phase.ELIGIBILITY.collection)
    retrieval = {k: v for k, v in ((state.get(Phase.RETRIEVAL.collection) or {}) or {}).items() if not v.get("withdrawn")}
    obtained = sum(1 for item in retrieval.values() if item.get("available"))
    missing = len(retrieval) - obtained
    # The decision of record, not the reviewer's field: under automation the
    # automated decision is the one that stands, and reading the human field
    # alone reported "0 required, pending" for every automated review.
    document = ReviewState(state)
    included_for_fulltext = document.included(Phase.SCREENING)
    supplied = [key for key, item in (state.get(StateKey.SUPPLIED_FULLTEXT) or {}).items()
                if not (item or {}).get("withdrawn")]
    sought = set(included_for_fulltext)
    awaiting_read = [key for key in supplied if key in sought and key not in retrieval]
    awaiting_screening = [key for key in supplied if key in records and key not in sought
                          and not document.final_decision(key, Phase.SCREENING).get("decision")]
    extraction = (state.get(Phase.EXTRACTION.collection) or {}) or {}
    extraction_conflicts = sum(1 for item in extraction.values() if item.get("conflicts"))
    rob = (state.get(Phase.RISK_OF_BIAS.collection) or {}) or {}
    # Over every instrument a report was assessed under, not only its first.
    rob_uncertain = sum(
        1 for item in rob.values()
        if any((entry.get("judgment") in {"unclear", "high"}) or entry.get("uncertainty") != "low"
               for assessed in assessments_by_framework(item).values() for entry in assessed.get("items", []))
    )
    # An adjudication a runner derived is not a reviewer's judgment. Counting the
    # two together would let an unattended run report a fully adjudicated
    # risk-of-bias table that nobody had looked at.
    rob_adjudicated = sum(1 for item in rob.values()
                          if (item.get("final_adjudication") or {}).get("automated") is not True
                          and item.get("final_adjudication"))
    rob_auto_adjudicated = sum(1 for item in rob.values()
                               if (item.get("final_adjudication") or {}).get("automated") is True)
    synthesis = state.get("synthesis")
    report = state.get(StateKey.PRISMA_REPORT)

    return StageContext(
        state=state, document=document, events=events, summaries=summaries,
        status=status, pending=pending, pending_stages=frozenset(pending_stages),
        last_error=last_error, retry_counts=retry_counts,
        failed_stage=failed_stage, failure_message=failure_message,
        records=records, prisma=prisma, repo=repo,
        screening=screening, eligibility=eligibility, retrieval=retrieval,
        obtained=obtained, missing=missing, included_for_fulltext=included_for_fulltext,
        awaiting_read=awaiting_read, awaiting_screening=awaiting_screening,
        eligible=document.included(Phase.ELIGIBILITY),
        extraction=extraction, extraction_conflicts=extraction_conflicts,
        rob=rob, rob_uncertain=rob_uncertain, rob_adjudicated=rob_adjudicated,
        rob_auto_adjudicated=rob_auto_adjudicated, synthesis=synthesis, report=report,
    )

