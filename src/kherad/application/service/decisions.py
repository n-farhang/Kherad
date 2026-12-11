"""A reviewer's decision, and everything that follows from recording it.

The authority model lives here: a person's answer is the decision of
record, it is written through a provenance-recorded path, and a revision
withdraws what stood on the old answer rather than editing it away."""
from __future__ import annotations

import hashlib
import re
import sqlite3
from pathlib import Path
from typing import Any

from kherad.application.policy import (
    PHASE_COMPLETION_GATES,
    RISK_JUDGMENTS,
    undecided_records,
    validate_full_text_decision,
    validate_screening_decision,
)
from kherad.application.service.recount import _recount_prisma
from kherad.domain.contracts import HumanDecision
from kherad.domain.derivations.summary import gate_title
from kherad.domain.errors import InvalidRequest, NotFound
from kherad.domain.state import utc_now
from kherad.domain.state.keys import Gate, Phase, StateKey, decision_phase


def _instruments(service) -> set[str]:
    """The instruments a report of this review may be assessed under: the published ones, and its own checklist."""
    from kherad.agents.risk_bias import FRAMEWORKS_BY_NAME, REVIEW_CHECKLIST
    own = (service.configuration().get("risk_of_bias_policy") or {}).get("checklist")
    return {*FRAMEWORKS_BY_NAME, *([REVIEW_CHECKLIST] if own else [])}


def submit(service, record_id: str, decision: str, reason: str | None = None,
           note: str = "", evidence_reference: str | None = None, resolution: bool = False) -> dict[str, Any]:
    from kherad.application.service import reviewers
    state = service._state()
    phase = service._active_phase(state)
    reviewers.require_named(service, state)
    if reviewers.is_multi(service, state, phase):
        return reviewers.vote(service, record_id, decision, reason, note, evidence_reference, resolution=resolution)
    with service._exclusive():
        state = service._state()
        phase = service._active_phase(state)
        validate_screening_decision(decision, reason, phase=phase)
        target = decision_phase(phase).collection
        review = state.get(target, {}).get(record_id)
        if review is None:
            raise KeyError(f"{phase} record not found: {record_id}")
        if review.get(StateKey.HUMAN_FINAL_DECISION):
            raise RuntimeError("human decision already exists; submit a revision explicitly")
        if phase == "eligibility":
            validate_full_text_decision(decision, review)
        if service.orchestrator is None:
            raise RuntimeError("the review is not connected to an automatic run")
        if service._busy():
            raise RuntimeError("the agent is currently running; wait for it to pause")
        service.orchestrator._restore_pending_human()
        pending = service.orchestrator.pending_human
        if pending is None or pending.name != Gate.EVIDENCE_HUMAN_REVIEW:
            raise RuntimeError("no approval point is waiting for a decision")
        if pending.input.get("target") != target or pending.input.get("target_id") != record_id:
            raise RuntimeError("this decision is out of date: it does not match the waiting approval point")
        human = HumanDecision(
            approved=True, reviewer=service.reviewer, note=note, decision=decision,
            evidence_reference=evidence_reference,
            workflow_version=state.get(StateKey.WORKFLOW_VERSION, 1),
            standardized_reason=reason,
            free_text_reason=note if reason == "other" else None,
        )
        service.orchestrator.approve_human(human)
        return service._state()

def set_risk_framework(service, report_id: str, framework: str, note: str = "") -> dict[str, Any]:
    """Change the risk-of-bias framework a report was assessed under.

    The framework is chosen once, at a gate, and the choice is persisted as an
    override that then wins over anything the extraction later says about the
    study design. That is the right precedence -- a reviewer who has read the
    paper outranks a field the model filled in -- but it left a wrong choice
    permanent: nothing but the gate could write an override, and the gate does
    not reopen. A report assessed under the wrong framework stayed assessed
    under it, and the domains it was judged on were the wrong domains.

    Correcting it is the same act as making the choice, so it is recorded the
    same way: as a ``select_risk_framework`` event carrying the reviewer and
    their reason. The report's assessment is withdrawn rather than deleted, and
    the phase re-opens so the report is assessed again under the framework that
    now applies. Every other report keeps the assessment it already has.
    """
    if framework not in _instruments(service):
        raise ValueError(f"unknown risk-of-bias framework: {framework!r}")
    if not note.strip():
        raise ValueError("changing a report's risk-of-bias framework requires a note explaining why")
    with service._exclusive():
        state = service._state()
        if state.get("status") == "completed":
            raise RuntimeError("the review is complete; a different framework needs a new configuration version")
        assessments = state.get(Phase.RISK_OF_BIAS.collection) or {}
        entry = assessments.get(report_id)
        if entry is None:
            raise NotFound(f"no risk-of-bias assessment for {report_id}")
        # Choosing one of several frameworks a report was assessed under is a
        # change: it narrows the report to that one. Only the same set is not.
        from kherad.domain.state.document import assessments_by_framework
        if list(assessments_by_framework(entry)) == [framework] and not entry.get("withdrawn"):
            raise InvalidRequest(f"{report_id} is already assessed under {framework} alone")
        update: dict[str, Any] = {
            "risk_framework_overrides": {**(state.get("risk_framework_overrides") or {}), report_id: framework},
            Phase.RISK_OF_BIAS.collection: {report_id: {
                **entry, "withdrawn": True,
                "withdrawn_reason": f"framework changed to {framework}: {note.strip()}"}},
            StateKey.RISK_BIAS_COMPLETE: None,
            "status": "running",
            StateKey.PENDING_GATE: None,
        }
        # The approval the review was waiting at stood on the assessment just
        # withdrawn. Left open in the queue and on the runner, it was raised
        # again by the next run and refused as already waiting.
        gate = state.get(StateKey.PENDING_GATE)
        if gate:
            update[StateKey.HUMAN_REVIEW_QUEUE] = [
                dict(item, status="withdrawn", withdrawn_reason=f"premature: framework of {report_id} changed")
                if item.get("status") == "open" and item.get("gate") == gate else item
                for item in (state.get(StateKey.HUMAN_REVIEW_QUEUE) or [])]
        service._gate_closed(update)
        service.store.record_event(
            service.review_id, event_id=service._event_id("framework"),
            action=Gate.SELECT_RISK_FRAMEWORK, agent="human",
            input={"report_id": report_id, "target_id": report_id,
                   "framework": framework, "previous_framework": entry.get("framework"), "note": note.strip()},
            output={"state_update": update}, state_update=update,
            human_review={"reviewer": service.reviewer, "decision": framework, "note": note.strip()},
        )
    return {"report_id": report_id, "framework": framework, "reassess": True}


def resolve_gate(service, approved: bool, note: str = "", decision: str | None = None,
                 gate_id: str | None = None, payload: dict[str, Any] | None = None,
                 automated: bool = False) -> dict[str, Any]:
    """Approve or reject the current non-evidence checkpoint.

    ``automated`` is set only by the unattended runner. It is never set from
    the HTTP surface: a request from the workspace is a person acting.
    """
    with service._exclusive():
        if service.orchestrator is None:
            raise RuntimeError("the review is not connected to an automatic run")
        if service._busy():
            raise RuntimeError("the agent is currently running; wait for it to pause")
        service.orchestrator._restore_pending_human()
        pending = service.orchestrator.pending_human
        if pending is None:
            raise RuntimeError("no approval point is waiting for a decision")
        if pending.name == Gate.EVIDENCE_HUMAN_REVIEW:
            raise RuntimeError("use the decision form on the record for screening and eligibility decisions")
        if gate_id and pending.input.get("gate_id") != gate_id:
            raise RuntimeError("this decision is out of date: the waiting approval point has changed")
        if not approved and not note.strip():
            raise ValueError("rejecting needs a note explaining why")
        if pending.name == Gate.SELECT_RISK_FRAMEWORK:
            if approved and decision not in _instruments(service):
                raise ValueError("a risk-of-bias framework name is required")
        if pending.name == Gate.RISK_BIAS_HUMAN_REVIEW:
            if approved and decision not in RISK_JUDGMENTS:
                raise ValueError("an overall risk-of-bias judgment is required")
            domains = (payload or {}).get("domain_judgments") or {}
            for domain, judgment in domains.items():
                if judgment not in RISK_JUDGMENTS:
                    raise ValueError(f"invalid judgment for domain {domain}")
        # A phase-completion gate asserts the phase is done. Checking it here,
        # at the authoritative write, means neither a reviewer clicking through
        # nor the unattended runner can carry undecided records into the next
        # phase and only discover it at the final gate.
        if approved and pending.name in PHASE_COMPLETION_GATES:
            undecided = undecided_records(service._state(), PHASE_COMPLETION_GATES[pending.name])
            if undecided:
                raise RuntimeError(
                    f"{len(undecided)} record(s) in this phase have no human decision: "
                    + ", ".join(undecided[:5]) + ("…" if len(undecided) > 5 else ""))
        if approved:
            from kherad.domain.execution import phase_gate_prerequisites
            unmet = phase_gate_prerequisites(service._state(), pending.name)
            if unmet:
                raise RuntimeError(f"\"{gate_title(pending.name)}\" cannot be approved: " + "; ".join(unmet))
        if pending.name == Gate.COMPLETE_REVIEW and approved:
            from kherad.domain.audits import validate_completion
            validation = validate_completion(service._state(), require_status=False)
            if not validation.complete:
                raise RuntimeError("completion blocked: " + "; ".join(validation.unresolved + validation.errors))
        human = HumanDecision(approved=approved, reviewer=service.reviewer, note=note, decision=decision,
                              workflow_version=service._state().get(StateKey.WORKFLOW_VERSION, 1), payload=payload,
                              automated=automated)
        service.orchestrator.approve_human(human)
        return service._state()

def resume(service, note: str, *, start_run: bool = False) -> dict[str, Any]:
    """Take a blocked review out of ``blocked``, and with ``start_run`` set the agents going again.

    Resuming used to clear the block and nothing else: the review read
    "running" while no agent was, until someone also pressed Run. The page's
    Resume now starts the run too. It is the run the Run button starts, so a
    review that cannot run -- a checkpoint waiting for a person, a paused
    phase -- is resumed all the same, and the result says why the agents did
    not start instead of the resume failing.
    """
    with service._exclusive():
        if service.orchestrator is None:
            raise RuntimeError("the review is not connected to an automatic run")
        state = service.orchestrator.resume_from_blocked(HumanDecision(True, service.reviewer, note))
    if not start_run:
        return state
    try:
        run = service.start_run()
    except RuntimeError as exc:
        run = {"started": False, "reason": str(exc)}
    return {**state, "run": run}

def revise(service, record_id: str, phase: str, decision: str, reason: str | None = None, note: str = "") -> dict[str, Any]:
    """Replace a previous decision of record with a reviewer's.

    The previous decision is kept in ``decision_history`` and a
    ``human_decision_revised`` event is appended; PRISMA counters are
    re-derived from the authoritative decisions. A revision that changes
    whether the report goes forward reopens full-text review or withdraws
    what stood on the old decision (:func:`_follow_inclusion`), and the
    result says what it withdrew.
    """
    with service._exclusive():
        target = decision_phase(phase).collection
        validate_screening_decision(decision, reason, phase=phase)
        if not note.strip():
            raise ValueError("a revision requires a reviewer note")
        state = service._state()
        review = dict((state.get(target) or {}).get(record_id) or {})
        # The decision of record, a person's or -- where the policy automates the
        # phase -- the automated one: a reviewer may overrule automation, and the
        # automated decision goes into the history like any other it supersedes.
        from kherad.domain.execution import decision_of_record
        previous = review.get(StateKey.HUMAN_FINAL_DECISION) or (decision_of_record(review, state, phase) if review else None)
        if not review or not previous:
            raise KeyError(f"no decision to revise for {record_id}")
        if phase == "eligibility":
            validate_full_text_decision(decision, review)
        if service._busy():
            raise RuntimeError("the agent is currently running; wait for it to pause")
        history = list(review.get("decision_history", []))
        history.append({**previous, "superseded_at": utc_now()})
        review["decision_history"] = history
        review[StateKey.HUMAN_FINAL_DECISION] = {
            "decision": decision, "reviewer": service.reviewer, "approved": True, "note": note,
            "standardized_reason": reason, "free_text_reason": note if reason == "other" else None,
            StateKey.WORKFLOW_VERSION: state.get(StateKey.WORKFLOW_VERSION, 1), "revised": True, "evidence_reference": None,
        }
        update: dict[str, Any] = {target: {record_id: review}}
        withdrew: list[str] = []
        if (previous.get("decision") == "include") != (decision == "include"):
            withdrew = _follow_inclusion(service, state, phase, record_id, decision == "include", update)
        # Counted from the entries as they will stand, by the rule the flow is
        # derived with: a count kept by a second rule drifted from it on the
        # first report awaiting classification, and the PRISMA report refused it.
        from kherad.domain.derivations import stored_prisma_counters
        after = {**state, **{key: {**(state.get(key) or {}), **value} for key, value in update.items()
                             if isinstance(value, dict) and isinstance(state.get(key) or {}, dict)}}
        update[StateKey.PRISMA] = stored_prisma_counters(after)
        service.store.record_event(
            service.review_id, event_id=service._event_id("revision"), action="human_decision_revised", agent="human",
            input={"target": target, "target_id": record_id, "previous": previous.get("decision"), "decision": decision},
            output={"state_update": update, "withdrew": withdrew}, state_update=update,
            decision={"approved": True, "decision": decision, "standardized_reason": reason, "note": note},
            human_review={"reviewer": service.reviewer, "approved": True, "note": note},
        )
        service._gate_closed(update)
        return {**service._state(), "withdrew": withdrew}

#: Per-report work that stands on a decision of record, by the phase revised.
_STANDS_ON = {
    "screening": ((Phase.RETRIEVAL, "its retrieved full text"), (Phase.ELIGIBILITY, "its eligibility decision"),
                  (Phase.EXTRACTION, "its data extraction"), (Phase.RISK_OF_BIAS, "its risk-of-bias assessment")),
    "eligibility": ((Phase.EXTRACTION, "its data extraction"), (Phase.RISK_OF_BIAS, "its risk-of-bias assessment")),
}


def _follow_inclusion(service, state: dict[str, Any], phase: str, record_id: str, included: bool,
                      update: dict[str, Any]) -> list[str]:
    """Carry a revision that changes whether a report goes forward into what stands on it.

    The full-text agent is consulted only while ``fulltext_complete`` is false,
    so a report revised into the review after that phase was signed off was
    never retrieved, assessed or extracted -- and counted nowhere in the flow,
    since it was neither assessed nor recorded as not retrieved. A revision to
    include reopens full-text review exactly as a late record or a supplied
    full text does. A revision away from include withdraws the report's
    retrieval, eligibility, extraction and assessment rather than refusing:
    they are kept in place, flagged, and the ledger says why. Either way the
    included set has changed, so the aggregates built on it are withdrawn and
    rebuilt. Adds to ``update``; returns what was withdrawn, in words.
    """
    from kherad.application.service.config import describe_withdrawals
    if state.get("status") == "completed":
        raise RuntimeError("the review is complete and its PRISMA counts have been reported; "
                           "changing which reports go forward needs a new configuration version")
    withdrew: list[str] = []
    if not included:
        open_item = next((item for item in state.get(StateKey.HUMAN_REVIEW_QUEUE) or []
                          if item.get("status") == "open" and item.get("gate") == state.get(StateKey.PENDING_GATE)
                          and record_id in {(item.get("input") or {}).get("target_id"),
                                            (item.get("input") or {}).get("report_id")}), None)
        if open_item is not None:
            raise RuntimeError("this report has an approval point waiting; answer it before revising the decision it stands on")
        reason = f"{'title/abstract screening' if phase == 'screening' else 'eligibility'} decision revised away from include"
        for later, what in _STANDS_ON[phase]:
            entry = (state.get(later.collection) or {}).get(record_id)
            if entry and not entry.get("withdrawn"):
                withdrawn = {**entry, "withdrawn": True, "withdrawn_reason": reason}
                update[later.collection] = {record_id: withdrawn}
                withdrew.append(what)
    reopened = service._reopen_fulltext_for(state, record_id)
    update.update(reopened)
    return withdrew + describe_withdrawals(state, reopened)

def artifacts_dir(service) -> Path:
    """Where supplied full texts live: beside the review's database."""
    return Path(service.store.path).parent / "artifacts"

#: How a bulk-imported file was tied to its record; ``None`` for a single
#: upload, where the reviewer opened the record and attached the file to it.
MATCH_METHODS = (None, "doi", "pmid", "title", "reviewer", "document")


def reviewer_decided(eligibility: dict[str, Any]) -> bool:
    """Whether a report's eligibility entry carries a reviewer's decision that still stands.

    One withdrawn does not: a reviewer who recorded a report as not retrieved and
    then asked for the retrieval to be tried again has taken that answer back, and
    refusing the paper on the strength of it left no way to supply the paper at all.
    """
    return bool((eligibility.get(StateKey.HUMAN_FINAL_DECISION) or {}).get("decision")) and not eligibility.get("withdrawn")

def upload_fulltext(service, record_id: str, content: bytes, *, filename: str | None = None,
                    content_type: str | None = None, note: str = "",
                    matched_by: str | None = None) -> dict[str, Any]:
    """Attach a full text the reviewer obtained themselves.

    This is not a second retrieval mechanism. The file is written where
    ``SuppliedArtifactRoute`` already looks — named for the record key, which
    is how that route associates a file with a report — so the ordinary
    retrieval step finds it, verifies it against the record like any other
    candidate, and the eligibility workflow continues unchanged. A report whose
    text arrived this way is not a retrieval failure and is not counted as one;
    it is a report retrieved by a different route, and the ledger says which.

    ``matched_by`` says how the file was tied to this record when it came in
    a bulk import -- the DOI, PMID or title the matcher found, confirmed by the
    reviewer, ``reviewer`` where the reviewer chose the record themselves, or
    ``document`` where the record was made from the document it now holds.

    """
    if matched_by not in MATCH_METHODS:
        raise ValueError(f"matched_by must be one of {sorted(m for m in MATCH_METHODS if m)}")
    if not content:
        raise ValueError("the uploaded file is empty")
    with service._exclusive():
        state = service._state()
        if record_id not in (state.get(StateKey.RECORDS) or {}):
            raise KeyError(f"{record_id} is not a record in this review")
        eligibility = (state.get(Phase.ELIGIBILITY.collection) or {}).get(record_id) or {}
        if reviewer_decided(eligibility):
            raise RuntimeError("this report already carries your eligibility decision; "
                               "revise that decision rather than replacing the document it was made on")
        suffix = _upload_suffix(service, content, content_type, filename)
        digest = hashlib.sha256(content).hexdigest()
        directory = service.artifacts_dir()
        directory.mkdir(parents=True, exist_ok=True)
        # The record key is the association: it is what the retrieval route
        # looks a file up by, so naming it anything else would store a document
        # the review cannot connect to the report it belongs to.
        safe_key = re.sub(r"[^A-Za-z0-9._-]", "_", record_id)
        target = directory / f"{safe_key}{suffix}"
        for existing in _other_copies(directory, safe_key, set(service.UPLOAD_SUFFIXES.values())):
            if existing != target:
                existing.unlink()
        target.write_bytes(content)

        record = (state.get(StateKey.RECORDS) or {})[record_id]
        update: dict[str, Any] = {StateKey.SUPPLIED_FULLTEXT: {record_id: {
            "path": target.name, "sha256": digest, "bytes": len(content),
            "uploaded_by": service.reviewer, "uploaded_at": utc_now(),
            "original_filename": filename, "note": note,
            "matched_on": {k: record.get(k) for k in ("doi", "pmid", "title") if record.get(k)},
            **({"matched_by": matched_by} if matched_by else {}),
        }}}
        # A previous failure is withdrawn rather than deleted: the review still
        # tried and failed by the automated routes, and the flow diagram should
        # be able to say so.
        retrieval = dict((state.get(Phase.RETRIEVAL.collection) or {}).get(record_id) or {})
        if retrieval and not retrieval.get("available"):
            update[Phase.RETRIEVAL.collection] = {record_id: {**retrieval, "withdrawn": True,
                                               "withdrawn_reason": "full text supplied by the reviewer"}}
        # A report that already holds a copy -- another paper, a scan nobody can
        # read, an older version -- is given this one instead. Leaving the old
        # retrieval standing meant the file was stored and never read: retrieval
        # does not run again for a report it has, so eligibility and extraction
        # kept reading the copy the reviewer was replacing. Everything read from
        # that copy is withdrawn, and the agents read the new one from the start.
        replaces = (bool(retrieval.get("available")) and not retrieval.get("withdrawn")
                    and retrieval.get("artifact_hash") != digest)
        if replaces:
            reason = "replaced by the full text the reviewer supplied"
            update[Phase.RETRIEVAL.collection] = {record_id: {**retrieval, "withdrawn": True,
                                                              "withdrawn_reason": reason}}
            for phase in (Phase.EXTRACTION, Phase.RISK_OF_BIAS):
                read = (state.get(phase.collection) or {}).get(record_id)
                if read and not read.get("withdrawn"):
                    update[phase.collection] = {record_id: {**read, "withdrawn": True, "withdrawn_reason": reason}}
        existing_eligibility = dict(eligibility)
        if replaces and existing_eligibility and not existing_eligibility.get("withdrawn") \
                and existing_eligibility.get("full_text_available") is not False:
            withdrawn = {**existing_eligibility, "withdrawn": True,
                         "withdrawn_reason": "the document it assessed was replaced by the reviewer"}
            update[Phase.ELIGIBILITY.collection] = {record_id: withdrawn}
            # An automated decision on the old copy no longer counts anywhere.
            from kherad.domain.derivations import stored_prisma_counters
            update[StateKey.PRISMA] = stored_prisma_counters({**state, Phase.ELIGIBILITY.collection: {
                **(state.get(Phase.ELIGIBILITY.collection) or {}), record_id: withdrawn}})
        if existing_eligibility.get("full_text_available") is False:
            update[Phase.ELIGIBILITY.collection] = {record_id: {**existing_eligibility, "withdrawn": True}}
            # This report is no longer one the review failed to retrieve, so the
            # stored counter has to follow. Recomputed rather than decremented:
            # the count is a fact about the current entries, and a counter that
            # is only ever adjusted drifts from them the first time anything
            # else changes.
            live = {key: item for key, item in (state.get(Phase.ELIGIBILITY.collection) or {}).items()
                    if key != record_id and not item.get("withdrawn")}
            update[StateKey.PRISMA] = {"reports_not_retrieved": sum(
                1 for item in live.values() if item.get("full_text_available") is False)}
        update.update(_reopen_if_in_fulltext(service, state, record_id, bool(retrieval or eligibility)))
        from kherad.application.service.config import describe_withdrawals
        withdrew = describe_withdrawals(state, update, record_id)
        service.store.record_event(
            service.review_id, event_id=service._event_id("upload"),
            action="fulltext_supplied", agent="human", tool="manual_upload",
            input={"record_id": record_id, "filename": filename, "content_type": content_type,
                   "bytes": len(content), "note": note, "matched_by": matched_by},
            output={"artifact": target.name, "sha256": digest, "withdrew": withdrew,
                    "matched_on": update[StateKey.SUPPLIED_FULLTEXT][record_id]["matched_on"]},
            source_references=[f"record://{record_id}", f"sha256://{digest}"],
            state_update=update, human_review={"reviewer": service.reviewer},
        )
        service._gate_closed(update)
        return {"record_id": record_id, "artifact": target.name, "sha256": digest,
                "bytes": len(content), "retrieval_will_retry": True, "withdrew": withdrew}

#: The texts the document reader writes beside a stored file, by what replaces its suffix.
_READ_CACHES = (".md", ".ocr.md", ".visual.md")


def _other_copies(directory: Path, safe_key: str, suffixes: set[str]) -> list[Path]:
    """The files already stored for this record key: a copy under each suffix, and what was read from one.

    By name, never by pattern. ``<key>.*`` also matched every record whose key
    continues this one after a dot -- a Cochrane review ``...cd001234`` and its
    update ``...cd001234.pub2`` -- so supplying the first report's paper deleted
    the second's, which its ``supplied_fulltext`` entry went on naming.
    """
    names = {safe_key + suffix for suffix in suffixes}
    names |= {name + ".md" for name in set(names)} | {safe_key + cache for cache in _READ_CACHES}
    return [directory / name for name in sorted(names) if (directory / name).is_file()]


def _upload_suffix(service, content: bytes, content_type: str | None, filename: str | None) -> str:
    """The stored file's suffix: its declared type, else its name, else what its bytes say."""
    suffix = service.UPLOAD_SUFFIXES.get(str(content_type or "").split(";")[0].strip())
    if suffix is None and filename:
        candidate = Path(filename).suffix.lower()
        suffix = candidate if candidate in set(service.UPLOAD_SUFFIXES.values()) else None
    return suffix or (".pdf" if content[:5] == b"%PDF-" else ".txt")


def _reopen_if_in_fulltext(service, state: dict[str, Any], record_id: str, has_fulltext_work: bool) -> dict[str, Any]:
    """Reopen full-text review for a supplied file, if its report is in full-text review.

    It is when it was included at screening or already holds full-text work. A
    paper for a record screening has not decided, or excluded, is only kept: it
    is not in full-text review, and reopening that phase withdrew the synthesis
    and the approvals for a report that was never going to be read. A complete
    review refuses the file either way.
    """
    from kherad.domain.state.document import ReviewState
    if has_fulltext_work or record_id in ReviewState(state).included(Phase.SCREENING):
        return service._reopen_fulltext_for(state, record_id)
    if state.get("status") == "completed":
        raise RuntimeError("the review is complete; a new full text needs a new configuration version")
    return {}

def retry_retrieval(service, record_id: str, note: str = "") -> dict[str, Any]:
    """Withdraw a failed retrieval (and its eligibility entry) so the agent retries.

    Allowed only while the report has no include decision: the previous
    entries are kept, flagged ``withdrawn``, and the retry is recorded.
    """
    with service._exclusive():
        state = service._state()
        retrieval = dict((state.get(Phase.RETRIEVAL.collection) or {}).get(record_id) or {})
        eligibility = dict((state.get(Phase.ELIGIBILITY.collection) or {}).get(record_id) or {})
        if not retrieval or retrieval.get("withdrawn"):
            raise KeyError(f"no retrieval attempt to retry for {record_id}")
        if retrieval.get("available"):
            raise RuntimeError("the full text was already obtained")
        human = (eligibility.get(StateKey.HUMAN_FINAL_DECISION) or {}).get("decision")
        if human == "include":
            raise RuntimeError("the report was included; revise that decision first")
        if human:
            # Retrying over a reviewer's "exclude" or "not retrieved" withdraws
            # that decision, which is a judgment; retrying a failure nobody has
            # judged is not, and stays open to anyone who may run the agents.
            from kherad.application.service import reviewers
            reviewers.require_named(service, state)
        # Only the gate asking about this report: one open for another record
        # refused every retry in the review, under a message naming this one.
        from kherad.domain.state.document import ReviewState
        waiting = ReviewState(state).open_checkpoint() or {}
        asked = waiting.get("input") or {}
        if (waiting.get("gate") == Gate.EVIDENCE_HUMAN_REVIEW and not human and eligibility
                and (asked.get("target"), asked.get("target_id")) == (Phase.ELIGIBILITY.collection, record_id)):
            raise RuntimeError("decide the eligibility decision waiting for this report first")
        if service._busy():
            raise RuntimeError("the agent is currently running; wait for it to pause")
        retrieval["withdrawn"] = True
        update: dict[str, Any] = {Phase.RETRIEVAL.collection: {record_id: retrieval}}
        update.update(service._reopen_fulltext_for(state, record_id))
        if eligibility:
            eligibility["withdrawn"] = True
            update[Phase.ELIGIBILITY.collection] = {record_id: eligibility}
            prisma = dict(state.get(StateKey.PRISMA, {}))
            if eligibility.get("full_text_available") is False and prisma.get("reports_not_retrieved"):
                prisma["reports_not_retrieved"] = int(prisma["reports_not_retrieved"]) - 1
            if human in {"exclude"}:
                update[StateKey.PRISMA] = _recount_prisma(state, Phase.ELIGIBILITY.collection, record_id, {**eligibility, StateKey.HUMAN_FINAL_DECISION: None})
                update[StateKey.PRISMA]["reports_not_retrieved"] = prisma.get("reports_not_retrieved", 0)
            else:
                update[StateKey.PRISMA] = prisma
        service._gate_closed(update)
        service.store.record_event(
            service.review_id, event_id=service._event_id("retry-retrieval"), action="retrieval_retry_requested", agent="human",
            input={"record_key": record_id, "target_id": record_id}, output={"state_update": update}, state_update=update,
            human_review={"reviewer": service.reviewer, "note": note},
        )
        return service._state()

def _withdraw_duplicate(state: dict[str, Any], record_key: str, kept: str) -> dict[str, Any]:
    """The dropped copy's entries in every phase, withdrawn: the kept record carries the paper.

    A copy marked a duplicate after it was screened used to keep its screening,
    retrieval and eligibility entries, and every count went on seeing it: one
    paper, screened twice and counted twice as not retrieved.
    """
    update: dict[str, Any] = {}
    for phase in (Phase.SCREENING, Phase.RETRIEVAL, Phase.ELIGIBILITY, Phase.EXTRACTION, Phase.RISK_OF_BIAS):
        entry = (state.get(phase.collection) or {}).get(record_key)
        if entry and not entry.get("withdrawn"):
            update[phase.collection] = {record_key: {**entry, "withdrawn": True,
                                                     "withdrawn_reason": f"duplicate of {kept}"}}
    return update


def _counts_after(service, state: dict[str, Any], candidates: list[dict[str, Any]],
                  resolution: str, previous: str | None) -> dict[str, int]:
    """The identification counters once a pair is resolved, counted from the search repository.

    Counted afresh, not moved by one: a merge the automated rule made before
    the deduplication step counted its own was never taken off the stored
    figure, and taking that merge back added a record nobody had removed. A
    state with no repository behind it has only the stored figure to move.
    """
    from kherad.domain.derivations.prisma import identification_counts
    try:
        repository = service._repository()
        occurrences, found = repository.count_occurrences(), repository.count_records()
    except sqlite3.OperationalError:  # a hand-built state has no search repository
        found = 0
    if found:
        return identification_counts(occurrences, found, candidates)
    prisma = state.get(StateKey.PRISMA) or {}
    step = {("duplicate", False): 1, ("distinct", True): -1}.get((resolution, previous == "duplicate"), 0)
    unique = int(prisma.get("unique_records", len(state.get(StateKey.RECORDS) or {})))
    return {"unique_records": max(0, unique - step),
            "duplicate_occurrences": max(0, int(prisma.get("duplicate_occurrences", 0)) + step)}


def resolve_duplicate(service, record_key: str, resolution: str, note: str = "") -> dict[str, Any]:
    with service._exclusive():
        if resolution not in {"duplicate", "distinct"}:
            raise ValueError("resolution must be duplicate or distinct")
        state = service._state()
        candidates = [dict(c) for c in (state.get(StateKey.DEDUPLICATION_CANDIDATES) or []) or []]
        # Unresolved, or resolved by the automated policy: a person may revise what
        # no person decided, and says why. A reviewer's own resolution stands.
        match = next((c for c in candidates if c.get("record_key") == record_key
                      and (not c.get("resolved") or c.get("automated"))), None)
        if match is None:
            raise KeyError(f"no unresolved duplicate candidate for {record_key}")
        previous = match.get("resolved") or None
        if previous and not note.strip():
            raise ValueError("revising an automated resolution requires a note saying why")
        match.update({"resolved": resolution, "reviewer": service.reviewer, "note": note, "automated": False,
                      **({"revised_from": previous} if previous else {})})
        prisma = dict(state.get(StateKey.PRISMA, {}))
        update: dict[str, Any] = {StateKey.DEDUPLICATION_CANDIDATES: candidates}
        if resolution == "duplicate" and previous != "duplicate":
            update.update(_withdraw_duplicate(state, record_key, str(match.get("matched_key"))))
        elif resolution == "distinct" and previous == "duplicate":
            # A copy the automated rule dropped was passed over at screening.
            # Counted as a record again, it has to be screened: where it never
            # was, screening is not complete, and the review says so as it does
            # for a record added late.
            screened = (state.get(Phase.SCREENING.collection) or {}).get(record_key) or {}
            if not screened or screened.get("withdrawn") or screened.get("reset"):
                update.update(service._reopen_screening_for(state, record_key))
                service._gate_closed(update)
        update[StateKey.PRISMA] = {**prisma, **_counts_after(service, state, candidates, resolution, previous)}
        service.store.record_event(
            service.review_id, event_id=service._event_id("dedup"), action="duplicate_resolved", agent="human",
            input={"record_key": record_key, "matched_key": match.get("matched_key"), "resolution": resolution,
                   **({"revised_from": previous} if previous else {})},
            output={"state_update": update}, state_update=update,
            human_review={"reviewer": service.reviewer, "note": note},
        )
        return service._state()
