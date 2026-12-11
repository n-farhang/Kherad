"""Full texts a reviewer uploads: stored and read first, linked afterwards.

An upload is not matched against the searches. The file is stored under its
SHA-256, what it says about itself is read from it -- DOI, title, abstract,
authors, year, journal, PMID -- and only then is the review consulted
(``agents.fulltext.recheck``). A document that is a report sought for full
text is attached to it by the ordinary upload. A document for a record that
has not been screened yet is kept for that record, and read only if screening
includes it. A document that is not in the review at all becomes a record of
its own, made from what it says, identified by another method in PRISMA like
a hand-searched paper, with its full text already in place: it is compared for
duplicates, screened on the abstract it printed, and assessed on the text it
is -- PRISMA's order, whichever phase the review is in when it arrives. What
none of these applies to -- a record excluded at title and abstract, several
reports at once, a paper with no readable title -- is kept, with what was read
from it, for the reviewer.

There is no size limit. A file arrives in chunks, each well within one
request, and is assembled on disk; the browser never has to send it whole.
"""
from __future__ import annotations

import hashlib
import re
from pathlib import Path
from typing import Any
from urllib.parse import quote

from kherad.agents.fulltext.agent import human_included
from kherad.agents.fulltext.details import document_details
from kherad.agents.fulltext.recheck import link_document, record_doi
from kherad.agents.fulltext.retrieval import classify
from kherad.agents.search.models import BibliographicRecord
from kherad.agents.search.repository import record_key as repository_key
from kherad.application.service.decisions import reviewer_decided
from kherad.domain.errors import Busy, InvalidRequest
from kherad.domain.services import DOI_RESOLVER, pubmed_url
from kherad.domain.state import utc_now
from kherad.domain.state.keys import Phase, StateKey

UPLOAD_ID = re.compile(r"^[A-Za-z0-9_-]{8,64}$")
SUFFIXES = {"pdf": ".pdf", "html": ".html", "xml": ".xml", "text": ".txt"}


def _incoming(service, upload_id: str) -> tuple[Path, Path]:
    if not UPLOAD_ID.fullmatch(upload_id or ""):
        raise InvalidRequest("an upload id is 8 to 64 letters, digits, dashes or underscores")
    directory = service.artifacts_dir() / "incoming"
    directory.mkdir(parents=True, exist_ok=True)
    return directory / f"{upload_id}.part", directory / f"{upload_id}.next"


def receive_chunk(service, upload_id: str, index: int, content: bytes) -> dict[str, Any]:
    """Append one piece of a file. Pieces arrive in order; chunk 0 starts over."""
    part, counter = _incoming(service, upload_id)
    expected = 0 if index == 0 else int(counter.read_text()) if counter.exists() else 0
    if index != expected:
        raise InvalidRequest(f"chunk {index} arrived out of order; chunk {expected} was expected next")
    with part.open("wb" if index == 0 else "ab") as out:
        out.write(content)
    counter.write_text(str(index + 1))
    return {"upload_id": upload_id, "received": index, "bytes": part.stat().st_size}


def _sought(state: dict[str, Any]) -> list[str]:
    return human_included(state, Phase.SCREENING.collection)


def _awaiting_screening(state: dict[str, Any]) -> list[str]:
    """Records screening has still to decide: a paper for one is kept for it, not set aside."""
    from kherad.domain.state.document import ReviewState
    document = ReviewState(state)
    return [key for key in document.screening_candidates()
            if not document.final_decision(key, Phase.SCREENING).get("decision")]


def finish_upload(service, upload_id: str, *, filename: str = "", content_type: str | None = None,
                  note: str = "", record_id: str | None = None) -> dict[str, Any]:
    """Store the assembled file, read it, recheck it, and attach it where it belongs.

    ``record_id`` is the reviewer's own choice of report, as on a record's
    page: the file is attached there, and the recheck is kept beside it as a
    comparison. Without one, the document's own details decide.
    """
    part, counter = _incoming(service, upload_id)
    if not part.exists():
        raise KeyError(f"no upload {upload_id} is in progress")
    data = part.read_bytes()
    if not data:
        raise InvalidRequest("the file is empty")
    digest = hashlib.sha256(data).hexdigest()
    kind = classify(data, content_type)
    stored = service.artifacts_dir() / "uploads" / f"{digest}{SUFFIXES.get(kind, Path(filename).suffix or '.bin')}"
    stored.parent.mkdir(parents=True, exist_ok=True)
    part.replace(stored)
    counter.unlink(missing_ok=True)
    plain = data.decode("utf-8", errors="replace") if kind in {"text", "html", "xml"} else ""
    details = document_details(data, plain)
    if record_id:
        # Decided under the lock the run closes under: queued while the run can
        # still attach it, or attached directly once it cannot (``running``).
        with service._queue_lock:
            if service._busy():
                return _queue_for_run(service, record_id, {
                    "sha256": digest, "path": str(stored), "filename": filename, "bytes": len(data), "kind": kind,
                    "content_type": content_type, "note": note, "details": details})
    state = service._state()
    recheck = link_document(details, state.get(StateKey.RECORDS) or {}, _sought(state), _awaiting_screening(state))
    if not record_id and recheck["status"] == "unassigned":
        recheck = _add_as_record(service, data, kind, details, filename, note, digest)
    if not record_id and recheck["status"] == "linked":
        recheck = _hold_a_replacement(state, recheck, digest)
    target = record_id or (recheck["record_id"] if recheck["status"] in {"linked", "awaiting_screening"} else None)
    attached = recheck["record_id"] if recheck["status"] == "added" else None
    withdrew: list[str] = list(recheck.pop("withdrew", []) or [])
    if target:
        try:
            attached = service.upload_fulltext(target, data, filename=filename, content_type=content_type,
                                               note=note, matched_by="reviewer" if record_id else recheck["method"])
            withdrew = attached["withdrew"]
        except (KeyError, RuntimeError, ValueError) as exc:
            if record_id:
                raise
            recheck = {**recheck, "status": "refused", "reason": f"{recheck['reason']}, but {exc}"}
    if record_id:
        recheck = {**recheck, "chosen_by_reviewer": record_id}
    entry = {"sha256": digest, "path": str(stored), "filename": filename, "bytes": len(data), "kind": kind,
             "uploaded_by": service.reviewer, "uploaded_at": utc_now(), "note": note,
             "details": details, "recheck": recheck, "withdrew": withdrew,
             "attached_to": (target or recheck["record_id"]) if attached else None}
    return _record(service, entry, "fulltext_uploaded")


def _queue_for_run(service, record_id: str, entry: dict[str, Any]) -> dict[str, Any]:
    """Keep a file for the one report the reviewer chose, to be attached between the run's actions.

    A reviewer should not have to pause the review to supply a paper. Attaching
    it now would race the run: a tool that started before the upload commits
    after it, from its own snapshot -- its retrieval over the withdrawn one, its
    PRISMA counters over the recount. So the file is stored and queued, which
    writes only the upload's own entry, and ``apply_queued_uploads`` attaches it
    on the run's thread before its next action, when nothing is in flight.
    """
    state = service._state()
    _refuse_what_upload_would(state, record_id)
    held = (state.get(StateKey.UPLOADED_FULLTEXT) or {}).get(entry["sha256"]) or {}
    where = held.get("queued_for") or held.get("attached_to")
    if where == record_id:
        return held      # sent again for the report it is already queued for or attached to: nothing to do
    if where:
        raise InvalidRequest(f"this file is already {'queued for' if held.get('queued_for') else 'attached to'} "
                             f"{where}; one document is one report's full text")
    entry = {**entry, "uploaded_by": service.reviewer, "uploaded_at": utc_now(), "withdrew": [],
             "attached_to": None, "queued_for": record_id,
             "recheck": {"status": "queued", "record_id": record_id, "method": "reviewer", "candidates": [],
                         "chosen_by_reviewer": record_id,
                         "reason": "the agents are running; it is attached before their next step"}}
    update = {StateKey.UPLOADED_FULLTEXT: {entry["sha256"]: entry}}
    # Not _exclusive: allowed while the agents run, like a pause. No tool writes
    # this collection, and the store's transaction orders it against the run.
    service.store.record_event(
        service.review_id, event_id=service._event_id("upload"), action="fulltext_upload_queued", agent="human",
        tool="fulltext_upload", input={"filename": entry["filename"], "bytes": entry["bytes"], "note": entry["note"],
                                       "record_id": record_id},
        output={"details": entry["details"], "queued_for": record_id},
        source_references=[f"sha256://{entry['sha256']}", f"record://{record_id}"],
        state_update=update, human_review={"reviewer": service.reviewer})
    return entry


def _refuse_what_upload_would(state: dict[str, Any], record_id: str) -> None:
    """Refuse now what ``upload_fulltext`` would refuse when the queued file is attached.

    Telling a reviewer "queued" for a file that can only be refused later, in
    a listing they may not look at, is the answer arriving too late.
    """
    if record_id not in (state.get(StateKey.RECORDS) or {}):
        raise KeyError(f"{record_id} is not a record in this review")
    if state.get("status") == "completed":
        raise RuntimeError("the review is complete; a new full text needs a new configuration version")
    eligibility = (state.get(Phase.ELIGIBILITY.collection) or {}).get(record_id) or {}
    if reviewer_decided(eligibility):
        raise RuntimeError("this report already carries your eligibility decision; "
                           "revise that decision rather than replacing the document it was made on")


def apply_queued_uploads(service) -> list[str]:
    """Attach every queued upload to its report; run on the run's thread, between actions.

    Each goes through the ordinary upload, as if it had arrived now. One that
    can no longer be attached -- its report has since been decided, the review
    completed -- is kept with the reason, as a refused upload is.
    """
    if service._busy():
        return []
    applied = []
    for entry in (service._state().get(StateKey.UPLOADED_FULLTEXT) or {}).values():
        target = entry.get("queued_for")
        if not target or entry.get("attached_to"):
            continue
        entry = {**entry, "queued_for": None}
        try:
            # The attachment and the entry that says it happened commit together:
            # a failure between them re-attached the file, and reopened full text
            # again, at every step until the second write went through. The
            # service lock is taken before the store's, as every request takes them.
            with service._exclusive(), service.store.transaction():
                done = service.upload_fulltext(target, Path(entry["path"]).read_bytes(),
                                               filename=entry.get("filename"), content_type=entry.get("content_type"),
                                               note=entry.get("note") or "", matched_by="reviewer")
                entry.update(attached_to=target, withdrew=done["withdrew"], recheck={
                    **entry["recheck"], "status": "linked", "reason": "attached between the agents' steps"})
                _record(service, entry, "fulltext_upload_applied")
            applied.append(target)
        except Busy:
            continue  # the review is held by another operation for a moment: still queued, tried next step
        except (KeyError, OSError, RuntimeError, ValueError) as exc:
            entry.update(recheck={**entry["recheck"], "status": "refused", "reason": str(exc)})
            try:
                _record(service, entry, "fulltext_upload_applied")
            except Busy:
                continue      # still queued; refused again, and recorded, at the next step
    return applied


def _hold_a_replacement(state: dict[str, Any], recheck: dict[str, Any], digest: str) -> dict[str, Any]:
    """Hold, rather than attach, a document that would replace a copy already decided on.

    Replacing it withdraws that decision and everything built on it. A linking
    rule is not the reviewer, so it proposes and waits; the reviewer confirms by
    attaching it themselves.
    """
    from kherad.domain.state.document import ReviewState
    key = recheck["record_id"]
    held = (state.get(Phase.RETRIEVAL.collection) or {}).get(key) or {}
    if not held.get("available") or held.get("withdrawn") or held.get("artifact_hash") == digest:
        return recheck
    decision = ReviewState(state).final_decision(key, Phase.ELIGIBILITY).get("decision")
    if not decision or decision == "not_retrieved":
        return recheck
    return {**recheck, "status": "would_replace",
            "reason": f"it is this report, which already holds a copy assessed as {decision}; attaching it "
                      "withdraws that decision and what was built on it, so confirm to replace"}


def _add_as_record(service, data: bytes, kind: str, details: dict[str, Any], filename: str, note: str,
                   digest: str) -> dict[str, Any]:
    """Make the document a record of the review, its full text already supplied.

    The answer is the upload's new recheck: ``added``, or why not. Without a
    title there is nothing to screen, and a paper the review already holds is
    the reviewer's to attach, not a second copy to add.
    """
    from kherad.application.service.ingest import add_found_record
    if not details.get("title"):
        return {"status": "unassigned", "record_id": None, "method": None, "candidates": [],
                "reason": "it is in no record of the review, and no title could be read from it to make one"}
    record = BibliographicRecord(title=details["title"], source="other_method", authors=details.get("authors") or [],
                                 journal=details.get("journal"), publication_date=details.get("year"),
                                 doi=details.get("doi"), pmid=details.get("pmid"), abstract=details.get("abstract"))
    key = repository_key(record)
    # Where the supplied-artifact route looks for a record's file: by its key.
    target = service.artifacts_dir() / f"{re.sub(r'[^A-Za-z0-9._-]', '_', key)}{SUFFIXES.get(kind, '.pdf')}"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(data)
    how = f"full text uploaded by the reviewer ({filename or digest[:12]})" + (f": {note}" if note else "")
    supplied = {StateKey.SUPPLIED_FULLTEXT: {key: {
        "path": target.name, "sha256": digest, "bytes": len(data), "uploaded_by": service.reviewer,
        "uploaded_at": utc_now(), "original_filename": filename, "note": note, "matched_by": "document"}}}
    try:
        added = add_found_record(service, record, method="other_method", note=how, config={"upload": digest},
                                 entry={"method": "fulltext_upload"}, action="record_added_from_full_text",
                                 tool="fulltext_upload",
                                 event_input={"record_id": key, "sha256": digest, "filename": filename},
                                 extra_update=supplied)
    except RuntimeError as exc:
        target.unlink(missing_ok=True)
        return {"status": "refused", "record_id": None, "method": None, "candidates": [], "reason": str(exc)}
    if not added["new_record"]:
        target.unlink(missing_ok=True)
        return {"status": "already_in_review", "record_id": None, "method": None,
                "candidates": [{"record_id": added["record_key"], "title": details["title"], "sought": False}],
                "reason": "the review already holds this paper under the same identifier"}
    return {"status": "added", "record_id": key, "method": "document", "candidates": [], "withdrew": added["withdrew"],
            "reason": "it was in no record of the review, so it was added as one, identified by another "
                      "method; it is screened on its abstract and assessed on this full text"}


def add_upload_as_record(service, digest: str) -> dict[str, Any]:
    """Add a stored upload that is still waiting as a record of its own."""
    entry = dict(((service._state().get(StateKey.UPLOADED_FULLTEXT) or {}).get(digest)) or {})
    if not entry or not Path(entry.get("path") or "").is_file():
        raise KeyError(f"no uploaded document {digest}")
    if entry.get("attached_to"):
        raise InvalidRequest("this document is already attached to a record")
    # Read again from the file: the document is the source, and the rules
    # reading it may have improved since it was uploaded.
    data = Path(entry["path"]).read_bytes()
    kind = entry.get("kind") or classify(data)
    details = document_details(data, data.decode("utf-8", errors="replace") if kind in {"text", "html", "xml"} else "")
    added = _add_as_record(service, data, kind, details, entry.get("filename") or "", entry.get("note") or "", digest)
    if added["status"] != "added":
        raise InvalidRequest(added["reason"])
    entry.update(details=details, withdrew=added.pop("withdrew", []), recheck=added, attached_to=added["record_id"])
    return _record(service, entry, "fulltext_upload_added")


#: A waiting upload can become a record of its own when the recheck placed it
#: nowhere: in no record, or refused as one. Anything else is attached, or is
#: the reviewer's to attach.
ADDABLE = frozenset({"unassigned", "refused"})
#: Batch previews held at once; an older one must be previewed again.
PREVIEWS_KEPT = 5


def _addable(entry: dict[str, Any]) -> bool:
    return (not entry.get("attached_to") and (entry.get("recheck") or {}).get("status") in ADDABLE
            and Path(entry.get("path") or "").is_file())


def preview_adding_records(service) -> dict[str, Any]:
    """Which waiting uploads adding them all would make records of, held under an id.

    Adding a batch is confirmed against exactly this list. The page used to
    decide the batch from its own copy of the listing, and a document another
    tab had attached since, or one uploaded since, went with the click.
    """
    import uuid
    waiting = [entry for entry in (service._state().get(StateKey.UPLOADED_FULLTEXT) or {}).values() if _addable(entry)]
    preview_id = uuid.uuid4().hex[:12]
    previews = service.__dict__.setdefault("_add_record_previews", {})
    previews[preview_id] = {"sha256": [entry["sha256"] for entry in waiting], "created_at": utc_now()}
    for stale in list(previews)[:-PREVIEWS_KEPT]:
        previews.pop(stale)
    return {"preview_id": preview_id, "uploads": [
        {"sha256": entry["sha256"], "filename": entry.get("filename") or "",
         "title": (entry.get("details") or {}).get("title"), "doi": (entry.get("details") or {}).get("doi"),
         "reason": (entry.get("recheck") or {}).get("reason")} for entry in waiting]}


def add_previewed_records(service, payload: dict[str, Any]) -> dict[str, Any]:
    """Add the uploads a held preview listed, and only those; each is checked again as it is added.

    A preview is used once. One that is no longer held, or a document it did
    not list, is refused before anything is added, rather than adding part of a
    batch the reviewer did not see.
    """
    previews = service.__dict__.get("_add_record_previews") or {}
    held = previews.get(str(payload.get("preview_id") or ""))
    if held is None:
        raise InvalidRequest("that preview is no longer held (the workspace may have restarted); preview again")
    selected = payload.get("selected")
    if not isinstance(selected, list) or not all(isinstance(sha, str) for sha in selected):
        raise InvalidRequest("selected must be a list of documents from the preview")
    unknown = sorted(set(selected) - set(held["sha256"]))
    if unknown:
        raise InvalidRequest(f"not in this preview: {', '.join(sha[:12] for sha in unknown[:5])}")
    previews.pop(str(payload["preview_id"]), None)
    added, skipped = [], []
    for digest in dict.fromkeys(selected):
        entry = (service._state().get(StateKey.UPLOADED_FULLTEXT) or {}).get(digest) or {}
        if not _addable(entry):
            skipped.append({"sha256": digest, "reason": "attached or changed since the preview"})
            continue
        try:
            added.append(add_upload_as_record(service, digest))
        except (InvalidRequest, KeyError) as exc:
            skipped.append({"sha256": digest, "reason": str(exc).strip("'\"")})
    return {"added": added, "skipped": skipped}


def assign_upload(service, digest: str, record_id: str, note: str = "") -> dict[str, Any]:
    """The reviewer attaches an uploaded document the recheck could not place."""
    entry = dict(((service._state().get(StateKey.UPLOADED_FULLTEXT) or {}).get(digest)) or {})
    if not entry or not Path(entry.get("path") or "").is_file():
        raise KeyError(f"no uploaded document {digest}")
    done = service.upload_fulltext(record_id, Path(entry["path"]).read_bytes(), filename=entry.get("filename"),
                                   note=note or entry.get("note") or "", matched_by="reviewer")
    entry.update(attached_to=record_id, withdrew=done["withdrew"],
                 recheck={**entry.get("recheck", {}), "chosen_by_reviewer": record_id})
    return _record(service, entry, "fulltext_upload_assigned")


def _record(service, entry: dict[str, Any], action: str) -> dict[str, Any]:
    update = {StateKey.UPLOADED_FULLTEXT: {entry["sha256"]: entry}}
    with service._exclusive():
        service.store.record_event(
            service.review_id, event_id=service._event_id("upload"), action=action, agent="human",
            tool="fulltext_upload", input={"filename": entry["filename"], "bytes": entry["bytes"], "note": entry["note"]},
            output={"details": entry["details"], "recheck": entry["recheck"], "attached_to": entry["attached_to"]},
            source_references=[f"sha256://{entry['sha256']}"] + ([f"record://{entry['attached_to']}"]
                                                                   if entry["attached_to"] else []),
            state_update=update, human_review={"reviewer": service.reviewer})
    return entry


def article_link(record: dict[str, Any]) -> dict[str, Any]:
    """Where a reviewer can open the paper to download it themselves: its DOI, else its PubMed page.

    Only a link. The reviewer's own browser, with their own library access,
    fetches the paper; the workspace works around no access control.
    """
    doi = record_doi(record)
    pmid = str(record.get("pmid") or "").strip()
    if doi:
        return {"doi": doi, "pmid": pmid or None, "link": DOI_RESOLVER + quote(doi, safe="/:;()._-"),
                "link_label": f"doi:{doi}"}
    if pmid.isdigit():
        return {"doi": None, "pmid": pmid, "link": pubmed_url(pmid),
                "link_label": f"PubMed {pmid}"}
    return {"doi": None, "pmid": pmid or None, "link": None, "link_label": None}


#: The order ``uploads`` lists reports in: those retrieval tried and could not
#: get first, then those it has not reached, a supplied file not yet read, a
#: full text held, and a report already decided.
STANDING_ORDER = {"not_retrieved": 0, "not_tried": 1, "supplied": 2, "has_full_text": 3, "decided": 4}


def uploads(service, reports_only: bool = False) -> dict[str, Any]:
    """What was uploaded, newest first, and the reports a document can be given to.

    ``reports_only`` answers the retrieval page, which polls while the agents
    run and needs only the reports: the upload history, and the control panel
    it may consult to name the next phase, are left out.
    """
    state = service._state()
    records = state.get(StateKey.RECORDS) or {}
    retrieval = state.get(Phase.RETRIEVAL.collection) or {}
    eligibility = state.get(Phase.ELIGIBILITY.collection) or {}
    supplied = state.get(StateKey.SUPPLIED_FULLTEXT) or {}

    def standing(key: str) -> str:
        # "Decided" here is what makes ``upload_fulltext`` refuse a file: your own
        # eligibility decision. Not the decision of record, which reads a failed
        # retrieval as "not_retrieved" and so disabled exactly the reports a
        # reviewer comes to supply; an automated decision gives way to a new copy.
        if reviewer_decided(eligibility.get(key) or {}):
            return "decided"
        held = retrieval.get(key) or {}
        live = held and not held.get("withdrawn")
        if live and held.get("available"):
            return "has_full_text"
        # Not retrieved only once retrieval has tried: before that nobody knows
        # which papers are missing, and saying so counted every paper not yet
        # reached. The retrieval stage's own count reads the same way.
        if live:
            return "not_retrieved"
        return "supplied" if key in supplied else "not_tried"

    reports = sorted(({"record_id": key, "title": (records.get(key) or {}).get("title"), "standing": standing(key),
                       **article_link(records.get(key) or {})}
                      for key in _sought(state)), key=lambda r: STANDING_ORDER[r["standing"]])

    def failed(key: str) -> bool:
        held = retrieval.get(key) or {}
        return bool(held) and not held.get("withdrawn") and not held.get("available")
    counts = {"reports_missing": sum(1 for r in reports if r["standing"] == "not_retrieved"),
              "reports_not_tried": sum(1 for r in reports if r["standing"] == "not_tried"),
              # Missing too, and in the retrieval stage's count, but already carrying
              # the reviewer's decision, so no file can be given to them here.
              "reports_missing_decided": sum(1 for r in reports if r["standing"] == "decided" and failed(r["record_id"]))}
    if reports_only:
        return {"reports": reports, **counts}
    listed = [{**entry, "progress": progress(state, entry)} for entry in sorted(
        (state.get(StateKey.UPLOADED_FULLTEXT) or {}).values(), key=lambda e: e.get("uploaded_at") or "", reverse=True)]
    # The workspace does not run the agents by itself: while an upload is not yet
    # extracted, name the control that moves it on. Only then: the control panel
    # derives the whole workflow, and the pages that list uploads poll.
    unfinished = any(e["progress"]["step"] in UNFINISHED for e in listed)
    ready = next((row for row in service.phases().get("phases", []) if row.get("status") == "READY"), None) \
        if unfinished else None
    return {"uploads": listed,
            # What "Add all as new records" would add, decided here rather than by the page.
            "addable": [entry["sha256"] for entry in listed if _addable(entry)],
            "next_phase": {"key": ready["key"], "label": ready["label"]} if ready and unfinished else None,
            # The reports a paper can be given to, those still missing a full text
            # first: they are what a reviewer comes to supply.
            "reports": reports, **counts}


#: Where an upload can stand. The first four still need a phase to run.
UNFINISHED = {"awaiting_screening", "not_read", "read", "assessed"}


def progress(state: dict[str, Any], entry: dict[str, Any]) -> dict[str, Any]:
    """How far the pipeline has got with this uploaded document.

    Read from the review, and checked by the document's SHA-256 at each step, so
    "read" means retrieval holds these bytes and "extracted" means the data came
    from them -- not merely that the report it went to has been extracted.
    """
    from kherad.domain.state.document import ReviewState
    key, sha = entry.get("attached_to"), entry.get("sha256")
    if not key and entry.get("queued_for"):
        return {"step": "queued", "label": "queued: attached before the agents' next step"}
    if not key:
        return {"step": "not_attached", "label": "not attached to a report"}
    document = ReviewState(state)
    screening = document.final_decision(key, Phase.SCREENING).get("decision")
    if screening is None and key not in document.included(Phase.SCREENING):
        return {"step": "awaiting_screening", "label": "waiting for title/abstract screening"}
    if screening == "exclude":
        return {"step": "excluded_at_screening", "label": "excluded at title/abstract, so not read"}

    def live(phase: Phase) -> dict[str, Any]:
        item = (state.get(phase.collection) or {}).get(key) or {}
        return {} if item.get("withdrawn") else item

    retrieval, eligibility, extraction = live(Phase.RETRIEVAL), live(Phase.ELIGIBILITY), live(Phase.EXTRACTION)
    if not retrieval:
        return {"step": "not_read", "label": "not read yet"}
    if retrieval.get("artifact_hash") != sha:
        return {"step": "superseded", "label": "another copy of this report is the one in use"}
    if eligibility.get("document_hash") != sha:
        return {"step": "read", "label": "read; eligibility not assessed yet"}
    decision = document.final_decision(key, Phase.ELIGIBILITY).get("decision")
    if eligibility.get("full_text_available") is False:
        return {"step": "not_assessable", "label": "read, but could not be assessed: " + str(
            eligibility.get("unreadable_reason") or "no readable text")}
    if decision != "include":
        return {"step": "decided", "label": f"assessed: {decision or 'awaiting a decision'}"}
    if extraction.get("document_hash") != sha:
        return {"step": "assessed", "label": "assessed: include; not extracted yet"}
    return {"step": "extracted", "label": "assessed: include; extracted"}
