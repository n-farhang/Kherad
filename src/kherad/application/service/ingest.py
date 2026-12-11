"""Getting records in by hand or from a file, and accounting for each batch.

A database search is one route into a review; a RIS export, a citation
chased by hand and an update search are the others. PRISMA reports them
apart, so each opens its own batch and says which method it was."""
from __future__ import annotations

import logging
import sqlite3
from typing import Any

from kherad.agents.search.identifiers import resolve
from kherad.agents.search.importers import parse_records
from kherad.agents.search.repository import SearchRepository
from kherad.agents.search.repository import record_key as repository_key
from kherad.domain.state import utc_now
from kherad.domain.state.keys import Phase, StateKey

logger = logging.getLogger(__name__)


def _searches_for(service, record_id: str) -> list[dict[str, Any]]:
    try:
        return service._repository().batches_for(record_id)
    except sqlite3.OperationalError as exc:  # a hand-built state has no search repository
        logger.warning("search repository unreadable review_id=%s: %s", service.review_id, exc)
        return []

def _pool_snapshot(service) -> dict[str, int]:
    repository = service._repository()
    return {"records": repository.count_records(), "occurrences": repository.count_occurrences()}

def _previous_batch_for(service, repository: SearchRepository, source: str) -> str | None:
    """The last completed batch from this source — the one a repeat updates."""
    earlier = [b for b in repository.batches() if b["source"] == source and b["status"] == "completed"]
    return earlier[-1]["batch_id"] if earlier else None

def _search_batch_summary(service, repository: SearchRepository, batch_ids: list[str],
                          before: dict[str, int]) -> dict[str, Any]:
    """What this search actually added to the review.

    Every number is counted from the pool and the decisions, never carried
    over from the search's own report of itself: the point of the summary is
    to say how much of what came back the review had already seen.
    """
    from kherad.domain.execution import decision_of_record
    state = service._state()
    wanted = set(batch_ids)
    batches = [b for b in repository.batches() if b["batch_id"] in wanted]
    keys = repository.keys_for_batches(batch_ids)
    retrieved = sum(b["retrieved"] for b in batches)
    new_unique = sum(b["new_records"] for b in batches)
    screening = state.get(Phase.SCREENING.collection) or {}

    def live(key: str) -> dict[str, Any] | None:
        item = screening.get(key)
        return item if item and not item.get("withdrawn") and not item.get("reset") else None

    already_processed = sum(1 for key in keys
                            if live(key) and decision_of_record(live(key), state, "screening").get("decision"))
    return {
        "previous_records": before.get("records", 0),
        "retrieved": retrieved,
        "duplicates": max(0, retrieved - new_unique),
        "new_unique": new_unique,
        "already_known": max(0, len(keys) - new_unique),
        "already_processed": already_processed,
        "new_requiring_screening": sum(1 for key in keys if live(key) is None),
        "records_now": repository.count_records(),
        "batch_ids": list(batch_ids),
    }

def _absorb_new_records(service, state: dict[str, Any], summary: dict[str, Any],
                        batch_ids: list[str], update_search: bool) -> dict[str, Any]:
    """Fold a new search batch into a review that is already under way.

    What this deliberately does not do is as important as what it does. No
    screening decision, eligibility decision, extraction or risk-of-bias
    assessment is touched: a paper this search found again is the same paper
    the review already judged, and judging it twice would be the bug. What
    does change is everything that was a statement about the *set*:
    deduplication runs again over the combined pool, screening re-opens so
    the new papers are screened, and the synthesis and the PRISMA report
    stop counting as done — they described an evidence base that has since
    changed. That is recorded and shown rather than quietly regenerated.
    """
    update: dict[str, Any] = {}
    if update_search and state.get("search_sufficiency_basis") == "human_approval":
        # The confirmation was a claim about a search that has now changed.
        update.update({StateKey.SEARCH_APPROVED: None, StateKey.SEARCH_SUFFICIENT: None,
                       "search_sufficiency_basis": None})
    if not summary.get("new_unique"):
        return update
    update[StateKey.DEDUPLICATED] = None
    if state.get(StateKey.SCREENING_COMPLETE):
        update[StateKey.SCREENING_COMPLETE] = None
    # A checkpoint open when the search landed was about to assert that a
    # phase was finished over a set that has just grown.
    update.update(service._close_open_gate(state, "screening"))
    update.update(service._invalidate_downstream(state, "retrieval"))
    update[StateKey.EVIDENCE_BASE_CHANGED] = {
        "batch_ids": list(batch_ids), "at": utc_now(), "by": service.reviewer,
        "new_records": summary["new_unique"], "requiring_screening": summary["new_requiring_screening"],
        "note": (f"{summary['new_unique']} record(s) entered the review after a new search; "
                 "the synthesis and the PRISMA report describe the evidence base as it was before"),
    }
    return update

def search_batches(service) -> dict[str, Any]:
    """Every search this review has run, and what each one contributed.

    The contribution is counted over the records a batch was the first to
    retrieve, which is what makes it possible to ask the question no single
    search can answer for itself: did this database earn its place in the
    protocol?
    """
    from kherad.domain.execution import decision_of_record, included_keys
    repository = service._repository()
    state = service._state()
    introduced = repository.introduced_by_batch()
    screening, eligibility = state.get(Phase.SCREENING.collection) or {}, state.get(Phase.ELIGIBILITY.collection) or {}
    included_at_fulltext = set(included_keys(state, Phase.ELIGIBILITY.collection))
    batches = []
    for batch in repository.batches():
        keys = introduced.get(batch["batch_id"], [])
        decided = [k for k in keys if (screening.get(k) or {}).get("withdrawn") is not True
                   and decision_of_record(screening.get(k) or {}, state, "screening").get("decision")]
        batches.append({**batch, "introduced": len(keys),
                        "decided": len(decided),
                        "awaiting_screening": len(keys) - len(decided),
                        "screened_in": sum(1 for k in keys if decision_of_record(
                            screening.get(k) or {}, state, "screening").get("decision") == "include"),
                        "included_studies": sum(1 for k in keys if k in included_at_fulltext),
                        "assessed_at_fulltext": sum(1 for k in keys if k in eligibility)})
    return {"batches": batches,
            "records": repository.count_records(),
            StateKey.EVIDENCE_BASE_CHANGED: state.get(StateKey.EVIDENCE_BASE_CHANGED),
            "search_confirmed": bool(state.get("search_sufficiency_basis") == "human_approval"),
            "kinds": {"systematic": "database search", "manual": "hand search or citation chasing"}}

def new_search(service, payload: dict[str, Any]) -> dict[str, Any]:
    """Run another search on this review, months or minutes after the last one.

    One entry point over the three ways records enter — a database API, an
    export file, a record found by hand — because from the review's point of
    view they are the same event: a search batch, dated and attributed, whose
    records join the pool the review already holds.
    """
    kind = str(payload.get("kind") or ("manual" if (payload.get("identifier") or payload.get("identifiers"))
                                       else "systematic")).strip()
    if kind not in {"systematic", "manual"}:
        raise ValueError("kind must be systematic (a database search) or manual (hand search, citation chasing)")
    if kind == "manual":
        identifiers = payload.get("identifiers") or ([payload["identifier"]] if payload.get("identifier") else [])
        identifiers = [str(i).strip() for i in identifiers if str(i).strip()]
        if not identifiers and not payload.get("content"):
            raise ValueError("a manual search needs at least one DOI or PubMed ID, or an export file")
        if payload.get("content"):
            return service.import_records({**payload, "source": payload.get("source") or "hand_search"})
        before = service._pool_snapshot()
        results, batch_ids, failures = [], [], []
        for identifier in identifiers:
            try:
                result = service.hand_search({**payload, "identifier": identifier})
                results.append(result); batch_ids.append(result["batch_id"])
            except Exception as exc:   # one bad identifier must not lose the others
                failures.append({"identifier": identifier, "error": f"{type(exc).__name__}: {exc}"})
        if not results:
            raise RuntimeError("; ".join(f["error"] for f in failures) or "no record was added")
        return {"kind": "manual", "records": results, "failures": failures, "batch_ids": batch_ids,
                "summary": service._search_batch_summary(service._repository(), batch_ids, before)}
    if payload.get("content"):
        return {"kind": "systematic", **service.import_records(payload)}
    return {"kind": "systematic", **service.search_metadata(payload)}

def hand_search(service, payload: dict[str, Any]) -> dict[str, Any]:
    """Add one record the reviewer found outside the database search.

    The note is required for the same reason a database query is: a record
    that appears in the review with no account of how it was found cannot be
    reproduced by anyone, and "manually added" is not an account. It is stored
    as the occurrence's query, which is the field that already carries how a
    record was found for every other record in the review.
    """
    method = str(payload.get("method") or "hand_search").strip()
    if method not in service.HAND_SEARCH_METHODS:
        raise ValueError(f"method must be one of {sorted(service.HAND_SEARCH_METHODS)}")
    note = str(payload.get("note") or "").strip()
    if not note:
        raise ValueError("say how you found this record, so the search can be reproduced "
                         "— a reference list, a citing article, a colleague, a hand search of a journal")
    identifier = str(payload.get("identifier") or "").strip()
    with service._exclusive():
        service._guard_records_addable(service._state())
        record = resolve(identifier, source=method)
    added = add_found_record(service, record, method=method, note=note, config={"identifier": identifier},
                             entry={"method": "hand_search", "identifier": identifier},
                             action="record_hand_searched", tool="hand_search",
                             event_input={"identifier": identifier, "method": method, "note": note})
    return {"title": record.title, "doi": record.doi, "pmid": record.pmid,
            "method": method, "method_label": service.HAND_SEARCH_METHODS[method],
            **{k: v for k, v in added.items() if k != "record_key"}}

def add_found_record(service, record: Any, *, method: str, note: str, config: dict[str, Any],
                     entry: dict[str, Any], action: str, tool: str, event_input: dict[str, Any],
                     extra_update: dict[str, Any] | None = None) -> dict[str, Any]:
    """Add one record found outside the database search, as its own batch.

    Shared by a hand search and a full text the reviewer uploaded: either way
    the record is identified by another method, joins the pool, and is screened
    like every other record. ``extra_update`` travels in the same event.
    """
    with service._exclusive():
        state = service._state()
        service._guard_records_addable(state)
        repository = service._repository()
        before_pool = service._pool_snapshot()
        before = repository.count_records()
        with service.store.transaction():
            batch_id = repository.open_batch(kind="manual", method=method, source=method, query=note,
                                             note=note or None, config=config)
            counts = repository.ingest([record], note, batch_id=batch_id)
            repository.close_batch(batch_id, retrieved=counts["retrieved"])
            duplicate_of = None
            if not counts["new_records"]:
                # Already in the review from a database search. That is not a
                # failure and not a duplicate to resolve: it is one record that
                # two methods found, which is exactly what the occurrence table
                # is for, and PRISMA counts it under both.
                duplicate_of = repository_key(record)
            batch = {"source": method, "query": note, "retrieved": 1,
                     "new_records": counts["new_records"], "searched_at": utc_now(),
                     "already_present": bool(duplicate_of), "batch_id": batch_id, **entry}
            update = service._apply_ingest(repository, [method], [batch], note, None)
            reopened = {} if duplicate_of else service._reopen_screening_for(state, repository_key(record))
            update.update(reopened)
            if extra_update and not duplicate_of:
                update.update(extra_update)
            from kherad.application.service.config import describe_withdrawals
            withdrew = describe_withdrawals(state, update)
            service._gate_closed(update)
            service.store.record_event(
                service.review_id, event_id=service._event_id(tool), action=action, agent="human", tool=tool,
                input=event_input,
                output={"title": record.title, "doi": record.doi, "pmid": record.pmid,
                        "new_record": bool(counts["new_records"]),
                        "already_identified_by_search": bool(duplicate_of)},
                state_update=update, human_review={"reviewer": service.reviewer},
            )
        return {"record_key": repository_key(record), "new_record": bool(counts["new_records"]), "withdrew": withdrew,
                "already_identified_by_search": bool(duplicate_of), "screening_reopened": bool(reopened),
                "batch_id": batch_id, "summary": service._search_batch_summary(repository, [batch_id], before_pool),
                "records": repository.count_records(), "added_records": repository.count_records() - before}

def import_records(service, payload: dict[str, Any]) -> dict[str, Any]:
    """Ingest records exported from a database that cannot be searched over an API."""
    source = str(payload.get("source", "")).strip()
    if not source:
        raise ValueError("a source is required")
    content = payload.get("content") or ""
    query = str(payload.get("query") or service._protocol_query(source) or "").strip()
    if not query:
        raise ValueError("the query you ran in the database is required so the search stays reproducible")
    searched_at = str(payload.get("searched_at") or "").strip() or utc_now()
    update_search = bool(payload.get("update"))
    with service._exclusive():
        before = service._pool_snapshot()
        service._guard_search_open(service._state(), update=update_search)
        records, fmt = parse_records(content, source, str(payload.get("format", "auto")),
                                     payload.get("filename"))
        # The same cap the automated search honours: an import is the manual
        # form of a database search and counts the same way in PRISMA, so a
        # protocol that limits one has to limit the other or the limit means
        # nothing.
        cap = ((service.configuration().get("search_policy") or {}).get("max_records_per_source"))
        capped_out = 0
        if cap and len(records) > int(cap):
            capped_out = len(records) - int(cap)
            records = records[:int(cap)]
        repository = service._repository()
        # The records and the event that accounts for them commit together,
        # or the repository would hold records the ledger cannot explain.
        with service.store.transaction():
            batch_id = repository.open_batch(
                kind="systematic", method="file_import", source=source, query=query,
                searched_at=searched_at, note=str(payload.get("note") or "") or None,
                updates_batch=service._previous_batch_for(repository, source),
                config={"format": fmt, "filename": payload.get("filename"),
                        "record_cap": int(cap) if cap else None,
                        StateKey.WORKFLOW_VERSION: service._state().get(StateKey.WORKFLOW_VERSION)})
            counts = repository.ingest(records, query, searched_at, batch_id=batch_id)
            repository.close_batch(batch_id, retrieved=counts["retrieved"])
            entry = {"source": source, "query": query, "retrieved": len(records),
                     "new_records": counts["new_records"], "total_available": payload.get("total_available"),
                     "pages": None, "truncated": False, "searched_at": searched_at,
                     "method": "file_import", "format": fmt, "filename": payload.get("filename"),
                     "record_cap": int(cap) if capped_out else None, "capped_out": capped_out or None,
                     "batch_id": batch_id, "known_records": counts["known_records"]}
            update = service._apply_ingest(repository, [source], [entry], query, None)
            summary = service._search_batch_summary(repository, [batch_id], before)
            update.update(service._absorb_new_records(service._state(), summary, [batch_id], update_search))
            service._gate_closed(update)
            service.store.record_event(
                service.review_id, event_id=service._event_id("import"),
                action="records_imported", agent="human", tool="file_import",
                input={"source": source, "query": query, "format": fmt,
                       "filename": payload.get("filename"), "searched_at": searched_at,
                       "characters": len(content), "update_search": update_search},
                output={"state_update": update, "parsed": len(records),
                        "new_records": counts["new_records"], "summary": summary, "batch_id": batch_id},
                state_update=update, source_references=[f"database://{source}"],
                human_review={"reviewer": service.reviewer},
            )
        return {"source": source, "format": fmt, "parsed": len(records),
                "new_records": counts["new_records"], "searched_at": searched_at,
                "batch_id": batch_id, "summary": summary}
