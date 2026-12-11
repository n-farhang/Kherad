"""Searching a database, importing an export, and adding a record by hand.

Every search is a batch, appended: a search run again next year is a new
batch rather than a rewrite of the old one, which is what lets a review
be updated without losing what it already knows."""
from __future__ import annotations

import re
import uuid
from dataclasses import dataclass
from typing import Any

from kherad.domain.publication_dates import outside
from kherad.domain.services import SearchSource
from kherad.domain.state import utc_now
from kherad.domain.state.keys import StateKey

#: Pages per database a workspace search may read, at 100 records a page.
MAX_PAGES = 50


@dataclass(frozen=True)
class MetadataSearchPlan:
    """What to search, settled before anything is fetched or written.

    Named apart from ``search.models.SearchPlan``, which is the orchestrator's
    plan for the agent's own search. This one is a workspace request.
    """

    sources: list[str]
    supplied: str
    per_source_queries: dict[str, Any]
    update: bool
    max_pages: int
    page_size: int
    record_cap: int | None
    date_from: str | None
    date_to: str | None
    note: str | None


@dataclass(frozen=True)
class ProbeResult:
    """What the databases answered, before any of it is written down."""

    #: (source, query, records, total available, pages read, truncated)
    fetched: list[tuple[str, str, list[Any], int, int, bool]]
    #: A database that could not be reached. Kept, never silently dropped.
    failures: list[dict[str, str]]
    #: The source a stop request landed before, if one did.
    stopped_at: str | None = None




def _search_config(service, payload: dict[str, Any], pages: int, truncated: bool) -> dict[str, Any]:
    """What the search was run with, so it can be repeated exactly."""
    state = service._state()
    policy = (service.configuration().get("search_policy") or {})
    return {StateKey.WORKFLOW_VERSION: state.get(StateKey.WORKFLOW_VERSION), "pages": pages, "truncated": truncated,
            "max_pages": payload.get("max_pages"), "page_size": payload.get("page_size"),
            "max_records_per_source": policy.get("max_records_per_source"),
            "prompt_version": getattr(service.orchestrator, "prompt_version", None)}





def _guard_search_open(service, state: dict[str, Any], *, update: bool = False) -> None:
    """Refuse an accidental change to a confirmed search; allow a declared one.

    Confirming the search is a claim about what was searched, so a query run
    after it must not slip in unnoticed. An *update* search is the opposite:
    the reviewer is saying, on the record, that the review is being brought
    forward. It is allowed, it opens a new batch, and it re-opens the
    confirmation so the claim is made again over the search as it now is.
    """
    if state.get(StateKey.SEARCH_SUFFICIENT) and state.get("search_sufficiency_basis") == "human_approval" and not update:
        raise RuntimeError("the search has already been confirmed by a reviewer; "
                           "run this as an update search to add a new search batch to it")

def search_metadata(service, payload: dict[str, Any]) -> dict[str, Any]:
    """Run the protocol query against each selected source that can be searched.

    Three parts: settle what to search, ask the databases, write what they
    answered. The middle one talks to the network and the last one holds
    the write transaction, which is why they are not the same step.
    """
    plan = service._search_plan(payload)
    with service._exclusive():
        before = service._pool_snapshot()
        service._guard_search_open(service._state(), update=plan.update)
        repository = service._repository()
        run_id = uuid.uuid4().hex[:12]
        service._operation = {"kind": "search", "label": f"searching {len(plan.sources)} database(s)",
                           "started_at": utc_now(), "sources": list(plan.sources)}
        try:
            probe = service._probe_sources(plan)
            if not probe.fetched:
                if probe.stopped_at:
                    service._write_control(None, "search_stopped", {"stopped_before": probe.stopped_at})
                    raise RuntimeError(f"the search was stopped before {probe.stopped_at} was searched; "
                                       "nothing was added to the review")
                raise RuntimeError("; ".join(f"{f['source']}: {f['error']}" for f in probe.failures)
                                   or "no source returned any result")
            result = service._absorb_search(plan, probe, repository, run_id, before, payload)
        finally:
            service._operation = None
        if probe.stopped_at:
            # What was fetched is kept and accounted for; the rest was not searched.
            service._write_control(None, "search_stopped", {"stopped_before": probe.stopped_at,
                                                         "sources_searched": result["sources"]})
        return result

def _search_plan(service, payload: dict[str, Any]) -> "MetadataSearchPlan":
    """Read the request and the protocol into one settled set of parameters.

    Everything here is a decision about *what* to search, made before
    anything is fetched or written, so it can be checked without a network
    or a database.
    """
    if not service.adapters:
        raise RuntimeError("no metadata search adapters are configured")
    sources = payload.get("sources") or service.configuration().get("search_sources", [])
    if not isinstance(sources, list) or not sources:
        raise ValueError("at least one search source is required")
    record_cap = (service.configuration().get("search_policy") or {}).get("max_records_per_source")
    return MetadataSearchPlan(
        sources=list(sources),
        # ``or ""``: the form sends null for a blank override, and str(None) is the
        # word "None", which was searched as a query in its own right.
        supplied=str(payload.get("query") or "").strip(),
        per_source_queries=dict(payload.get("queries") or {}),
        update=bool(payload.get("update")),
        # Clamped rather than trusted: these come off an HTTP request, and
        # a page count of a million is a denial of service against the
        # database being searched.
        # Defaults to the ceiling, not to a sample: five pages stopped a PubMed
        # search at 500 of 3,141 and nobody had asked for 500.
        max_pages=max(1, min(int(MAX_PAGES if payload.get("max_pages") in (None, "") else payload["max_pages"]),
                             MAX_PAGES)),
        page_size=min(int(payload.get("page_size", 100)), 100),
        record_cap=int(record_cap) if record_cap else None,
        date_from=payload.get("date_from"),
        date_to=payload.get("date_to"),
        note=str(payload.get("note") or "") or None,
    )

def _search_query_for(service, plan: "MetadataSearchPlan", source: str) -> str:
    """The query this source is asked, and how the date range reaches it.

    Precedence: a per-database query, then one typed for all of them, then
    the protocol's. PubMed takes the date range inside the query because
    its API has no date parameter; every other adapter is filtered on the
    results, which is why the range is applied twice in different ways.
    """
    query = str(plan.per_source_queries.get(source) or plan.supplied
                or service._protocol_query(source) or "").strip()
    if not query:
        raise ValueError(f"no query is defined for {source}; add one to the protocol or type one")
    if re.search(r"[“”‘’]", query):
        # Refused rather than corrected: the query is recorded verbatim, and a
        # database reads a curly quote as a character, not as a phrase.
        raise ValueError(f"the {source} query contains typographic quotes (“ ” ‘ ’); "
                         "replace them with straight quotes so the database reads the phrases")
    if source == SearchSource.PUBMED and (plan.date_from or plan.date_to):
        start = (plan.date_from or "1800/01/01").replace("-", "/")
        end = (plan.date_to or "3000/12/31").replace("-", "/")
        return f"({query}) AND ({start}[dp] : {end}[dp])"
    return query

def _probe_sources(service, plan: "MetadataSearchPlan") -> "ProbeResult":
    """Ask every source, and come back with what answered.

    Fetch first, write once: holding the write transaction across the
    network calls would block every other writer for the whole search, and
    a network error mid-loop would roll back the sources that had already
    answered.
    """
    fetched: list[tuple[str, str, list[Any], int, int, bool]] = []
    failures: list[dict[str, str]] = []
    stopped_at = None
    for source in plan.sources:
        # Between sources, because a source's fetch is one HTTP
        # conversation: interrupting it mid-page would leave a partial
        # result nobody could account for.
        if (service.execution_control() or {}).get("state") in {"stop_requested", "pause_requested",
                                                             "stopped", "paused"}:
            stopped_at = source
            break
        adapter = service.adapters.get(source)
        if adapter is None:
            raise ValueError(f"unsupported search source: {source}")
        search_query = service._search_query_for(plan, source)
        page: int | None = 1
        pages = 0
        total = 0
        records = []
        capped = False
        try:
            while page and pages < plan.max_pages:
                result = adapter.search(search_query, page=page, page_size=plan.page_size)
                records.extend(result.records)
                total = result.total_available or total
                pages += 1
                page = result.next_page
                # The same ceiling the orchestrator's search tool honours. The
                # cap has to hold on every route into the review, or setting it
                # in the protocol means nothing: this is the route the workspace
                # uses, and it was the one that ignored it.
                if plan.record_cap and len(records) >= plan.record_cap:
                    records = records[:plan.record_cap]
                    capped = True
                    break
        except Exception as exc:
            # One unreachable database must not discard the databases that worked,
            # and must never look like a source that returned nothing.
            failures.append({"source": source, "error": str(exc)})
            continue
        # Capped counts as truncated: more was available than was imported,
        # which is the thing a reader of the search record needs to know.
        truncated = bool(page) or capped
        filtered = [record for record in records
                    if not outside(record.publication_date, plan.date_from, plan.date_to)]
        # Fetch first, write once: holding the write transaction across
        # the network calls would block every other writer for the whole
        # search, and a network error mid-loop would roll back the
        # sources that had already answered.
        fetched.append((source, search_query, filtered, total, pages, truncated))
    return ProbeResult(fetched=fetched, failures=failures, stopped_at=stopped_at)

def _absorb_search(service, plan: "MetadataSearchPlan", probe: "ProbeResult", repository: Any,
                   run_id: str, before: Any, payload: dict[str, Any]) -> dict[str, Any]:
    """Write what was fetched, in one transaction, and account for it.

    One batch per database, because PRISMA reports each database
    separately and a source searched again next year has to be able to
    say so without disturbing the others. A source that errored gets a
    failed batch: an unreachable database is part of the account of the
    search, not an absence from it.
    """
    retrieved, new = 0, 0
    entries: list[dict[str, Any]] = []
    failures, fetched = probe.failures, probe.fetched
    # The request itself is recorded on the event, minus any uploaded
    # content: provenance has to be able to say what was asked for, not
    # only what came back.
    with service.store.transaction():
        # One batch per database: PRISMA reports each database separately,
        # and a source that is searched again next year has to be able to
        # say so without disturbing the others.
        for source, search_query, filtered, total, pages, truncated in fetched:
            batch_id = repository.open_batch(
                kind="systematic", method="api", source=source, query=search_query, run_id=run_id,
                date_from=plan.date_from, date_to=plan.date_to, note=plan.note,
                updates_batch=service._previous_batch_for(repository, source),
                config=service._search_config(payload, pages, truncated))
            counts = repository.ingest(filtered, search_query, batch_id=batch_id)
            repository.close_batch(batch_id, retrieved=counts["retrieved"])
            retrieved += len(filtered)
            new += counts["new_records"]
            entries.append({"source": source, "query": search_query, "retrieved": len(filtered),
                            "new_records": counts["new_records"], "total_available": total,
                            "pages": pages, "truncated": truncated, "searched_at": utc_now(),
                            "method": "api", "batch_id": batch_id, "run_id": run_id,
                            "known_records": counts["known_records"]})
        for failure in failures:
            # A search that errored is part of the account of the search.
            failed = repository.open_batch(kind="systematic", method="api", source=failure["source"],
                                           query=str(failure.get("query") or plan.supplied or ""), run_id=run_id)
            repository.close_batch(failed, status="failed", error=failure.get("error"))
        update = service._apply_ingest(repository, [e["source"] for e in entries], entries,
                                    plan.supplied or entries[-1]["query"],
                                    {"from": plan.date_from, "to": plan.date_to})
        batch_ids = [e["batch_id"] for e in entries]
        summary = service._search_batch_summary(repository, batch_ids, before)
        update.update(service._absorb_new_records(service._state(), summary, batch_ids, plan.update))
        service._gate_closed(update)
        service.store.record_event(
            service.review_id, event_id=service._event_id("metadata-search"),
            action="metadata_search", agent="human", tool="scholarly_search",
            input={**{k: v for k, v in payload.items() if k != "content"}, "run_id": run_id,
                   "plan.update": plan.update},
            output={"state_update": update, "retrieved": retrieved, "new_records": new,
                    "per_source": entries, "failures": failures, "summary": summary,
                    "batch_ids": batch_ids},
            state_update=update,
            source_references=[f"database://{e['source']}" for e in entries],
        )
    return {"retrieved": retrieved, "new_records": new,
            "sources": [e["source"] for e in entries], "per_source": entries,
            "failures": failures, "truncated": any(e["truncated"] for e in entries),
            "run_id": run_id, "batch_ids": batch_ids, "summary": summary,
            "stopped_before": probe.stopped_at}


