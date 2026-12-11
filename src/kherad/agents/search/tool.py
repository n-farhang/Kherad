from __future__ import annotations

from typing import Any

from kherad.agents.search.adapters import SearchDatabase, source_status
from kherad.agents.search.repository import SearchRepository
from kherad.domain.contracts import Action, Observation
from kherad.domain.state import utc_now
from kherad.domain.state.document import ReviewState
from kherad.domain.state.keys import StateKey


class ScholarlySearchTool:
    """Execute one planned database query, page through results, and persist occurrences.

    The tool records whether the result set was truncated by the page cap and
    never declares the search *sufficient* on its own: sufficiency is a
    methodological judgement.  A record-count threshold is only used as a
    signal to stop the search agent's automatic rounds, and is labelled as such
    in state so the UI and PRISMA report can disclose it.
    """

    name = "scholarly_search"

    def __init__(self, adapters: dict[str, SearchDatabase], repository: SearchRepository, *,
                 max_pages: int = 20, max_records: int | None = None) -> None:
        #: A ceiling on how many records one source may contribute, for running the
        #: workflow over a corpus small enough to finish. Recorded on the search
        #: entry as a cap rather than left implicit, because a review whose search
        #: was deliberately cut short and one whose database returned that much are
        #: not the same review, and only the first is reproducible from the protocol.
        self.max_records = max_records
        self.adapters = adapters
        self.repository = repository
        self.max_pages = max_pages

    def execute(self, state: dict[str, Any], action: Action) -> Observation:
        source = action.input["source"]
        if source not in self.adapters:
            return Observation(False, message=f"no adapter configured for {source}", retryable=False)
        adapter = self.adapters[source]
        if not getattr(adapter, "ready", True):
            # Not a failure of this review. The database is import-only or its key is
            # absent, so retrying cannot help and blocking would strand a review whose
            # records come from elsewhere. Record why, and let the agent move on.
            reason = getattr(adapter, "reason", None) or source_status(source).get("note") \
                or f"{source} cannot be searched from here"
            unavailable = dict(state.get("search_unavailable") or {})
            unavailable[source] = reason
            return Observation(
                True,
                result={"state_update": {"search_unavailable": unavailable}, "skipped": True,
                        "retrieved": 0, "new_records": 0},
                uncertainty=f"{source} was not searched: {reason}; import its export instead",
                source_references=[f"database://{source}"],
            )
        query = action.input["query"]
        if action.input.get("probe"):
            # Inspect a proposed query before committing to it. Nothing is ingested.
            stamp = utc_now()
            pending = dict(state.get("pending_revision") or {})
            try:
                result = adapter.search(query, page=1, page_size=1)
                probe = {"total_available": result.total_available, "returned": len(result.records),
                         "probed_at": stamp, "error": None}
            except Exception as exc:
                probe = {"total_available": None, "returned": 0, "probed_at": stamp, "error": str(exc)}
            pending["probe"] = probe
            return Observation(True, result={"state_update": {"pending_revision": pending}, "probe": probe},
                               uncertainty=probe["error"], source_references=[f"database://{source}"])
        page: int | None = 1
        total = 0
        pages = 0
        records = []
        capped = False
        while page and pages < self.max_pages:
            try:
                result = adapter.search(query, page=page, page_size=int(action.input.get("page_size", 100)))
            except Exception as exc:
                return Observation(False, message=f"{source} search failed: {exc}", retryable=True)
            records.extend(result.records)
            total = result.total_available or total
            pages += 1
            page = result.next_page
            if self.max_records is not None and len(records) >= self.max_records:
                records = records[:self.max_records]
                capped = True
                break
        truncated = bool(page) or capped  # more was available than we imported
        timestamp = utc_now()
        # The batch is opened here with the database's name and closed with what
        # came back, as a search run from the workspace does: left to ingest it
        # was stored as "unspecified" and "running" for as long as the review lived.
        batch_id = self.repository.open_batch(kind="systematic", method="api", source=source, query=query,
                                              searched_at=timestamp)
        counts = self.repository.ingest(records, query, timestamp, batch_id=batch_id)
        self.repository.close_batch(batch_id, retrieved=counts["retrieved"])
        unique_records = self.repository.count_records()
        sources = sorted(set(state.get(StateKey.SEARCHED_SOURCES, [])) | {source})
        yield_value = counts["new_records"]
        threshold = int(state.get("minimum_unique_records", 3))
        sufficient = unique_records >= threshold
        history = list(state.get(StateKey.SEARCH_HISTORY, []) or [])
        history.append({"source": source, "query": query, "query_version": action.input.get("query_version", 1),
                        "searched_at": timestamp, "retrieved": len(records), "new_records": yield_value,
                        "total_available": total, "pages": pages, "truncated": truncated,
                        "record_cap": self.max_records if capped else None})
        # The records themselves, not only their count. The repository held them
        # and the state did not, so an automated review searched, found its
        # corpus, and then screened nothing — deduplication and screening read
        # state["records"], which only the workspace's import path ever wrote.
        # Folded from the repository so that a second source adds to the set
        # rather than replacing it, and identical across both entry points.
        folded = ReviewState(state).records()
        for key, record in self.repository.records():
            folded[key] = record
        update = {
            StateKey.RECORDS: folded,
            StateKey.PRISMA: {"records_identified": self.repository.count_occurrences(),
                       "unique_records": unique_records,
                       "duplicate_occurrences": max(0, self.repository.count_occurrences() - unique_records),
                       **{k: v for k, v in self.repository.identification_summary().items()
                          if k.startswith(("identified_", "unique_"))}},
            "search_round": int(state.get("search_round", 0)) + 1,
            StateKey.SEARCHED_SOURCES: sources,
            "unique_records": unique_records,
            "last_source": source,
            "last_query": query,
            "last_query_version": action.input.get("query_version", 1),
            "last_yield": yield_value,
            StateKey.SEARCH_SUFFICIENT: sufficient,
            "search_sufficiency_basis": "record_count_threshold" if sufficient else None,
            "search_truncated": bool(state.get("search_truncated")) or truncated,
            "last_search_total_available": total,
            "last_search_pages": pages,
            StateKey.SEARCH_HISTORY: history,
        }
        return Observation(
            True,
            result={"state_update": update, "retrieved": len(records), "new_records": yield_value, "truncated": truncated},
            confidence=1.0,
            uncertainty=f"{source} returned {total} results; only {len(records)} were imported" if truncated else None,
            source_references=[f"database://{source}"],
        )
