"""The PRISMA flow: how many records, at each step, and on whose decision.

Derived from the authoritative decisions rather than from counters kept
as the review went along -- a counter incremented per call double-counts
the moment a phase is run twice, and the flow is the number a paper
reports."""
from __future__ import annotations

from typing import Any

from kherad.domain.derivations.records import _live_phase_items, final_decision
from kherad.domain.state.document import ReviewState
from kherad.domain.state.keys import Phase, StateKey

PRISMA_COUNT_KEYS = (
    "records_identified", "unique_records", "duplicate_occurrences",
    # How records were identified, which PRISMA 2020 reports separately from how
    # many. identified_by_source is a mapping rather than a count and is excluded
    # from the numeric-key contract below for that reason.
    "identified_from_databases", "identified_from_hand_search",
    "unique_from_databases", "unique_from_hand_search",
    "records_screened", "title_abstract_excluded", "records_requiring_full_text",
    "reports_not_retrieved", "reports_assessed", "reports_excluded",
    "reports_included", "reports_awaiting_classification", "studies_included",
    # Not yet decided: records no one has screened and reports retrieved but not yet
    # assessed. Zero once each phase is finished; mid-review they are what closes the flow.
    "records_awaiting_screening", "reports_awaiting_assessment",
    "other_records_screened", "other_title_abstract_excluded", "other_reports_sought",
    "other_reports_not_retrieved", "other_reports_assessed", "other_reports_excluded", "other_reports_included",
    "other_reports_awaiting_classification",
)

_DERIVED_FROM = {
    Phase.SCREENING.collection: ("records_screened", "title_abstract_excluded", "records_requiring_full_text"),
    Phase.ELIGIBILITY.collection: ("reports_not_retrieved", "reports_assessed", "reports_excluded",
                            "reports_included", "reports_awaiting_classification", "studies_included"),
}

def _studies_included(state: dict[str, Any], eligibility_items: list[dict[str, Any]]) -> int:
    """Distinct studies among the included reports.

    PRISMA 2020 counts studies and reports separately, because one study can be
    described by several reports (a trial's primary paper and its secondary
    analyses). Treating every included report as its own study inflates the
    headline number of the review. Where the reviewer has linked reports to a
    study in ``report_study_links`` those links are honoured; a report with no
    link stands as its own study, which is the safe reading when nothing says
    otherwise — and :func:`~kherad.agents.reporting.build_prisma_report` discloses
    that no grouping was recorded.
    """
    links = state.get(StateKey.REPORT_STUDY_LINKS) or {}
    included = [
        report_id
        for report_id, item in (state.get(Phase.ELIGIBILITY.collection) or {}).items()
        if not item.get("withdrawn")
        and final_decision(item, state).get("decision") == "include"
    ]
    return len({links.get(report_id, report_id) for report_id in included})

def derive_prisma_counts(state: dict[str, Any], repository_counts: dict[str, int] | None = None) -> dict[str, Any]:
    """Recompute the PRISMA flow counts from the authoritative human decisions.

    ``state["prisma"]`` is a set of counters advanced by hand in six different
    places (each human decision, a revision, a duplicate resolution, a retrieval
    retry, an ingest, a failed retrieval).  Counters maintained that way drift,
    and a drifted counter is indistinguishable from a correct one.  The decisions
    themselves are the record of what happened, so the flow is derived from them
    and the stored counters are reduced to a claim that
    :func:`~kherad.agents.reporting.reconcile_prisma` checks.

    Identification counts have no decision to derive from and are read from the
    stored counters, then the search repository.
    """
    stored = dict(state.get(StateKey.PRISMA, {}) or {})
    repo = repository_counts or {}
    screening = [final_decision(item, state).get("decision")
                 for item in _live_phase_items(state, Phase.SCREENING.collection)]
    eligibility_items = _live_phase_items(state, Phase.ELIGIBILITY.collection)
    made = [final_decision(item, state) for item in eligibility_items]
    eligibility = [_outcome(m) for m in made]

    identified = stored.get("records_identified", repo.get("occurrences", 0)) or 0
    # A reviewer confirming a duplicate lowers the stored unique count, so it
    # outranks the repository's row count.
    unique = stored.get("unique_records", repo.get("records", 0)) or 0
    counts = {
        "records_identified": identified,
        "unique_records": unique,
        "duplicate_occurrences": stored.get("duplicate_occurrences", max(0, identified - unique)),
        # PRISMA 2020 asks for identification to be broken down by method, not just
        # totalled. These come from the occurrence table, which is the only place
        # that records how a record arrived; anything derived later is guessing.
        "identified_from_databases": repo.get("identified_from_databases",
                                              stored.get("identified_from_databases", identified)),
        "identified_from_hand_search": repo.get("identified_from_hand_search",
                                                stored.get("identified_from_hand_search", 0)),
        "unique_from_databases": repo.get("unique_from_databases", stored.get("unique_from_databases", unique)),
        "unique_from_hand_search": repo.get("unique_from_hand_search", stored.get("unique_from_hand_search", 0)),
        "records_screened": sum(1 for d in screening if d in {"include", "exclude"}),
        "title_abstract_excluded": screening.count("exclude"),
        "records_requiring_full_text": screening.count("include"),
        "reports_not_retrieved": sum(1 for item in eligibility_items if item.get("full_text_available") is False),
        # A report that was never retrieved was not assessed for eligibility, even
        # though it now carries an exclusion. PRISMA sends a sought report down one
        # of two branches — not retrieved, or assessed — and counting an
        # unretrieved report in both made assessed plus not-retrieved exceed the
        # number sought. The exclusion is real; the assessment did not happen.
        # Assessed means read: a report whose eligibility the text did not settle
        # was assessed too, and is counted as awaiting classification below.
        "reports_assessed": sum(
            1 for item, d in zip(eligibility_items, eligibility)
            if d in {"include", "exclude", "awaiting"} and item.get("full_text_available") is not False),
        # Both sides of the eligibility box carry the same filter as the box
        # itself: a report that was never retrieved is accounted for under
        # "reports not retrieved", and counting its exclusion here as well made
        # excluded exceed assessed.
        "reports_excluded": sum(
            1 for item, d in zip(eligibility_items, eligibility)
            if d == "exclude" and item.get("full_text_available") is not False),
        "reports_included": sum(
            1 for item, d in zip(eligibility_items, eligibility)
            if d == "include" and item.get("full_text_available") is not False),
        # Read but not settled: eligibility could not be established from the full
        # text. Neither included nor excluded -- Cochrane's "studies awaiting
        # classification" -- and reported apart so the flow still reconciles.
        "reports_awaiting_classification": sum(
            1 for item, d in zip(eligibility_items, eligibility)
            if d == "awaiting" and item.get("full_text_available") is not False),
        "studies_included": _studies_included(state, eligibility_items),
    }
    counts.update(_other_methods_share(state, _other_method_records(state, repo, stored)))
    # With no entries in a phase there is nothing to derive from, so a state
    # built by hand (or by an older version) keeps whatever it stored.
    for collection, keys in _DERIVED_FROM.items():
        if not (state.get(collection) or {}):
            for key in keys:
                counts[key] = stored.get(key, counts[key])
    # A state written before reports and studies were counted separately stores
    # only ``studies_included``, and it meant "included reports". Reading it that
    # way keeps an older review's flow reconciling instead of reporting a fault
    # that is really a change of vocabulary.
    if not (state.get(Phase.ELIGIBILITY.collection) or {}) and "reports_included" not in stored:
        counts["reports_included"] = counts["studies_included"]
    # A flow drawn mid-review would otherwise lose records between its boxes: unique
    # records not yet screened, and reports sought and neither assessed nor recorded as
    # not retrieved. Counted from the boxes they sit between, so each step adds up.
    counts["records_awaiting_screening"] = max(0, counts["unique_records"] - counts["records_screened"])
    counts["reports_awaiting_assessment"] = max(
        0, counts["records_requiring_full_text"] - counts["reports_assessed"] - counts["reports_not_retrieved"])
    return counts

def identification_counts(occurrences: int, records: int,
                          candidates: list[dict[str, Any]] | None) -> dict[str, int]:
    """Identified, unique and duplicates, from what the search found and the title pairs merged since.

    The search repository collapses identifier matches and knows nothing of a
    title pair resolved as one paper, by a reviewer or by the automated rule;
    that copy is a duplicate removed all the same. Every writer of the three
    counters calls this -- ingestion, the deduplication step, a reviewer's
    resolution -- because each used to count its own way: one from the
    repository alone, one by adding and taking one, and the counters said
    whatever the last writer believed.
    """
    merged = min(records, len({c.get("record_key") for c in candidates or [] if c.get("resolved") == "duplicate"}))
    return {"records_identified": occurrences, "unique_records": records - merged,
            "duplicate_occurrences": max(0, occurrences - records) + merged}


def _outcome(made: dict[str, Any]) -> str | None:
    """A reviewer's "uncertain" is a decision still to make; the automated rule's
    is an outcome -- eligibility not established, awaiting classification."""
    return "awaiting" if made.get("decision") == "uncertain" and made.get("awaiting_classification") \
        else made.get("decision")


#: How a record identified by another method is recorded: hand search, citation
#: chasing, or anything else -- a full text the reviewer uploaded among them.
OTHER_METHOD_SOURCES = frozenset({"hand_search", "citation_chasing", "other_method"})


def _other_method_records(state: dict[str, Any], repo: dict[str, Any], stored: dict[str, Any]) -> set[str]:
    """Records every occurrence of which came by another method.

    The search repository knows (it has each occurrence); the report is built from
    the state alone, so ingestion stores the same list with the counters. A
    review ingested before that carries neither, and falls back to how the
    record itself says it arrived.
    """
    listed = repo.get("other_method_records")
    if listed is None:
        listed = stored.get("other_method_records")
    if listed is None:
        listed = [key for key, record in (state.get(StateKey.RECORDS) or {}).items()
                  if (record or {}).get("source") in OTHER_METHOD_SOURCES]
    return set(listed)


def _other_methods_share(state: dict[str, Any], other: set[str]) -> dict[str, int]:
    """Each box's count among records identified only by other methods.

    PRISMA 2020 reports these in their own column, which has no title/abstract
    screening box: the review screened them anyway, so what that screening
    excluded is reported under its own name rather than folded into the
    database column's "records screened". Same filters as the totals, so a
    column never counts what the totals do not.
    """
    def live(collection: str) -> list[tuple[str, dict[str, Any]]]:
        return [(key, item) for key, item in (state.get(collection) or {}).items()
                if key in other and not item.get("withdrawn")]
    screened = [final_decision(item, state).get("decision") for _, item in live(Phase.SCREENING.collection)]
    assessed = [(item, _outcome(final_decision(item, state))) for _, item in live(Phase.ELIGIBILITY.collection)]
    read = [d for item, d in assessed if item.get("full_text_available") is not False]
    return {
        "other_records_screened": sum(1 for d in screened if d in {"include", "exclude"}),
        "other_title_abstract_excluded": screened.count("exclude"),
        "other_reports_sought": screened.count("include"),
        "other_reports_not_retrieved": sum(1 for item, _ in assessed if item.get("full_text_available") is False),
        "other_reports_assessed": sum(1 for d in read if d in {"include", "exclude", "awaiting"}),
        "other_reports_excluded": read.count("exclude"),
        "other_reports_included": read.count("include"),
        "other_reports_awaiting_classification": read.count("awaiting"),
    }

def prisma_counts(state: dict[str, Any], repository_counts: dict[str, int] | None = None) -> dict[str, Any]:
    prisma = derive_prisma_counts(state, repository_counts)
    other = _other_method_records(state, repository_counts or {}, dict(state.get(StateKey.PRISMA, {}) or {}))

    def reasons(collection: str, only_other: bool = False) -> dict[str, int]:
        counted: dict[str, int] = {}
        for key, item in (state.get(collection) or {}).items():
            if item.get("withdrawn") or (only_other and key not in other):
                continue
            made = final_decision(item, state)
            if made.get("decision") == "exclude":
                reason = made.get("standardized_reason") or "unspecified"
                counted[reason] = counted.get(reason, 0) + 1
        return counted
    return {
        "counts": prisma,
        "stored_counts": {k: v for k, v in (state.get(StateKey.PRISMA, {}) or {}).items() if k != "other_method_records"},
        "title_abstract_exclusion_reasons": reasons(Phase.SCREENING.collection),
        "full_text_exclusion_reasons": reasons(Phase.ELIGIBILITY.collection),
        # The same, among records identified by other methods, so each column of
        # the flow diagram lists the reasons for its own exclusions.
        "other_title_abstract_exclusion_reasons": reasons(Phase.SCREENING.collection, True),
        "other_full_text_exclusion_reasons": reasons(Phase.ELIGIBILITY.collection, True),
        "reconciliation_errors": reconcile_prisma(state),
        "search": {
            "sources": state.get(StateKey.SEARCHED_SOURCES, []),
            "dates": state.get("search_dates"),
            "last_query": state.get("last_query"),
        },
    }

def stored_prisma_counters(state: dict[str, Any]) -> dict[str, Any]:
    """The stored PRISMA counters as they must read for this state.

    They used to be advanced by one wherever a decision was written — the
    orchestrator on a person's decision, the eligibility tool on a report it
    could not retrieve — so a phase run twice (a reset, a re-retrieval after
    the reviewer supplied a document) counted twice, and the report refused to
    build over the disagreement. Counting the entries is the only way the
    number is right whatever happened before.
    """
    derived = derive_prisma_counts(state)
    return {key: derived[key] for keys in _DERIVED_FROM.values() for key in keys if key in derived}


def reconcile_prisma(state: dict[str, Any], repository_counts: dict[str, int] | None = None) -> list[str]:
    """Check the PRISMA flow adds up, and that the stored counters agree with it.

    The counts checked here are derived from the authoritative human decisions,
    so the arithmetic always runs — a missing counter used to skip the check
    that was supposed to catch it. The stored counters are then compared against
    the derived ones: they are maintained incrementally in several places, and a
    disagreement means one of those paths has drifted and the reported flow can
    no longer be trusted.
    """
    p = derive_prisma_counts(state, repository_counts)
    stored = state.get(StateKey.PRISMA, {}) or {}
    errors: list[str] = []
    identified, unique = p["records_identified"], p["unique_records"]
    duplicates = p["duplicate_occurrences"]
    if identified != unique + duplicates:
        errors.append("identified records do not equal unique records plus duplicates")
    # The identification breakdown has to add up to the total it breaks down, or
    # the flow diagram reports a route records did not take. Only checked when a
    # breakdown is present: a state built by hand has no occurrence table behind it.
    by_method = p.get("identified_from_databases"), p.get("identified_from_hand_search")
    if all(value is not None for value in by_method):
        if sum(by_method) != identified:
            errors.append("records identified from databases plus hand searching do not equal "
                          "the total identified")
    by_source = (repository_counts or {}).get("occurrences_by_source") or {}
    if by_source and sum(by_source.values()) != identified:
        errors.append("per-source identification counts do not sum to the total identified")
    # A record that was assessed and never decided is counted nowhere: PRISMA
    # counts decisions, so it leaves the flow entirely — present in the review,
    # absent from its own accounting. Silence here is what let 48 of 52 records
    # disappear when a review was switched to unattended mid-screening.
    # ...but only once the phase says it is finished. A record waiting for its
    # reviewer is the normal mid-review state, not an error; a record still waiting
    # after the phase was declared complete is one nobody will ever decide.
    document = ReviewState(state)
    for collection, label, done in ((Phase.SCREENING.collection, "screened", StateKey.SCREENING_COMPLETE),
                                    (Phase.ELIGIBILITY.collection, "assessed", StateKey.FULLTEXT_COMPLETE)):
        if not state.get(done):
            continue
        stranded = [key for key, entry in document.entries(Phase.by_collection(collection)).items()
                    if not entry.withdrawn
                    and not (entry.human_final_decision or entry.automated_final_decision)]
        if stranded:
            errors.append(f"{len(stranded)} {label} record(s) carry no decision of any kind although "
                          f"the phase is marked complete, so they are counted nowhere in the flow: "
                          f"{', '.join(sorted(stranded)[:5])}"
                          f"{'…' if len(stranded) > 5 else ''}")
    screened = p["records_screened"]
    excluded = p["title_abstract_excluded"]
    requiring = p["records_requiring_full_text"]
    if screened != excluded + requiring:
        errors.append("screened records do not reconcile with exclusions and full-text reports")
    assessed = p["reports_assessed"]
    included = p["reports_included"]
    report_excluded = p["reports_excluded"]
    if assessed != included + report_excluded + p.get("reports_awaiting_classification", 0):
        errors.append("assessed reports do not reconcile with included, excluded and awaiting-classification reports")
    # One study can be described by several reports, never the other way round.
    if p["studies_included"] > included:
        errors.append("more studies included than reports of included studies")
    not_retrieved = p["reports_not_retrieved"]
    if requiring and assessed + not_retrieved > requiring:
        errors.append("reports assessed plus not retrieved exceed records sought for retrieval")
    # The other bound. Once full text is signed off, every report sought is either
    # assessed or not retrieved; one in neither has left the flow without a word --
    # which is where a report sat between a reviewer's upload and the run that
    # read it, while this check, bounded on one side only, stayed silent.
    if requiring and state.get(StateKey.FULLTEXT_COMPLETE) and assessed + not_retrieved < requiring:
        errors.append(f"{requiring - assessed - not_retrieved} report(s) sought for retrieval are neither "
                      "assessed nor recorded as not retrieved")
    # A column cannot hold more than the total it is a share of.
    for share, total in (("other_records_screened", "records_screened"), ("other_reports_sought", "records_requiring_full_text"),
                         ("other_reports_not_retrieved", "reports_not_retrieved"), ("other_reports_assessed", "reports_assessed"),
                         ("other_reports_excluded", "reports_excluded"), ("other_reports_included", "reports_included")):
        if p.get(share, 0) > p.get(total, 0):
            errors.append(f"the other-methods share of {total.replace('_', ' ')} exceeds its total")
    if screened > unique and unique:
        errors.append("more records screened than unique records exist")
    for collection, keys in _DERIVED_FROM.items():
        if not (state.get(collection) or {}):
            continue  # nothing to derive from; the stored value is all there is
        for key in keys:
            if key in stored and int(stored[key] or 0) != p[key]:
                errors.append(f"stored {key.replace('_', ' ')} ({stored[key]}) disagrees with the recorded "
                              f"human decisions ({p[key]})")
    return errors
