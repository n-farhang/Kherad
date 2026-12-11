"""search_metadata in three parts: settle, ask, write.

It was 144 lines doing all three. The parts are tested separately here
because two of them can be: what to search is a decision about a request and
a protocol, and what the databases answered is a decision about their
replies. Only the third needs a store, and the existing suite covers that
end through the route.
"""
from __future__ import annotations

import unittest

from kherad.agents.search.models import BibliographicRecord, SearchPage
from kherad.application import HumanReviewService
from kherad.infrastructure.store import ReviewStateStore

CONFIG = {
    "search_sources": ["pubmed", "openalex"],
    "research_question": "q",
    "search_strategy": {"database_queries": {"pubmed": "protocol query", "openalex": "other"}},
}


def record(doi: str, date: str | None = None) -> BibliographicRecord:
    return BibliographicRecord("T", "pubmed", ["A"], "J", date, doi=doi)


class Adapter:
    """Answers with as many pages as it is told to."""

    def __init__(self, records, pages: int = 1, total: int | None = None) -> None:
        self.records, self.pages, self.total = records, pages, total
        self.queries: list[str] = []

    def search(self, query: str, *, page: int = 1, page_size: int = 100) -> SearchPage:
        self.queries.append(query)
        return SearchPage(records=list(self.records), total_available=self.total or len(self.records),
                          page=page, page_size=page_size,
                          next_page=page + 1 if page < self.pages else None)


class Unreachable:
    def search(self, query: str, *, page: int = 1, page_size: int = 100) -> SearchPage:
        raise RuntimeError("connection refused")


def service(**adapters) -> HumanReviewService:
    store = ReviewStateStore(":memory:")
    store.create("r", 1, {"status": "running", "records": {}, "prisma": {}, "review_config": CONFIG})
    return HumanReviewService(store, "r", "reviewer", adapters=adapters or {"pubmed": Adapter([])})


class ThePlan(unittest.TestCase):
    def test_a_workspace_with_no_adapters_cannot_search(self) -> None:
        with self.assertRaises(RuntimeError):
            HumanReviewService(ReviewStateStore(":memory:"), "r", "me")._search_plan({})

    def test_the_protocol_supplies_the_sources_when_the_request_does_not(self) -> None:
        self.assertEqual(service()._search_plan({}).sources, ["pubmed", "openalex"])
        self.assertEqual(service()._search_plan({"sources": ["pubmed"]}).sources, ["pubmed"])

    def test_an_empty_source_list_falls_back_to_the_protocol(self) -> None:
        self.assertEqual(service()._search_plan({"sources": []}).sources, ["pubmed", "openalex"])

    def test_a_search_with_no_source_anywhere_is_refused(self) -> None:
        worker = service()
        worker.store.record_event("r", event_id="r:nosrc", action="configure",
                                  state_update={"review_config": {**CONFIG, "search_sources": []}})
        with self.assertRaises(ValueError):
            worker._search_plan({})

    def test_the_page_limits_are_clamped_not_trusted(self) -> None:
        """They arrive on an HTTP request; a million pages is a denial of service."""
        plan = service()._search_plan({"max_pages": 10_000, "page_size": 10_000})
        self.assertEqual((plan.max_pages, plan.page_size), (50, 100))
        self.assertEqual(service()._search_plan({"max_pages": 0}).max_pages, 1)
        # The ceiling, not a sample: a default of five stopped a PubMed search at 500 of 3,141.
        self.assertEqual(service()._search_plan({}).max_pages, 50)
        self.assertEqual(service()._search_plan({"max_pages": None}).max_pages, 50)

    def test_no_note_is_none_rather_than_an_empty_string(self) -> None:
        self.assertIsNone(service()._search_plan({}).note)
        self.assertIsNone(service()._search_plan({"note": ""}).note)
        self.assertEqual(service()._search_plan({"note": "why"}).note, "why")


class TheQueryEachSourceIsAsked(unittest.TestCase):
    def test_a_per_database_query_beats_a_typed_one_beats_the_protocol(self) -> None:
        worker = service()
        plan = worker._search_plan({"query": "typed", "queries": {"pubmed": "specific"}})
        self.assertEqual(worker._search_query_for(plan, "pubmed"), "specific")
        self.assertEqual(worker._search_query_for(plan, "openalex"), "typed")
        bare = worker._search_plan({})
        self.assertEqual(worker._search_query_for(bare, "pubmed"), "protocol query")

    def test_a_source_with_no_query_anywhere_is_refused(self) -> None:
        worker = service()
        with self.assertRaises(ValueError):
            worker._search_query_for(worker._search_plan({}), "scopus")

    def test_pubmed_takes_the_date_range_inside_the_query(self) -> None:
        """Its API has no date parameter; every other adapter is filtered after."""
        worker = service()
        plan = worker._search_plan({"query": "x", "date_from": "2020-01-01", "date_to": "2021-12-31"})
        self.assertEqual(worker._search_query_for(plan, "pubmed"),
                         "(x) AND (2020/01/01[dp] : 2021/12/31[dp])")
        self.assertEqual(worker._search_query_for(plan, "openalex"), "x")

    def test_an_open_ended_range_still_bounds_the_other_end(self) -> None:
        worker = service()
        plan = worker._search_plan({"query": "x", "date_from": "2020-01-01"})
        self.assertIn("2020/01/01[dp] : 3000/12/31[dp]", worker._search_query_for(plan, "pubmed"))


class TheProbe(unittest.TestCase):
    def test_one_unreachable_database_does_not_discard_the_others(self) -> None:
        worker = service(pubmed=Adapter([record("10.1/a")]), openalex=Unreachable())
        probe = worker._probe_sources(worker._search_plan({"query": "x"}))
        self.assertEqual([f[0] for f in probe.fetched], ["pubmed"])
        self.assertEqual(probe.failures[0]["source"], "openalex")
        self.assertIn("connection refused", probe.failures[0]["error"])

    def test_a_failure_is_never_the_same_as_a_source_that_found_nothing(self) -> None:
        worker = service(pubmed=Adapter([]), openalex=Unreachable())
        probe = worker._probe_sources(worker._search_plan({"query": "x"}))
        self.assertEqual([f[0] for f in probe.fetched], ["pubmed"])
        self.assertEqual(len(probe.failures), 1)

    def test_the_record_cap_truncates_and_says_so(self) -> None:
        worker = service(pubmed=Adapter([record(f"10.1/{i}") for i in range(10)], pages=9))
        worker.store.record_event(
            "r", event_id="r:cap", action="configure",
            state_update={"review_config": {**CONFIG, "search_policy": {"max_records_per_source": 4}}})
        probe = worker._probe_sources(worker._search_plan({"query": "x", "sources": ["pubmed"]}))
        _source, _query, records, _total, _pages, truncated = probe.fetched[0]
        self.assertEqual(len(records), 4)
        self.assertTrue(truncated, "more was available than was imported")

    def test_more_pages_than_the_limit_counts_as_truncated(self) -> None:
        worker = service(pubmed=Adapter([record("10.1/a")], pages=99))
        probe = worker._probe_sources(worker._search_plan({"query": "x", "sources": ["pubmed"],
                                                           "max_pages": 2}))
        _source, _query, _records, _total, pages, truncated = probe.fetched[0]
        self.assertEqual(pages, 2)
        self.assertTrue(truncated)

    def test_records_outside_the_date_range_are_dropped(self) -> None:
        worker = service(openalex=Adapter([record("10.1/old", "2001-01-01"),
                                           record("10.1/new", "2022-06-01"),
                                           record("10.1/undated", None)]))
        plan = worker._search_plan({"query": "x", "sources": ["openalex"], "date_from": "2020-01-01"})
        _source, _query, records, _total, _pages, _truncated = worker._probe_sources(plan).fetched[0]
        self.assertEqual(sorted(r.doi for r in records), ["10.1/new", "10.1/undated"])

    def test_pubmed_dates_inside_the_range_are_kept(self) -> None:
        """PubMed writes "2026 Jan 5". Compared as text it sorted before "2026-01-05",
        and a date-limited search imported none of the 656 records it found."""
        worker = service(pubmed=Adapter([record("10.1/a", "2026 Jan 5"), record("10.1/b", "2026 Mar"),
                                         record("10.1/c", "2026"), record("10.1/old", "2025 Dec 31")]))
        plan = worker._search_plan({"query": "x", "sources": ["pubmed"],
                                    "date_from": "2026-01-05", "date_to": "2026-09-04"})
        _source, query, records, _total, _pages, _truncated = worker._probe_sources(plan).fetched[0]
        self.assertEqual(sorted(r.doi for r in records), ["10.1/a", "10.1/b", "10.1/c"])
        self.assertEqual(query, "(x) AND (2026/01/05[dp] : 2026/09/04[dp])")

    def test_a_blank_override_means_the_protocol_query_not_the_word_none(self) -> None:
        worker = service(pubmed=Adapter([]))
        plan = worker._search_plan({"query": None, "sources": ["pubmed"], "date_from": "2026-01-05"})
        _source, query, *_ = worker._probe_sources(plan).fetched[0]
        self.assertEqual(query, "(protocol query) AND (2026/01/05[dp] : 3000/12/31[dp])")

    def test_typographic_quotes_are_refused_not_searched(self) -> None:
        worker = service(pubmed=Adapter([]))
        with self.assertRaisesRegex(ValueError, "typographic quotes"):
            worker._probe_sources(worker._search_plan({"query": "“statistical learning”[Title/Abstract]",
                                                       "sources": ["pubmed"]}))

    def test_a_stop_lands_between_sources_never_mid_page(self) -> None:
        """A source's fetch is one HTTP conversation; a partial one is unaccountable."""
        worker = service(pubmed=Adapter([record("10.1/a")]), openalex=Adapter([record("10.1/b")]))
        worker.store.record_event("r", event_id="r:stop", action="control",
                                  state_update={"execution_control": {"state": "stop_requested"}})
        probe = worker._probe_sources(worker._search_plan({"query": "x"}))
        self.assertEqual(probe.fetched, [])
        self.assertEqual(probe.stopped_at, "pubmed")


if __name__ == "__main__":
    unittest.main()
