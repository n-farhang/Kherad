"""How a record entered the review, and why PRISMA has to report it separately."""
import sqlite3
import unittest

from kherad.agents.reporting import reconcile_prisma
from kherad.agents.search.models import BibliographicRecord
from kherad.agents.search.repository import SearchRepository
from kherad.domain.derivations import PRISMA_COUNT_KEYS, derive_prisma_counts


def repo_with(*rows):
    repo = SearchRepository(sqlite3.connect(":memory:"))
    for source, query, records in rows:
        repo.ingest([BibliographicRecord(title=t, source=source, doi=d) for t, d in records], query)
    return repo


class IdentificationSummary(unittest.TestCase):
    def test_a_record_found_in_two_databases_counts_under_both(self):
        """That is what PRISMA means by identified-per-database, and it is why
        identified exceeds unique rather than disagreeing with it."""
        repo = repo_with(("pubmed", "q", [("A", "10.1/a"), ("B", "10.1/b")]),
                         ("scopus", "q", [("A", "10.1/a")]))
        s = repo.identification_summary()
        self.assertEqual(s["occurrences_by_source"], {"pubmed": 2, "scopus": 1})
        self.assertEqual(s["identified_from_databases"], 3)
        self.assertEqual(s["unique_from_databases"], 2)
        self.assertEqual(repo.count_records(), 2)

    def test_hand_searching_is_counted_apart_from_databases(self):
        repo = repo_with(("pubmed", "q", [("A", "10.1/a")]),
                         ("hand_search", "reference list of Smith 2024", [("C", "10.1/c")]))
        s = repo.identification_summary()
        self.assertEqual(s["identified_from_databases"], 1)
        self.assertEqual(s["identified_from_hand_search"], 1)
        self.assertEqual(s["hand_search_sources"], ["hand_search"])
        self.assertEqual(s["database_sources"], ["pubmed"])

    def test_a_paper_found_by_hand_and_by_query_is_one_record_from_two_methods(self):
        """The point of deduplicating across methods: the reviewer found it by
        hand, the search also found it, and it is still one study."""
        repo = repo_with(("hand_search", "citation chase", [("A", "10.1/a")]),
                         ("pubmed", "q", [("A", "10.1/a")]))
        s = repo.identification_summary()
        self.assertEqual(repo.count_records(), 1)
        self.assertEqual(s["identified_from_databases"], 1)
        self.assertEqual(s["identified_from_hand_search"], 1)
        self.assertEqual(repo.count_occurrences(), 2)


class PrismaBreakdown(unittest.TestCase):
    state = {"records": {}, "screening": {}, "fulltext_eligibility": {}}

    def counts_for(self, repository_counts):
        return derive_prisma_counts(self.state, repository_counts)

    def test_the_breakdown_travels_with_the_flow_counts(self):
        counts = self.counts_for({"occurrences": 4, "records": 3,
                                  "identified_from_databases": 3, "identified_from_hand_search": 1,
                                  "unique_from_databases": 2, "unique_from_hand_search": 1})
        self.assertEqual(counts["identified_from_databases"], 3)
        self.assertEqual(counts["identified_from_hand_search"], 1)

    def test_every_declared_count_is_numeric(self):
        """counts is a contract of numbers; the per-source mapping travels elsewhere."""
        counts = self.counts_for({"occurrences": 1, "records": 1})
        self.assertEqual(set(counts), set(PRISMA_COUNT_KEYS))
        for key, value in counts.items():
            with self.subTest(key):
                self.assertIsInstance(value, int)

    def test_a_breakdown_that_does_not_sum_to_the_total_is_an_error(self):
        """A flow diagram whose routes do not add up to its total is reporting a
        path records did not take."""
        errors = reconcile_prisma(self.state, {"occurrences": 10, "records": 10,
                                               "identified_from_databases": 3,
                                               "identified_from_hand_search": 1})
        self.assertTrue(any("hand searching" in e for e in errors), errors)

    def test_per_source_counts_must_sum_to_the_total(self):
        errors = reconcile_prisma(self.state, {"occurrences": 10, "records": 10,
                                               "identified_from_databases": 10,
                                               "identified_from_hand_search": 0,
                                               "occurrences_by_source": {"pubmed": 4}})
        self.assertTrue(any("per-source" in e for e in errors), errors)

    def test_a_consistent_breakdown_raises_nothing(self):
        errors = reconcile_prisma(self.state, {"occurrences": 4, "records": 4,
                                               "identified_from_databases": 3,
                                               "identified_from_hand_search": 1,
                                               "occurrences_by_source": {"pubmed": 3, "hand_search": 1}})
        self.assertEqual([e for e in errors if "identif" in e], [])
