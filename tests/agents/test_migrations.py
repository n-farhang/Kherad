"""A migration runs once, and running it again changes nothing.

The workspace constructs a SearchRepository per review per poll, so every
migration is attempted every few seconds for the life of a review. The one
that matters here rebuilds the occurrence table; a second run that dropped it
again would lose the review's search.
"""
from __future__ import annotations

import sqlite3
import tempfile
import unittest
from pathlib import Path

from kherad.agents.search.repository import SearchRepository
from kherad.infrastructure.store import ReviewStateStore
from kherad.infrastructure.store.migrations import MIGRATIONS, current_version, migrate

ROOT = Path(__file__).resolve().parents[2]

def legacy_database(path: Path) -> None:
    """A review from before occurrences were keyed by batch.

    The old occurrence table was keyed ``(record_key, source, query)`` and had
    no ``search_batches``; two searches on one date and a hand-found paper are
    what the migration has to group and keep.
    """
    store = ReviewStateStore(path)
    try:
        store.connection.executescript(
            "CREATE TABLE bibliographic_records (record_key TEXT PRIMARY KEY, record_json TEXT NOT NULL,"
            " created_at TEXT NOT NULL);"
            "CREATE TABLE database_occurrences (record_key TEXT NOT NULL, source TEXT NOT NULL,"
            " query TEXT NOT NULL, searched_at TEXT NOT NULL, rank INTEGER NOT NULL, raw_identifier TEXT,"
            " PRIMARY KEY (record_key, source, query));")
        for key in ("a", "b", "c"):
            store.connection.execute("INSERT INTO bibliographic_records VALUES (?, '{}', '2026-09-01')", (key,))
        store.connection.executemany(
            "INSERT INTO database_occurrences VALUES (?, ?, ?, ?, ?, NULL)",
            [("a", "pubmed", "q1", "2026-09-01", 1), ("b", "pubmed", "q1", "2026-09-01", 2),
             ("b", "openalex", "q1", "2026-09-01", 1), ("c", "hand_search", "", "2026-09-02", 1)])
        store.connection.commit()
    finally:
        store.close()


class TheVersionIsRecorded(unittest.TestCase):
    def test_a_fresh_database_ends_at_the_latest_version(self) -> None:
        store = ReviewStateStore(":memory:")
        SearchRepository(store.connection)
        self.assertEqual(current_version(store.connection), MIGRATIONS[-1][0])

    def test_a_database_that_predates_the_table_reads_as_version_zero(self) -> None:
        connection = sqlite3.connect(":memory:")
        self.assertEqual(current_version(connection), 0)

    def test_the_table_names_what_ran(self) -> None:
        store = ReviewStateStore(":memory:")
        SearchRepository(store.connection)
        rows = store.connection.execute("SELECT version, name FROM schema_version").fetchall()
        self.assertEqual([tuple(r) for r in rows], [(n, name) for n, name, _ in MIGRATIONS])


class RunningItAgainChangesNothing(unittest.TestCase):
    def test_a_second_construction_leaves_the_records_alone(self) -> None:
        store = ReviewStateStore(":memory:")
        first = SearchRepository(store.connection)
        from kherad.agents.search.models import BibliographicRecord
        first.ingest([BibliographicRecord("T", "pubmed", ["A"], "J", "2020-01-01", doi="10.1/a")], "q")
        before = first.count_occurrences()
        for _ in range(3):
            SearchRepository(store.connection)
        self.assertEqual(first.count_occurrences(), before)

    def test_it_is_idempotent_on_a_review_that_predates_it(self) -> None:
        with tempfile.TemporaryDirectory(prefix="kherad-migration-") as tmp:
            copy = Path(tmp) / "review.sqlite3"
            legacy_database(copy)
            store = ReviewStateStore(copy)
            try:
                SearchRepository(store.connection)
                counts = (store.connection.execute("SELECT COUNT(*) FROM database_occurrences").fetchone()[0],
                          store.connection.execute("SELECT COUNT(*) FROM bibliographic_records").fetchone()[0])
                self.assertEqual(counts, (4, 3), "the migration lost the review's occurrences")
                for _ in range(3):
                    migrate(store.connection, SearchRepository.HAND_SEARCH_SOURCES)
                after = (store.connection.execute("SELECT COUNT(*) FROM database_occurrences").fetchone()[0],
                         store.connection.execute("SELECT COUNT(*) FROM bibliographic_records").fetchone()[0])
                self.assertEqual(after, counts)
                self.assertEqual(current_version(store.connection), MIGRATIONS[-1][0])
            finally:
                store.close()

    def test_a_legacy_review_gets_one_batch_per_search_it_recorded(self) -> None:
        """Rows are grouped by (source, query, date): that is all the old schema kept."""
        with tempfile.TemporaryDirectory(prefix="kherad-migration-") as tmp:
            copy = Path(tmp) / "review.sqlite3"
            legacy_database(copy)
            store = ReviewStateStore(copy)
            try:
                SearchRepository(store.connection)
                batches = store.connection.execute(
                    "SELECT source, kind, method, status FROM search_batches ORDER BY seq").fetchall()
                self.assertEqual([tuple(row) for row in batches],
                                 [("openalex", "systematic", "legacy", "completed"),
                                  ("pubmed", "systematic", "legacy", "completed"),
                                  ("hand_search", "manual", "legacy", "completed")])
                keyed = store.connection.execute(
                    "SELECT record_key, batch_id FROM database_occurrences WHERE batch_id = ''").fetchall()
                self.assertEqual(keyed, [], "every occurrence belongs to a batch")
            finally:
                store.close()


if __name__ == "__main__":
    unittest.main()
