"""One transaction per connection, whoever opens it.

The state store and the search repository write through the same connection.
Before the unit of work each managed transactions its own way, and the rule
that kept them from fighting -- never end a transaction you did not open --
was a comment. These are that rule.
"""
from __future__ import annotations

import sqlite3
import tempfile
import unittest
from pathlib import Path

from kherad.agents.search.models import BibliographicRecord
from kherad.agents.search.repository import SearchRepository
from kherad.infrastructure.store import ReviewStateStore, UnitOfWork


def record(doi: str) -> BibliographicRecord:
    return BibliographicRecord("T", "pubmed", ["A"], "J", "2020-01-01", doi=doi)


class OneUnitPerConnection(unittest.TestCase):
    def test_the_repository_joins_the_store_s_transaction(self) -> None:
        store = ReviewStateStore(":memory:")
        repository = SearchRepository(store.connection)
        self.assertIs(repository._unit, store.unit_of_work)

    def test_a_second_connection_gets_its_own(self) -> None:
        first, second = ReviewStateStore(":memory:"), ReviewStateStore(":memory:")
        self.assertIsNot(first.unit_of_work, second.unit_of_work)

    def test_a_closed_connection_does_not_keep_its_unit(self) -> None:
        store = ReviewStateStore(":memory:")
        unit = store.unit_of_work
        store.close()
        self.assertIsNot(UnitOfWork.for_connection(sqlite3.connect(":memory:")), unit)


class ATransactionIsOneUnit(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.store = ReviewStateStore(Path(self.tmp.name) / "review.sqlite3")
        self.store.create("r", 1, {"status": "running"})
        self.repository = SearchRepository(self.store.connection)

    def tearDown(self) -> None:
        self.store.close()
        self.tmp.cleanup()

    def test_a_repository_write_inside_an_outer_transaction_rolls_back_with_it(self) -> None:
        """This is what the outer_transaction flag was protecting."""
        with self.assertRaises(RuntimeError):
            with self.store.transaction():
                self.repository.ingest([record("10.1/a")], "q")
                raise RuntimeError("the caller failed after the repository wrote")
        self.assertEqual(self.repository.count_records(), 0)

    def test_a_repository_write_of_its_own_commits(self) -> None:
        self.repository.ingest([record("10.1/b")], "q")
        self.assertEqual(self.repository.count_records(), 1)

    def test_nesting_does_not_start_a_second_transaction(self) -> None:
        """SQLite refuses one; the depth counter is what stops it being tried."""
        with self.store.transaction():
            self.assertTrue(self.store.in_transaction)
            with self.store.transaction():
                self.repository.ingest([record("10.1/c")], "q")
            self.assertTrue(self.store.in_transaction, "the inner exit must not commit")
        self.assertFalse(self.store.in_transaction)
        self.assertEqual(self.repository.count_records(), 1)

    def test_the_store_and_the_repository_commit_together(self) -> None:
        with self.store.transaction():
            self.repository.ingest([record("10.1/d")], "q")
            self.store.record_event("r", event_id="r:e1", action="search",
                                    state_update={"searched_sources": ["pubmed"]})
        self.assertEqual(self.repository.count_records(), 1)
        self.assertEqual(self.store.get_state("r")["searched_sources"], ["pubmed"])


class ConcurrentRequests(unittest.TestCase):
    """The server answers each request on its own thread and the orchestrator runs
    on another, all on the store's one connection, which the repository shares."""

    def test_the_repository_reads_and_writes_the_shared_connection_under_the_store_lock(self) -> None:
        store = ReviewStateStore(":memory:")
        self.addCleanup(store.close)
        repository = SearchRepository(store.connection)
        real = repository.connection
        unlocked: list[str] = []

        class Guarded:
            def __getattr__(self, name):
                if name == "execute" and not store._lock._is_owned():
                    unlocked.append(name)
                return getattr(real, name)

        repository.connection = Guarded()  # type: ignore[assignment]
        try:
            batch = repository.open_batch(kind="systematic", method="api", source="pubmed", query="q")
            repository.ingest([record("10.1/a"), record("10.1/b")], "q", batch_id=batch)
            repository.close_batch(batch, retrieved=2)
            repository.deterministic_deduplicate()
            repository.next_batch_seq()
            repository.batches()
            repository.batches_for("10.1/a")
            repository.keys_for_batches([batch])
            repository.introduced_by_batch()
            repository.first_batch_of("10.1/a")
            repository.occurrences_for("10.1/a")
            repository.identification_summary()
            repository.count_records()
            repository.count_occurrences()
            records = repository.records()
        finally:
            repository.connection = real
        self.assertEqual(unlocked, [], "a query beside another request's breaks the shared connection")
        self.assertEqual(len(records), 2)


if __name__ == "__main__":
    unittest.main()
