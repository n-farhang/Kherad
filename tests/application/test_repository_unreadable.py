"""A review whose search tables cannot be read still opens; nothing else is hidden.

The record page and the overview read the search repository for occurrences,
search batches and counts. Where its tables are missing they show none rather
than failing. They used to catch every exception to do it, so a bug in the
repository read as a review that had never been searched.
"""
from __future__ import annotations

import unittest
from unittest import mock

from kherad.application.service import HumanReviewService
from kherad.infrastructure.store import ReviewStateStore

SEARCH_TABLES = ("bibliographic_records", "database_occurrences", "search_batches")


def _service() -> HumanReviewService:
    store = ReviewStateStore(":memory:")
    store.create("rv", 1, {"status": "running", "records": {"r1": {"title": "One"}}})
    return HumanReviewService(store, "rv", "reviewer")


class MissingTablesReadAsEmpty(unittest.TestCase):
    def setUp(self) -> None:
        self.service = _service()
        self.service._repository()  # built once, as the overview builds it
        for table in SEARCH_TABLES:
            self.service.store.connection.execute(f"DROP TABLE {table}")

    def test_the_record_page_shows_no_occurrences_or_searches(self) -> None:
        with self.assertLogs("kherad.application.service", level="WARNING") as logs:
            detail = self.service.record_detail("r1")
        self.assertEqual(detail["occurrences"], [])
        self.assertEqual(detail["searches"], [])
        # One warning from each read, the occurrences and the searches.
        self.assertEqual(sorted(record.name for record in logs.records),
                         ["kherad.application.service.ingest", "kherad.application.service.views"])

    def test_the_counts_are_empty(self) -> None:
        with self.assertLogs("kherad.application.service.base", level="WARNING"):
            self.assertEqual(self.service._repository_counts(), {})


class OtherFailuresAreNotHidden(unittest.TestCase):
    def setUp(self) -> None:
        self.service = _service()
        broken = mock.Mock(side_effect=AttributeError("a bug, not a missing table"))
        patcher = mock.patch.object(self.service, "_repository", broken)
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_the_record_page_raises(self) -> None:
        # The searches are read separately; stub them so only the occurrences read is tested.
        with mock.patch.object(self.service, "_searches_for", return_value=[]), \
                self.assertRaises(AttributeError):
            self.service.record_detail("r1")

    def test_the_searches_read_raises(self) -> None:
        with self.assertRaises(AttributeError):
            self.service._searches_for("r1")

    def test_the_counts_raise(self) -> None:
        with self.assertRaises(AttributeError):
            self.service._repository_counts()


if __name__ == "__main__":
    unittest.main()
