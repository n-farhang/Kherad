"""The search phase through the orchestrator: records reach the repository and the state."""
import sqlite3
import unittest

from kherad.agents.search.models import BibliographicRecord, SearchPage
from kherad.agents.search.planner import SearchAgent, build_search_plan
from kherad.agents.search.repository import SearchRepository
from kherad.agents.search.tool import ScholarlySearchTool
from kherad.application.orchestrator import Orchestrator
from kherad.domain.contracts import HumanDecision
from kherad.infrastructure.store import ReviewStateStore


class FakeAdapter:
    def __init__(self, source, records):
        self.name = source
        self.records = records
        self.calls = 0

    def search(self, query, *, page=1, page_size=100):
        self.calls += 1
        return SearchPage(self.records, len(self.records), page, page_size)


class FailingAdapter(FakeAdapter):
    def search(self, query, *, page=1, page_size=100):
        self.calls += 1
        if self.calls == 1:
            raise RuntimeError("temporary failure")
        return super().search(query, page=page, page_size=page_size)


class AgenticSearchTests(unittest.TestCase):
    def _system(self):
        state = ReviewStateStore(":memory:")
        state.create("r", 1, {"status": "running", "search_round": 0, "unique_records": 0, "searched_sources": [], "search_sufficient": False, "minimum_unique_records": 3})
        repo = SearchRepository(state.connection)
        records = [BibliographicRecord(f"paper {i}", "mock", doi=f"10.1/{i}") for i in range(3)]
        plan = build_search_plan("AI healthcare", {"concepts": {"ai": ["AI"], "health": ["healthcare"]}}, ["mock_a", "mock_b"])
        adapters = {"mock_a": FailingAdapter("mock_a", records[:1]), "mock_b": FakeAdapter("mock_b", records[1:])}
        tool = ScholarlySearchTool(adapters, repo)
        return state, repo, plan, tool

    def test_search_retries_replans_and_stops_at_human_gate(self):
        state, repo, plan, tool = self._system()
        planner = SearchAgent(plan, minimum_unique_records=3, maximum_rounds=3)
        orchestrator = Orchestrator("r", state, planner, {"scholarly_search": tool}, max_retries=2)
        self.assertEqual(orchestrator.run()["status"], "awaiting_human")  # first call fails then recovers, eventually asks approval
        self.assertEqual(repo.count_records(), 3)
        self.assertEqual(repo.count_occurrences(), 3)
        orchestrator.approve_human(HumanDecision(True, "reviewer", "search approved"))
        self.assertEqual(state.get_state("r")["status"], "completed")
        events = state.events("r")
        self.assertTrue(any(e["action"] == "tool_failed" for e in events))
        self.assertTrue(any(e["action"] == "revise_search" for e in events))
        self.assertEqual(state.reconstruct_state("r"), state.get_state("r"))
        # Each search is its own closed batch under its database's name. A converter
        # review ended with both of its batches "unspecified" and still "running".
        batches = [(row["source"], row["status"], row["retrieved"]) for row in repo._batch_rows()]
        self.assertEqual(sorted(batches), [("mock_a", "completed", 1), ("mock_b", "completed", 2)])

    def test_identifier_normalization_preserves_occurrences(self):
        connection = sqlite3.connect(":memory:")
        repo = SearchRepository(connection)
        record = BibliographicRecord("same", "pubmed", doi="https://doi.org/10.1/x")
        duplicate = BibliographicRecord("same", "crossref", doi="10.1/x")
        repo.ingest([record], "q1")
        repo.ingest([duplicate], "q2")
        self.assertEqual(repo.count_records(), 1)
        self.assertEqual(repo.count_occurrences(), 2)


if __name__ == "__main__":
    unittest.main()
