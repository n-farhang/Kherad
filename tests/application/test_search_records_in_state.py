"""The study set must reach the state, not only the repository.

The orchestrator's search tool ingested into the repository and never wrote
state["records"]; only the workspace's import path did. Deduplication and
screening read state["records"], so an automated review searched, found its
corpus, and then screened nothing — PRISMA reported N identified and 0 screened.
"""
import unittest

from kherad.agents.screening.models import ScreeningDecision
from kherad.agents.screening.planner import ScreeningAgent
from kherad.agents.screening.tool import ScreeningTool
from kherad.agents.search.models import BibliographicRecord, SearchPage
from kherad.agents.search.planner import SearchAgent, build_search_plan
from kherad.agents.search.repository import SearchRepository
from kherad.agents.search.tool import ScholarlySearchTool
from kherad.application.composition import build_production_orchestrator
from kherad.domain.contracts import Action, HumanDecision
from kherad.infrastructure.store import ReviewStateStore


class Adapter:
    def __init__(self, name, records): self.name, self.records = name, records
    def search(self, query, *, page=1, page_size=100):
        return SearchPage(self.records, len(self.records), page, page_size, None)


def screener(record, state):
    return ScreeningDecision(record["record_key"], "include", ["I1"], record.get("abstract") or "x",
                             "r", "low", "screening_agent", "m")


class SearchWritesRecords(unittest.TestCase):
    def setUp(self):
        self.store = ReviewStateStore(":memory:")
        self.store.create("r", 1, {"status": "running", "criteria_approved": True, "records": {},
                                   "screening": {}, "inclusion_criteria": ["a"], "exclusion_criteria": [],
                                   "review_config": {"execution_policy": {"mode": "automated"}}})
        self.repo = SearchRepository(self.store.connection)
        self.records = [BibliographicRecord(f"paper {i}", "mock_a", doi=f"10.1/{i}", abstract="adults") for i in range(3)]
        self.tool = ScholarlySearchTool({"mock_a": Adapter("mock_a", self.records)}, self.repo)

    def test_the_search_tool_puts_the_records_in_state(self):
        obs = self.tool.execute(self.store.get_state("r"),
                                Action("search", "scholarly_search", {"source": "mock_a", "query": "q"}))
        update = obs.result["state_update"]
        self.assertEqual(set(update["records"]), {f"10.1/{i}" for i in range(3)})
        self.assertEqual(update["prisma"]["records_identified"], 3)
        self.assertEqual(update["prisma"]["identified_from_databases"], 3)

    def test_screening_then_has_something_to_screen(self):
        """End to end through the real composition: search → dedup → screening."""
        plan = build_search_plan("q", {"concepts": {"a": ["adults"]}}, ["mock_a"])
        delegates = {"search": SearchAgent(plan, minimum_unique_records=1, maximum_rounds=2),
                     "screening": ScreeningAgent(None, human_required=False)}
        tools = {"scholarly_search": self.tool,
                 "title_abstract_screening": ScreeningTool([screener] * 3, human_required=False)}
        runner = build_production_orchestrator("r", self.store, delegates, tools, max_steps=50)
        state = runner.run()                       # searches, then asks to confirm the search
        self.assertEqual(state.get("pending_gate"), "search_complete")
        runner.approve_human(HumanDecision(True, "reviewer", "ok"))
        state = runner.run()                       # dedup, then screening
        self.assertEqual(len(state["records"]), 3, "the corpus never reached the state")
        self.assertEqual(len(state["screening"]), 3, "the corpus was in state but was not screened")
        self.assertTrue(state.get("deduplicated"))
