from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from kherad.application.orchestrator import Orchestrator
from kherad.domain.contracts import Action, Observation
from kherad.domain.state.keys import Gate, StateKey
from kherad.infrastructure.store import ReviewStateStore


@dataclass
class MockSearchTool:
    name: str = "mock_search"
    calls: int = 0

    def execute(self, state: dict[str, Any], action: Action) -> Observation:
        self.calls += 1
        if self.calls == 1:
            return Observation(False, message="temporary source outage")
        if action.input.get("query_version") == 1:
            return Observation(True, result={"state_update": {StateKey.RECORDS: 1, StateKey.SEARCH_SUFFICIENT: False}, "found": 1}, confidence=0.8)
        return Observation(True, result={"state_update": {StateKey.RECORDS: 3, StateKey.SEARCH_SUFFICIENT: True}, "found": 3}, confidence=0.9, source_references=["mock://search/2"])


@dataclass
class MockPlanner:
    name: str = "mock_review_planner"

    def choose_action(self, state: dict[str, Any]) -> Action | None:
        if state.get("status") == "awaiting_human":
            return None
        if not state.get(StateKey.CRITERIA_APPROVED):
            return Action(Gate.APPROVE_CRITERIA, requires_human=True, input={"gate": "criteria"})
        if state.get(StateKey.RECORDS, 0) == 0:
            return Action("search", "mock_search", {"query_version": 1, "action_name": "search"})
        if not state.get(StateKey.SEARCH_SUFFICIENT):
            return Action("revise_search", "mock_search", {"query_version": 2, "action_name": "revise_search"}, rationale="one record is insufficient")
        return Action(Gate.COMPLETE_REVIEW, requires_human=True, input={"gate": "final_approval"})


def run_mock_review(path: str = ":memory:") -> tuple[dict[str, Any], ReviewStateStore]:
    store = ReviewStateStore(path)
    store.create("mock-review", 1, {"status": "running", StateKey.RECORDS: 0, StateKey.CRITERIA_APPROVED: False, StateKey.SEARCH_SUFFICIENT: False})
    orchestrator = Orchestrator("mock-review", store, MockPlanner(), {"mock_search": MockSearchTool()}, max_retries=2)
    orchestrator.run()
    orchestrator.approve_human(type("Decision", (), {"approved": True, "reviewer": "demo", "note": "criteria approved"})())
    orchestrator.run()
    orchestrator.approve_human(type("Decision", (), {"approved": True, "reviewer": "demo", "note": "final approved"})())
    return store.get_state("mock-review"), store
