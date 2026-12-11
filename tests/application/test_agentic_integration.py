"""One loop end to end: planner, orchestrator, tools, ledger and the completion audit together."""
import unittest

from kherad.agents.planning import ProductionReviewAgent
from kherad.application.orchestrator import Orchestrator
from kherad.domain.audits import provenance_audit, state_transition_audit, validate_completion
from kherad.domain.contracts import Action, HumanDecision
from kherad.infrastructure.store import ReviewStateStore


class StubAgent:
    def __init__(self, action):
        self.action = action
        self.name = "stub"

    def choose_action(self, state):
        return self.action


class IntegrationTests(unittest.TestCase):
    def test_completion_requires_human_screening(self):
        state = {"status": "completed", "screening": {"r1": {"automated_consensus": {"recommendation": "include"}}}}
        result = validate_completion(state)
        self.assertFalse(result.complete)
        self.assertTrue(any("human decision" in item for item in result.unresolved))

    def test_production_planner_replans_from_observed_state(self):
        search = StubAgent(Action("revise_search", "search"))
        screening = StubAgent(Action("screen_title_abstract", "screen"))
        planner = ProductionReviewAgent({"search": search, "screening": screening})
        self.assertEqual(planner.choose_action({}).name, "approve_criteria")
        state = {"criteria_approved": True, "search_sufficient": False}
        self.assertEqual(planner.choose_action(state).name, "revise_search")
        # A record-count threshold setting `search_sufficient` is not a reviewer's
        # judgement and must not carry the review past the search stage on its own.
        state.update({"search_sufficient": True, "records": {"r1": {}}, "deduplicated": True})
        self.assertEqual(planner.choose_action(state).name, "revise_search")
        state["search_approved"] = True
        self.assertEqual(planner.choose_action(state).name, "screen_title_abstract")

    def test_human_gate_survives_restart_and_rejects_duplicate(self):
        store = ReviewStateStore(":memory:")
        store.create("restart", 1, {"status": "running", "screening": {}})

        class GateAgent:
            name = "production_review_orchestrator"
            uses_phase_human_states = True  # phase states follow the capability, not the name
            def choose_action(self, state):
                return Action("evidence_human_review", requires_human=True, input={
                    "target": "screening", "target_id": "r1",
                    "automated_decision": {"record_key": "r1", "automated_consensus": "3/3 agreement"},
                })

        first = Orchestrator("restart", store, GateAgent(), {})
        self.assertEqual(first.run()["status"], "awaiting_human_screening")
        event_count = len(store.events("restart"))
        restarted = Orchestrator("restart", store, GateAgent(), {})
        self.assertEqual(restarted.run()["status"], "awaiting_human_screening")
        self.assertEqual(len(store.events("restart")), event_count)
        restarted.approve_human(HumanDecision(True, "reviewer", "include", "include"))
        self.assertEqual(store.get_state("restart")["screening"]["r1"]["human_final_decision"]["decision"], "include")
        with self.assertRaises(RuntimeError):
            restarted.approve_human(HumanDecision(True, "reviewer", "duplicate", "include"))

    def test_audits_reject_broken_provenance_and_transitions(self):
        events = [
            {"event_id": "a", "parent_event": None, "output_json": '{"state_update":{"status":"running"}}'},
            {"event_id": "b", "parent_event": "missing", "output_json": '{"state_update":{"status":"completed"}}'},
            {"event_id": "c", "parent_event": "b", "output_json": '{"state_update":{"status":"running"}}'},
        ]
        self.assertTrue(provenance_audit(events, {"synthesis": {"result": {}}}))
        self.assertTrue(state_transition_audit(events))

    def test_all_persisted_human_states_restore_pending_gate(self):
        states = {
            "awaiting_human": "criteria",
            "awaiting_human_screening": "evidence_human_review",
            "awaiting_human_eligibility": "evidence_human_review",
            "awaiting_human_risk_bias": "risk_bias_human_review",
            "awaiting_human_extraction_review": "fulltext_extraction_complete",
            "awaiting_human_synthesis_approval": "synthesis_complete",
        }
        for index, (status, gate) in enumerate(states.items()):
            store = ReviewStateStore(":memory:")
            store.create(f"queue-{index}", 1, {
                "status": status, "pending_gate": gate,
                "human_review_queue": [{"gate": gate, "gate_id": "g",
                                        "input": {"gate_id": "g"}, "status": "open"}],
            })
            agent = StubAgent(Action(gate, requires_human=True, input={"gate_id": "g"}))
            resumed = Orchestrator(f"queue-{index}", store, agent, {})
            self.assertEqual(resumed.run()["status"], status)
            self.assertIsNotNone(resumed.pending_human)


if __name__ == "__main__":
    unittest.main()
