"""The orchestrator after a failure or a restart: retries, blocking, and the checkpoint it comes back to."""
import json
import tempfile
import unittest
from pathlib import Path

from kherad.agents.fulltext import EligibilityDecision, Evidence, FullTextEligibilityTool
from kherad.agents.screening.models import ScreeningDecision
from kherad.agents.screening.tool import ScreeningTool
from kherad.application.orchestrator import Orchestrator
from kherad.domain.audits import state_transition_audit, validate_completion
from kherad.domain.consensus import summarize_votes
from kherad.domain.contracts import Action, HumanDecision, Observation
from kherad.domain.state import merge_state_update
from kherad.infrastructure.store import ReviewStateStore


class OneShotAgent:
    name = "production_review_orchestrator"

    def __init__(self, action):
        self.action = action

    def choose_action(self, state):
        return self.action


class AlwaysFailingTool:
    name = "flaky"

    def execute(self, state, action):
        return Observation(False, message="upstream unavailable", retryable=True)


class CrashingTool:
    name = "crash"

    def execute(self, state, action):
        raise ValueError("malformed model output")


class RecoveryTests(unittest.TestCase):
    def test_retries_are_bounded_for_tools_without_action_name(self):
        store = ReviewStateStore(":memory:")
        store.create("r", 1, {"status": "running"})
        # The action input deliberately has no ``action_name``: retries used to be unbounded.
        agent = OneShotAgent(Action("assess_risk_of_bias", "flaky", {"report_id": "x"}))
        runner = Orchestrator("r", store, agent, {"flaky": AlwaysFailingTool()}, max_retries=2, max_steps=50)
        state = runner.run()
        self.assertEqual(state["status"], "blocked")
        self.assertEqual(state["retry_counts"]["assess_risk_of_bias"], 3)
        failures = [e for e in store.events("r") if e["action"] == "tool_failed"]
        self.assertEqual(len(failures), 3)

    def test_a_success_after_a_retried_failure_clears_the_error(self):
        """A review that recovered must not keep reporting what it recovered from."""
        class FailsOnce:
            name = "flaky"; calls = 0

            def execute(self, state, action):
                self.calls += 1
                if self.calls == 1:
                    return Observation(False, message="connection error", retryable=True)
                return Observation(True, result={"state_update": {"search_sufficient": True}})

        class TwoActions:
            name = "production_review_orchestrator"

            def choose_action(self, state):
                return Action("search", "flaky", {}) if not state.get("search_sufficient") else Action("done", requires_human=True, input={"gate": "done"})
        store = ReviewStateStore(":memory:")
        store.create("f", 1, {"status": "running"})
        runner = Orchestrator("f", store, TwoActions(), {"flaky": FailsOnce()}, max_retries=2, max_steps=10)
        state = runner.run()
        self.assertTrue(state["search_sufficient"])
        self.assertIsNone(state.get("last_error"))
        self.assertIsNone(state.get("retry_counts"))
        self.assertEqual([e["action"] for e in store.events("f") if e["action"] in {"tool_failed", "search"}], ["tool_failed", "search"])

    def test_a_success_resets_the_retry_count(self):
        """Failures separated by successes are separate faults, each within the bound."""
        class FailsEveryOtherCall:
            name = "flaky"; calls = 0

            def execute(self, state, action):
                self.calls += 1
                if self.calls % 2:
                    return Observation(False, message="timed out", retryable=True)
                return Observation(True, result={"state_update": {"done": int(state.get("done") or 0) + 1}})

        class ThreeRecords:
            name = "production_review_orchestrator"

            def choose_action(self, state):
                if int(state.get("done") or 0) < 3:
                    return Action("retrieve", "flaky", {})
                return Action("done", requires_human=True, input={"gate": "done"})
        store = ReviewStateStore(":memory:")
        store.create("s", 1, {"status": "running"})
        runner = Orchestrator("s", store, ThreeRecords(), {"flaky": FailsEveryOtherCall()}, max_retries=1, max_steps=20)
        state = runner.run()
        self.assertEqual(state["done"], 3)
        self.assertNotEqual(state["status"], "blocked")
        self.assertEqual(len([e for e in store.events("s") if e["action"] == "tool_failed"]), 3)

    def test_a_success_on_another_record_does_not_reset_a_failing_one(self):
        """An agent that comes back to a failing record after each success elsewhere still reaches the bound."""
        class FailsOnB:
            name = "flaky"

            def execute(self, state, action):
                if action.input["report_id"] == "b":
                    return Observation(False, message="timed out", retryable=True)
                return Observation(True, result={"state_update": {"done": int(state.get("done") or 0) + 1}})

        class ComesBackToB:
            name = "production_review_orchestrator"; turn = 0

            def choose_action(self, state):
                self.turn += 1
                return Action("retrieve", "flaky", {"report_id": "b" if self.turn % 2 else f"c{self.turn}"})
        store = ReviewStateStore(":memory:")
        store.create("t", 1, {"status": "running"})
        runner = Orchestrator("t", store, ComesBackToB(), {"flaky": FailsOnB()}, max_retries=1, max_steps=20)
        state = runner.run()
        self.assertEqual(state["status"], "blocked")
        self.assertEqual(len([e for e in store.events("t") if e["action"] == "tool_failed"]), 2)

    def test_crashing_tool_is_recorded_not_propagated(self):
        store = ReviewStateStore(":memory:")
        store.create("c", 1, {"status": "running"})
        runner = Orchestrator("c", store, OneShotAgent(Action("extract", "crash", {})), {"crash": CrashingTool()}, max_retries=0)
        state = runner.run()
        self.assertEqual(state["status"], "blocked")
        self.assertIn("malformed model output", state["last_error"])

    def test_blocked_review_resumes_only_with_human_note_and_resets_retries(self):
        store = ReviewStateStore(":memory:")
        store.create("b", 1, {"status": "running"})
        runner = Orchestrator("b", store, OneShotAgent(Action("search", "flaky", {})), {"flaky": AlwaysFailingTool()}, max_retries=0)
        self.assertEqual(runner.run()["status"], "blocked")
        with self.assertRaises(ValueError):
            runner.resume_from_blocked(HumanDecision(True, "reviewer", ""))
        state = runner.resume_from_blocked(HumanDecision(True, "reviewer", "source restored"))
        self.assertEqual(state["status"], "running")
        self.assertIsNone(state["last_error"])
        self.assertFalse(state["retry_counts"])
        self.assertEqual(runner._failure_count("search"), 0)
        self.assertEqual(state_transition_audit(store.events("b")), [])

    def test_an_answered_record_gate_leaves_the_queue_and_a_phase_gate_stays(self):
        """Every gate event carries the whole queue, so it must not hold one item per record decided."""
        class OneGatePerRecord:
            name = "production_review_orchestrator"

            def choose_action(self, state):
                for key, entry in state["screening"].items():
                    if not entry.get("human_final_decision"):
                        return Action("evidence_human_review", requires_human=True,
                                      input={"target": "screening", "target_id": key, "automated_decision": {}})
                return Action("screening_complete", requires_human=True, input={"gate": "screening"})
        store = ReviewStateStore(":memory:")
        store.create("q", 1, {"status": "running", "prisma": {},
                              "screening": {key: {"human_final_decision": None} for key in "abc"}})
        runner = Orchestrator("q", store, OneGatePerRecord(), {})
        for _ in "abc":
            runner.run()
            runner.approve_human(HumanDecision(True, "reviewer", "", decision="include"))
            self.assertEqual(store.get_state("q")["human_review_queue"], [])
        runner.run()
        runner.approve_human(HumanDecision(True, "reviewer", "checked"))
        state = store.get_state("q")
        self.assertTrue(all(entry["human_final_decision"]["decision"] == "include" for entry in state["screening"].values()))
        self.assertEqual([(i["gate"], i["status"]) for i in state["human_review_queue"]], [("screening_complete", "resolved")])
        asked = [e for e in store.events("q") if e["action"] == "human_review_requested"]
        self.assertEqual(len(asked), 4)
        self.assertTrue(all(len(json.loads(e["output_json"])["state_update"]["human_review_queue"]) == 1 for e in asked))

    def test_rejected_gate_blocks_with_reason(self):
        store = ReviewStateStore(":memory:")
        store.create("g", 1, {"status": "running"})
        runner = Orchestrator("g", store, OneShotAgent(Action("approve_criteria", requires_human=True, input={"gate": "criteria"})), {})
        runner.run()
        runner.approve_human(HumanDecision(False, "reviewer", "criteria too broad"))
        state = store.get_state("g")
        self.assertEqual(state["status"], "blocked")
        self.assertIn("criteria too broad", state["last_error"])
        self.assertEqual(state["human_review_queue"][0]["status"], "rejected")

    def test_uncertain_is_refused_at_full_text_and_one_recorded_before_blocks_completion(self):
        store = ReviewStateStore(":memory:")
        store.create("u", 1, {"status": "running", "fulltext_eligibility": {"r1": {"human_final_decision": None}}, "prisma": {}})
        runner = Orchestrator("u", store, OneShotAgent(Action("evidence_human_review", requires_human=True, input={
            "target": "fulltext_eligibility", "target_id": "r1", "automated_decision": {"report_id": "r1"}})), {})
        runner.run()
        with self.assertRaises(ValueError):
            runner.approve_human(HumanDecision(True, "reviewer", "need author contact", decision="uncertain"))
        self.assertIsNone(store.get_state("u")["fulltext_eligibility"]["r1"]["human_final_decision"])
        # Decisions recorded before the rule -- a reviewer's "uncertain", or the automated
        # "awaiting classification" -- are decisions still to make.
        legacy = {"status": "running", "fulltext_eligibility": {
            "r1": {"human_final_decision": {"decision": "uncertain", "reviewer": "reviewer"}},
            "r2": {"automated_final_decision": {"decision": "uncertain", "automated": True,
                                                "awaiting_classification": True}}},
            "review_config": {"screening_policy": {"human_required": False}}}
        unresolved = validate_completion(legacy, require_status=False).unresolved
        for report in ("r1", "r2"):
            self.assertTrue(any("uncertain" in item and report in item for item in unresolved), (report, unresolved))

    def test_event_ledger_stores_deltas_not_full_collections(self):
        store = ReviewStateStore(":memory:")
        store.create("d", 1, {"status": "running", "screening": {}, "inclusion_criteria": [], "exclusion_criteria": []})
        tool = ScreeningTool([
            lambda r, s: ScreeningDecision(r["record_key"], "include", ["I1"], "human", "ok", "low", "a", "m1"),
            lambda r, s: ScreeningDecision(r["record_key"], "include", ["I1"], "human", "ok", "low", "b", "m2"),
            lambda r, s: ScreeningDecision(r["record_key"], "include", ["I1"], "human", "ok", "low", "c", "m3"),
        ])
        sizes = []
        for index in range(4):
            observation = tool.execute(store.get_state("d"), Action("screen", "t", {"record_key": f"r{index}", "record": {"record_key": f"r{index}", "title": "human study", "abstract": "human"}}))
            store.record_event("d", event_id=f"e{index}", action="screen", output={"state_update": observation.result["state_update"]},
                               state_update=observation.result["state_update"])
            sizes.append(len(store.events("d")[-1]["output_json"]))
        self.assertLess(max(sizes) - min(sizes), 200, "event size must not grow with the number of screened records")
        self.assertEqual(len(store.get_state("d")["screening"]), 4)
        self.assertEqual(store.reconstruct_state("d")["screening"], store.get_state("d")["screening"])

    def test_merge_state_update_replaces_lists_and_merges_dicts(self):
        current = {"prisma": {"a": 1}, "queue": [1], "flag": True}
        merge_state_update(current, {"prisma": {"b": 2}, "queue": [2], "flag": None})
        self.assertEqual(current, {"prisma": {"a": 1, "b": 2}, "queue": [2], "flag": None})


class ConsensusAndGroundingTests(unittest.TestCase):
    def test_tie_is_reported_as_no_consensus_deterministically(self):
        for _ in range(20):
            summary = summarize_votes(["include", "exclude", "uncertain"])
            self.assertEqual(summary["recommendation"], "no consensus")
            self.assertEqual(summary["agreement"], "complete disagreement")
        self.assertEqual(summarize_votes(["exclude", "exclude", "include"])["recommendation"], "exclude")
        self.assertEqual(summarize_votes(["include"] * 3)["unanimous"], True)

    def test_single_evaluator_replicated_is_flagged_and_not_confident(self):
        evaluator = lambda r, s: ScreeningDecision("r", "include", ["I1"], "human", "ok", "low", "a", "m")  # noqa: E731
        observation = ScreeningTool(evaluator).execute({}, Action("s", "t", {"record_key": "r", "record": {"record_key": "r", "title": "human"}}))
        payload = observation.result["decision"]
        self.assertEqual(payload["evaluator_independence"], "replicated_single_evaluator")
        self.assertFalse(payload["automated_consensus"]["independent"])
        self.assertEqual(observation.confidence, 0.5)

    def test_ungrounded_screening_evidence_is_flagged(self):
        evaluators = [
            lambda r, s: ScreeningDecision("r", "exclude", ["E1"], "this text is not in the record", "fabricated", "low", "a", "m1"),
            lambda r, s: ScreeningDecision("r", "include", ["I1"], "human", "ok", "low", "b", "m2"),
            lambda r, s: ScreeningDecision("r", "include", ["I1"], "human", "ok", "low", "c", "m3"),
        ]
        observation = ScreeningTool(evaluators).execute({}, Action("s", "t", {"record_key": "r", "record": {"record_key": "r", "title": "human study"}}))
        first = observation.result["decision"]["agent_decision_a"]
        self.assertFalse(first["verification"]["valid"])
        self.assertEqual(first["uncertainty"], "ungrounded evidence")
        self.assertIn("ungrounded", observation.uncertainty)

    def test_fulltext_ungrounded_evidence_voids_the_vote(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "paper.txt"
            path.write_text("Adults with diabetes were enrolled.", encoding="utf-8")

            def evaluator(document, criteria, report_id, digest):
                return EligibilityDecision(report_id, "exclude", criteria, [Evidence("population", "children", "children only")],
                                           "fabricated", "low", "population_not_eligible", digest)

            observation = FullTextEligibilityTool([evaluator, lambda *a: evaluator(*a), lambda *a: evaluator(*a)]).execute(
                {"retrieval": {"r1": {"artifact_path": str(path)}}}, Action("a", "t", {"report_id": "r1", "criteria": ["population"]}))
            decision = observation.result["decision"]["agent_decision_a"]
            # The "children only" it claimed is not in the paper: an exclusion on an invented
            # quote is void, and a vote that showed nothing keeps the report rather than excluding it.
            self.assertEqual((decision["decision"], decision["exclusion_reason"]), ("include", None))
            self.assertTrue(decision["not_established"])
            self.assertFalse(decision["verification"]["valid"])

    def test_missing_full_text_creates_explicit_entry_requiring_human(self):
        observation = FullTextEligibilityTool(lambda *a: None).execute(
            {"retrieval": {"r1": {"available": False, "artifact_path": None}}, "prisma": {}}, Action("a", "t", {"report_id": "r1"}))
        payload = observation.result["decision"]
        self.assertFalse(payload["full_text_available"])
        self.assertTrue(observation.result["needs_human"])
        self.assertEqual(observation.result["state_update"]["prisma"]["reports_not_retrieved"], 1)


if __name__ == "__main__":
    unittest.main()
