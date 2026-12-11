"""The planner adds judgment without becoming a dependency."""
from __future__ import annotations

import json
import unittest

from kherad.agents.planning import LLMReviewPlanner, planner_settings_from_env, validate_verdict
from kherad.domain.contracts import Action
from kherad.infrastructure.llm import LLMSettings, OpenAICompatibleClient

STATE = {
    "review_id": "r", "status": "running", "workflow_version": 1,
    "review_config": {"title": "A review", "research_question": "Does it work?",
                      "search_sources": ["pubmed"]},
    "inclusion_criteria": ["Adults"], "exclusion_criteria": ["Animals"],
    "records": {}, "screening": {}, "fulltext_eligibility": {}, "retrieval": {},
    "extraction": {}, "risk_of_bias": {}, "prisma": {}, "criteria_approved": True,
}

BASELINE = Action("deduplicate_records", "deduplication", {"record_count": 3}, rationale="phase order")
GATE = Action("approve_criteria", requires_human=True, input={"gate": "criteria_approval"})


class FixedBaseline:
    name = "fixed"

    def __init__(self, action):
        self.action = action
        self.calls = 0

    def choose_action(self, state):
        self.calls += 1
        return self.action


def client_returning(*payloads):
    """A client whose transport replays canned model output; no network."""
    replies = list(payloads)

    def transport(messages, settings):
        reply = replies.pop(0) if replies else replies_last
        if isinstance(reply, Exception):
            raise reply
        return reply if isinstance(reply, str) else json.dumps(reply)

    replies_last = payloads[-1] if payloads else "{}"
    return OpenAICompatibleClient(LLMSettings(model="muse-glimmer", max_retries=0), transport=transport)


class VerdictValidationTests(unittest.TestCase):
    def test_a_good_verdict_survives(self):
        verdict = validate_verdict({"decision": "flag", "rationale": "Counts look thin.",
                                    "concern": "Only one database searched."}, "muse-glimmer")
        self.assertTrue(verdict.valid)
        self.assertEqual(verdict.decision, "flag")
        self.assertEqual(verdict.model_version, "muse-glimmer")

    def test_an_unknown_decision_is_refused(self):
        verdict = validate_verdict({"decision": "abort", "rationale": "x"}, None)
        self.assertFalse(verdict.valid)
        self.assertIn("unknown decision", verdict.invalid_reason)

    def test_escalating_without_a_concern_is_refused(self):
        verdict = validate_verdict({"decision": "escalate", "rationale": "Something is off."}, None)
        self.assertFalse(verdict.valid)
        self.assertIn("without a concern", verdict.invalid_reason)

    def test_a_verdict_with_no_rationale_is_refused(self):
        self.assertFalse(validate_verdict({"decision": "proceed", "rationale": "  "}, None).valid)

    def test_a_non_object_is_refused(self):
        self.assertFalse(validate_verdict(["proceed"], None).valid)


class PlannerBehaviourTests(unittest.TestCase):
    def test_proceed_returns_the_baseline_action_annotated(self):
        planner = LLMReviewPlanner(FixedBaseline(BASELINE), client_returning(
            {"decision": "proceed", "rationale": "Deduplication is the right next step.", "concern": None}))
        action = planner.choose_action(STATE)
        self.assertEqual(action.name, BASELINE.name)
        self.assertEqual(action.tool, BASELINE.tool)
        self.assertEqual(action.input["record_count"], 3, "the baseline's own input was lost")
        self.assertEqual(action.input["planner"]["decision"], "proceed")
        self.assertEqual(action.input["planner"]["model_version"], "muse-glimmer")

    def test_flag_still_takes_the_action_but_records_the_concern(self):
        planner = LLMReviewPlanner(FixedBaseline(BASELINE), client_returning(
            {"decision": "flag", "rationale": "Proceeding, but coverage is thin.",
             "concern": "Only one of five databases has been searched."}))
        action = planner.choose_action(STATE)
        self.assertEqual(action.name, BASELINE.name)
        self.assertFalse(action.requires_human)
        self.assertIn("one of five databases", action.input["planner"]["concern"])

    def test_escalate_opens_a_checkpoint_instead_of_acting(self):
        planner = LLMReviewPlanner(FixedBaseline(BASELINE), client_returning(
            {"decision": "escalate", "rationale": "The counts contradict each other.",
             "concern": "records_screened exceeds unique_records."}))
        action = planner.choose_action(STATE)
        self.assertTrue(action.requires_human)
        self.assertEqual(action.name, "planner_escalation")
        self.assertEqual(action.input["deferred_action"], "deduplicate_records")
        self.assertIsNone(action.tool, "an escalation must not also run the tool")

    def test_it_cannot_argue_with_a_human_gate(self):
        baseline = FixedBaseline(GATE)
        client = client_returning({"decision": "proceed", "rationale": "fine"})
        planner = LLMReviewPlanner(baseline, client)
        action = planner.choose_action(STATE)
        self.assertEqual(action, GATE, "the model altered a human checkpoint")
        self.assertNotIn("planner", action.input)

    def test_it_cannot_invent_an_action(self):
        planner = LLMReviewPlanner(FixedBaseline(BASELINE), client_returning(
            {"decision": "proceed", "rationale": "ok", "action": "skip_to_synthesis", "tool": "synthesis"}))
        action = planner.choose_action(STATE)
        self.assertEqual(action.name, "deduplicate_records")
        self.assertEqual(action.tool, "deduplication")


class DegradationTests(unittest.TestCase):
    def test_without_a_client_the_baseline_passes_through_untouched(self):
        planner = LLMReviewPlanner(FixedBaseline(BASELINE))
        self.assertEqual(planner.choose_action(STATE), BASELINE)
        self.assertIsNone(planner.model_version)

    def test_a_transport_failure_falls_back_to_the_baseline(self):
        planner = LLMReviewPlanner(FixedBaseline(BASELINE), client_returning(RuntimeError("connection refused")))
        action = planner.choose_action(STATE)
        self.assertEqual(action.name, BASELINE.name)
        self.assertNotIn("planner", action.input)

    def test_malformed_output_falls_back_rather_than_guessing(self):
        planner = LLMReviewPlanner(FixedBaseline(BASELINE), client_returning("not json at all"))
        self.assertEqual(planner.choose_action(STATE).name, BASELINE.name)

    def test_repeated_failures_take_the_model_out_of_the_loop(self):
        baseline = FixedBaseline(BASELINE)
        planner = LLMReviewPlanner(baseline, client_returning(*[RuntimeError("down")] * 6),
                                   max_consecutive_failures=3)
        for _ in range(3):
            planner.choose_action(STATE)
        self.assertTrue(planner.degraded)
        before = baseline.calls
        planner.choose_action(STATE)
        self.assertEqual(baseline.calls, before + 1, "the review stopped advancing once the model was disabled")

    def test_one_good_answer_clears_the_failure_streak(self):
        planner = LLMReviewPlanner(FixedBaseline(BASELINE), client_returning(
            RuntimeError("blip"), {"decision": "proceed", "rationale": "fine now."}))
        planner.choose_action(STATE)
        planner.choose_action(STATE)
        self.assertFalse(planner.degraded)


class SettingsTests(unittest.TestCase):
    def test_no_model_configured_means_no_planner(self):
        import os
        saved = os.environ.pop("KHERAD_PLANNER_MODEL", None)
        try:
            self.assertIsNone(planner_settings_from_env())
        finally:
            if saved is not None:
                os.environ["KHERAD_PLANNER_MODEL"] = saved

    def test_it_samples_stochastically_by_default(self):
        import os
        os.environ["KHERAD_PLANNER_MODEL"] = "muse-glimmer"
        os.environ["KHERAD_PLANNER_TOP_P"] = "0.95"
        try:
            settings = planner_settings_from_env()
            self.assertEqual(settings.temperature, 1.0, "greedy decoding degrades a reasoning model")
            self.assertEqual(settings.extra["top_p"], 0.95)
        finally:
            os.environ.pop("KHERAD_PLANNER_MODEL", None)
            os.environ.pop("KHERAD_PLANNER_TOP_P", None)


if __name__ == "__main__":
    unittest.main()


class EscalationReachesTheReviewerTests(unittest.TestCase):
    """An escalation the reviewer cannot read is worse than no escalation."""

    def setUp(self):
        from kherad.domain.derivations import pending_actions
        self.pending_actions = pending_actions
        self.state = dict(STATE, pending_gate="planner_escalation", human_review_queue=[{
            "gate": "planner_escalation", "gate_id": "g1", "status": "open",
            "input": {"gate": "planner_escalation", "deferred_action": "screen_title_abstract",
                      "concern": "records_screened exceeds unique_records.",
                      "planner": {"decision": "escalate", "rationale": "The counts contradict each other.",
                                  "concern": "records_screened exceeds unique_records.",
                                  "model_version": "muse-glimmer"}},
        }])

    def test_the_concern_reaches_the_queue_entry(self):
        action = self.pending_actions(self.state)[0]
        self.assertEqual(action["kind"], "planner_escalation")
        self.assertIn("exceeds unique_records", action["concern"])
        self.assertEqual(action["deferred_action"], "screen_title_abstract")
        self.assertEqual(action["model_version"], "muse-glimmer")
        self.assertIn("contradict", action["rationale"])

    def test_it_is_filed_under_the_stage_of_the_action_it_held_back(self):
        self.assertEqual(self.pending_actions(self.state)[0]["stage"], "screening")

    def test_it_has_a_title_rather_than_a_slug(self):
        self.assertIn("supervising model", self.pending_actions(self.state)[0]["title"])

    def test_the_gate_carries_a_summary_to_the_reviewer(self):
        from kherad.application import APPROVAL_GATES
        self.assertIn("planner_escalation", APPROVAL_GATES,
                      "without this the reviewer's card renders with no body")



class WrappingChangesNothingButJudgmentTests(unittest.TestCase):
    """Wrapping the production planner must not quietly alter the workflow around it."""

    def test_the_wrapper_keeps_the_phase_specific_human_states(self):
        from kherad.agents.planning import ProductionReviewAgent
        from kherad.application.orchestrator import Orchestrator
        from kherad.infrastructure.store import ReviewStateStore

        store = ReviewStateStore(":memory:")
        store.create("w", 1, {"status": "running", "screening": {}})
        baseline = ProductionReviewAgent({})
        wrapped = LLMReviewPlanner(baseline)
        orchestrator = Orchestrator("w", store, wrapped, {})
        self.assertEqual(orchestrator._human_state("evidence_human_review", "screening"),
                         "awaiting_human_screening",
                         "wrapping the planner downgraded the workflow's human states")
        store.close()

    def test_unknown_attributes_reach_the_wrapped_planner(self):
        from kherad.agents.planning import ProductionReviewAgent
        wrapped = LLMReviewPlanner(ProductionReviewAgent({"search": None}))
        self.assertTrue(wrapped.uses_phase_human_states)
        self.assertEqual(wrapped.delegates, {"search": None})

    def test_approving_the_search_does_not_close_a_wrapped_review(self):
        from kherad.agents.planning import ProductionReviewAgent
        from kherad.application.orchestrator import Orchestrator
        from kherad.domain.contracts import HumanDecision
        from kherad.infrastructure.store import ReviewStateStore

        store = ReviewStateStore(":memory:")
        store.create("s", 1, {"status": "running", "criteria_approved": True})
        wrapped = LLMReviewPlanner(ProductionReviewAgent({}), client_returning({"decision": "proceed"}))
        orchestrator = Orchestrator("s", store, wrapped, {})
        self.assertTrue(orchestrator.run()["status"].startswith("awaiting_human"))
        orchestrator.approve_human(HumanDecision(True, "reviewer", "search approved"))
        state = store.get_state("s")
        self.assertTrue(state.get("search_approved"))
        self.assertNotEqual(state["status"], "completed", "a phase gate closed the whole review")
        self.assertFalse(state.get("final_approval"))
        store.close()

    def test_completing_a_wrapped_review_still_runs_the_completion_audit(self):
        from kherad.agents.planning import ProductionReviewAgent
        from kherad.application.orchestrator import Orchestrator
        from kherad.domain.contracts import HumanDecision
        from kherad.infrastructure.store import ReviewStateStore

        store = ReviewStateStore(":memory:")
        store.create("c", 1, {"status": "awaiting_human", "pending_gate": "complete_review"})
        orchestrator = Orchestrator("c", store, LLMReviewPlanner(ProductionReviewAgent({})), {})
        orchestrator.pending_human = Action("complete_review", requires_human=True,
                                            input={"gate": "complete_review"})
        with self.assertRaises(RuntimeError) as caught:
            orchestrator.approve_human(HumanDecision(True, "reviewer", "done"))
        self.assertIn("completion blocked", str(caught.exception))
        self.assertNotEqual(store.get_state("c")["status"], "completed")
        store.close()


class AnApprovedEscalationIsNotAskedAgainTests(unittest.TestCase):
    """Approving an escalation means "I have seen this; proceed". It used to change nothing.

    On a stored review the planner's concern was the search, which does not
    change as the review moves on: approving it before deduplication was
    followed by the same concern before screening, and screening is one step
    per record. An approval now covers the evidence base as it stands; later
    escalations on it are kept as flags and the review proceeds.
    """

    def setUp(self):
        from kherad.application.orchestrator import Orchestrator
        from kherad.domain.contracts import Observation
        from kherad.infrastructure.store import ReviewStateStore

        class Step:
            calls: list = []

            def __init__(self, name):
                self.name = name

            def execute(self, state, action):
                Step.calls.append(action.name)
                return Observation(True, result={"state_update": {"status": "awaiting_human"}})

        Step.calls = []
        self.calls = Step.calls
        self.store = ReviewStateStore(":memory:")
        self.store.create("e", 1, {"status": "running", "records": {"r1": {}, "r2": {}, "r3": {}}})
        self.baseline = FixedBaseline(BASELINE)
        self.asked = []
        def transport(messages, settings):
            self.asked.append(messages)
            return json.dumps({"decision": "escalate", "rationale": "The search looks incomplete.",
                               "concern": "a source returned more results than were imported"})
        self.planner = LLMReviewPlanner(self.baseline, OpenAICompatibleClient(
            LLMSettings(model="muse-glimmer", max_retries=0), transport=transport))
        self.orchestrator = Orchestrator("e", self.store, self.planner,
                                         {"deduplication": Step("deduplication"), "screening": Step("screening")})

    def tearDown(self):
        self.store.close()

    def decide(self, approved):
        from kherad.domain.contracts import HumanDecision
        self.orchestrator.approve_human(HumanDecision(approved, "reviewer", "noted" if approved else "no"))

    def resume(self):
        self.store.record_event("e", event_id=f"go-{self.store.event_count('e')}", action="review_resumed",
                                agent="human", state_update={"status": "running"})

    def test_approving_takes_the_step_and_the_next_one_is_not_stopped_for_the_same_concern(self):
        self.assertEqual(self.orchestrator.run()["pending_gate"], "planner_escalation")
        self.decide(True)
        self.orchestrator.run()
        self.baseline.action = Action("screen_title_abstract", "screening", {"record_key": "r1"})
        self.resume()
        state = self.orchestrator.run()
        self.assertEqual(self.calls, ["deduplicate_records", "screen_title_abstract"])
        self.assertNotEqual(state.get("pending_gate"), "planner_escalation")
        taken = [e for e in self.store.events("e") if e["action"] in {"deduplicate_records", "screen_title_abstract"}]
        planner = json.loads(taken[-1]["input_json"])["planner"]
        self.assertEqual((planner["decision"], planner["downgraded_from"]), ("flag", "escalate"))
        self.assertIn("more results than were imported", planner["concern"])     # kept, not dropped

    def test_the_planner_is_told_what_the_reviewer_accepted(self):
        self.orchestrator.run()
        self.decide(True)
        self.orchestrator.run()
        brief = str(self.asked[-1])
        self.assertIn("CONCERNS THE REVIEWER HAS ALREADY SEEN AND ACCEPTED", brief)
        self.assertIn("a source returned more results than were imported", brief)

    def test_new_records_are_a_new_evidence_base_the_planner_may_stop_for_again(self):
        self.orchestrator.run()
        self.decide(True)
        self.store.record_event("e", event_id="more", action="records_imported", agent="human",
                                state_update={"records": {"r4": {}}})
        self.assertEqual(self.orchestrator.run()["pending_gate"], "planner_escalation")
        self.assertEqual(self.calls, [])

    def test_rejecting_still_blocks_and_records_no_approval(self):
        self.orchestrator.run()
        self.decide(False)
        state = self.store.get_state("e")
        self.assertEqual(state["status"], "blocked")
        self.assertFalse(state.get("planner_overrides"))
