"""Risk of bias by domain: framework by design, a quote per judgment, adjudication by a person."""
import json
import tempfile
import unittest
from pathlib import Path

from kherad.agents.risk_bias import FRAMEWORKS_BY_NAME, RiskBiasTool, applicable_frameworks
from kherad.agents.risk_bias.agent import RiskBiasAgent
from kherad.agents.risk_bias.verification import verify_risk_bias
from kherad.application.service import HumanReviewService
from kherad.domain.errors import InvalidRequest, NotFound
from kherad.infrastructure.store import ReviewStateStore


class RiskBiasTests(unittest.TestCase):
    def test_framework_selection_and_grounded_items(self):
        self.assertEqual(applicable_frameworks("AI prediction model")[0].name, "ai_prediction")
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "paper.txt"
            path.write_text("data leakage was prevented; external validation and calibration were reported", encoding="utf-8")
            observation = RiskBiasTool().execute({"retrieval": {"r1": {"artifact_path": str(path)}}}, type("Action", (), {"input": {"report_id": "r1", "study_design": "AI prediction model"}})())
            assessment = observation.result["assessment"]
            self.assertEqual(assessment["framework"], "ai_prediction")
            # A prediction model is PROBAST's; QUADAS-2 is for diagnostic accuracy.
            self.assertEqual(list(assessment["assessments"]), ["ai_prediction"])
            self.assertEqual([i["domain"] for i in assessment["assessments"]["ai_prediction"]["items"]],
                             list(FRAMEWORKS_BY_NAME["ai_prediction"].domains))
            self.assertTrue(observation.result["needs_human"])  # missing domains are unclear
            grounded = [item for item in assessment["items"] if item["evidence_span"]]
            self.assertTrue(grounded)
            self.assertEqual(verify_risk_bias(str(path), type("Assessment", (), {"items": [type("Item", (), item)() for item in grounded]})()), [])

    def test_ambiguous_design_escalates(self):
        action = RiskBiasAgent(["r1"], {"r1": "unclear design"}).choose_action({"status": "running", "risk_of_bias": {}})
        self.assertTrue(action.requires_human)


class ChangingAFrameworkAfterTheFact(unittest.TestCase):
    """A framework chosen once at a gate could never be corrected.

    The choice is persisted as an override that wins over the study design the
    extraction records, which is the right precedence and made a wrong choice
    permanent: a report stayed assessed against domains that did not apply to
    it, and nothing but the gate could write an override.
    """

    def _service(self):
        store = ReviewStateStore(":memory:")
        store.create("rb", 1, {
            "status": "running",
            "risk_of_bias": {"r1": {"framework": "systematic_reviews", "items": []}},
            "risk_framework_overrides": {"r1": "systematic_reviews"},
            "risk_bias_complete": True,
        })
        return HumanReviewService(store, "rb", "reviewer")

    def test_the_choice_can_be_corrected_and_the_report_reassessed(self):
        service = self._service()
        result = service.set_risk_framework("r1", "ai_prediction", "not a systematic review")
        self.assertEqual(result["framework"], "ai_prediction")
        state = service.store.get_state("rb")
        self.assertEqual(state["risk_framework_overrides"]["r1"], "ai_prediction")
        # Withdrawn rather than deleted, and the phase re-opens so it is redone.
        self.assertTrue(state["risk_of_bias"]["r1"]["withdrawn"])
        self.assertIn("not a systematic review", state["risk_of_bias"]["r1"]["withdrawn_reason"])
        self.assertIsNone(state.get("risk_bias_complete"))

    def test_the_correction_is_recorded_as_the_reviewer_s_own(self):
        service = self._service()
        service.set_risk_framework("r1", "ai_prediction", "not a systematic review")
        events = [e for e in service.store.events("rb") if e["action"] == "select_risk_framework"]
        self.assertEqual(len(events), 1)
        self.assertEqual(events[0]["agent"], "human")
        human = json.loads(events[0]["human_review_json"])
        self.assertEqual(human["reviewer"], "reviewer")
        self.assertEqual(human["decision"], "ai_prediction")
        recorded = json.loads(events[0]["input_json"])
        self.assertEqual(recorded["previous_framework"], "systematic_reviews")

    def test_a_completed_review_is_not_reopened(self):
        service = self._service()
        service.store.record_event("rb", event_id="done", action="complete_review", agent="human",
                                   state_update={"status": "completed"})
        with self.assertRaises(RuntimeError):
            service.set_risk_framework("r1", "ai_prediction", "not a systematic review")
        self.assertEqual(service.store.get_state("rb")["status"], "completed")

    def test_the_approval_it_was_waiting_at_is_withdrawn_with_it(self):
        service = self._service()
        queue = [{"gate": "risk_of_bias_complete", "status": "open", "id": "g1"},
                 {"gate": "risk_of_bias_complete", "status": "approved", "id": "g0"}]
        service.store.record_event("rb", event_id="wait", action="risk_of_bias_complete", agent="orchestrator",
                                   state_update={"status": "waiting_human", "pending_gate": "risk_of_bias_complete",
                                                 "human_review_queue": queue})
        service.set_risk_framework("r1", "ai_prediction", "not a systematic review")
        state = service.store.get_state("rb")
        self.assertIsNone(state.get("pending_gate"))
        self.assertEqual([item["status"] for item in state["human_review_queue"]], ["withdrawn", "approved"])

    def test_it_refuses_what_it_cannot_defend(self):
        service = self._service()
        with self.assertRaises(ValueError):
            service.set_risk_framework("r1", "not_a_framework", "why")
        with self.assertRaises(ValueError):
            service.set_risk_framework("r1", "ai_prediction", "   ")
        with self.assertRaises(NotFound):
            service.set_risk_framework("missing", "ai_prediction", "why")
        with self.assertRaises(InvalidRequest):
            service.set_risk_framework("r1", "systematic_reviews", "already this one")


if __name__ == "__main__":
    unittest.main()


class ThePageCanOfferTheChoice(unittest.TestCase):
    """The correction needs two things on the wire: the rows and the options.

    The endpoint existed with nothing to call it. A per-report row says which
    framework each report was judged under, and the framework list has to come
    from the application layer: the frameworks live in the agents layer and the
    domain may not import upwards.
    """

    def test_the_derivation_reports_one_row_per_assessment(self):
        from kherad.domain.derivations.workflow import derive_workflow

        state = {
            "status": "running",
            "eligibility": {"r1": {"human_final_decision": {"decision": "include"}}},
            "risk_of_bias": {"r1": {"framework": "systematic_reviews",
                                    "items": [{"judgment": "low"}, {"judgment": "unclear"}, {"judgment": "high"}]}},
        }
        stage = next(s for s in derive_workflow(state, [])["stages"] if s["key"] == "risk_of_bias")
        row = stage["metrics"]["assessments"][0]
        self.assertEqual(row["report_id"], "r1")
        self.assertEqual(row["framework"], "systematic_reviews")
        self.assertEqual((row["uncertain_domains"], row["domains"]), (2, 3))
        self.assertFalse(row["adjudicated"])

    def test_the_overview_offers_the_frameworks_to_choose_between(self):
        from kherad.agents.risk_bias import FRAMEWORKS
        from kherad.application.service import HumanReviewService

        store = ReviewStateStore(":memory:")
        store.create("rb2", 1, {"status": "running", "risk_of_bias": {}})
        offered = HumanReviewService(store, "rb2", "reviewer").overview()["risk_frameworks"]
        self.assertEqual([f["name"] for f in offered], [f.name for f in FRAMEWORKS])
        self.assertTrue(all(f["designs"] for f in offered))


class TheProtocolChoosesTheInstrument(unittest.TestCase):
    """Declared once, with the criteria, rather than asked about report four.

    The instruments decide which domains a report is judged on, so which ones a
    review uses is a methodological commitment, and the reviewer made it.
    Which of them a report is assessed under is its design's: an instrument is
    applied to the designs it was built for.
    """

    def test_one_declared_instrument_settles_a_report_whose_design_is_unknown(self):
        self.assertEqual([f.name for f in applicable_frameworks(None, allowed=["ai_prediction"])], ["ai_prediction"])

    def test_a_declared_instrument_the_design_does_not_fit_is_not_applied(self):
        # RoB 2 is for randomised trials: selecting it does not put a cohort study in its table.
        self.assertEqual(applicable_frameworks("prospective cohort study", allowed=["randomized_trials"]), [])
        self.assertEqual([f.name for f in applicable_frameworks("prospective cohort study", allowed=["randomized_trials"],
                                                                fallback="observational")], ["observational"])

    def test_several_declared_and_each_report_gets_those_its_design_fits(self):
        allowed = ["ai_prediction", "observational", "randomized_trials"]
        for design, expected in (("prospective cohort study", ["observational"]),
                                 ("randomised controlled trial", ["randomized_trials"]),
                                 ("cohort study developing a prediction model", ["observational", "ai_prediction"]),
                                 ("exploratory proof-of-concept", []),
                                 (None, [])):
            self.assertEqual([f.name for f in applicable_frameworks(design, allowed=allowed)], expected, design)

    def test_with_none_declared_an_undecided_design_asks_a_reviewer_unless_the_protocol_answered(self):
        self.assertEqual(applicable_frameworks("exploratory proof-of-concept analysis"), [])
        self.assertEqual([f.name for f in applicable_frameworks("exploratory proof-of-concept analysis",
                                                                fallback="ai_prediction")], ["ai_prediction"])

    def test_the_agent_carries_the_protocol_into_the_gate_and_the_tool(self):
        declared = RiskBiasAgent(["r1"], {"r1": "retrospective cohort of an AI model"},
                                 allowed_frameworks=("ai_prediction", "observational"))
        run = declared.choose_action({"status": "running", "risk_of_bias": {}})
        self.assertEqual(run.name, "assess_risk_of_bias", "a design the declared instruments fit needs no reviewer")
        self.assertEqual(run.input["frameworks"], ["observational", "ai_prediction"])
        unfitting = RiskBiasAgent(["r1"], {"r1": "qualitative interviews"},
                                  allowed_frameworks=("ai_prediction", "observational"))
        gate = unfitting.choose_action({"status": "running", "risk_of_bias": {}})
        self.assertEqual((gate.name, gate.input["allowed"]), ("select_risk_framework", ["ai_prediction", "observational"]))
        self.assertEqual(run.input["allowed_frameworks"], ["ai_prediction", "observational"])
        undeclared = RiskBiasAgent(["r1"], {"r1": "unclear"})
        gate = undeclared.choose_action({"status": "running", "risk_of_bias": {}})
        self.assertTrue(gate.requires_human)
        self.assertEqual(gate.input["allowed"], [])

    def test_every_instrument_says_what_it_is_and_what_to_cite(self):
        from kherad.agents.risk_bias import FRAMEWORKS

        for framework in FRAMEWORKS:
            with self.subTest(framework=framework.name):
                self.assertTrue(framework.summary.strip(), "an instrument with no explanation cannot be chosen")
                self.assertTrue(framework.citation.strip(), "an instrument with no source cannot be defended")


class WhoSettlesAnUncertainDomain(unittest.TestCase):
    """The protocol's answer has to reach the runner, or it is decoration.

    The tool raises the gate; the runner decides whether to answer it, and it
    reads the execution policy's checkpoint list. Without the protocol setting
    reaching that list, asking for every uncertain domain got the gate opened
    and resolved in the same breath, with the overall judgment taken from the
    worst assessed domain and recorded as automated.
    """

    @staticmethod
    def _policy(**config):
        from kherad.domain.execution import ExecutionPolicy

        return ExecutionPolicy.from_config({"execution_policy": {"mode": "automated", "human_checkpoints": []},
                                            **config})

    def test_an_automated_review_resolves_it_when_the_protocol_is_silent(self):
        self.assertFalse(self._policy().gate_requires_human("risk_bias_human_review"))

    def test_asking_for_every_uncertain_domain_stops_the_runner(self):
        policy = self._policy(risk_of_bias_policy={"human_adjudication": True})
        self.assertIn("risk_bias", policy.human_checkpoints)
        for gate in ("risk_bias_human_review", "select_risk_framework", "risk_of_bias_complete"):
            with self.subTest(gate=gate):
                self.assertTrue(policy.gate_requires_human(gate))

    def test_opting_out_inside_a_human_in_the_loop_review_is_honoured(self):
        from kherad.domain.execution import ExecutionPolicy

        policy = ExecutionPolicy.from_config({"execution_policy": {"mode": "human_in_loop"},
                                              "risk_of_bias_policy": {"human_adjudication": False}})
        self.assertNotIn("risk_bias", policy.human_checkpoints)
        self.assertFalse(policy.gate_requires_human("risk_bias_human_review"))
        # The checkpoints that review still keeps are untouched.
        self.assertIn("screening", policy.human_checkpoints)


class EverySelectedInstrumentThatFits(unittest.TestCase):
    """A report is assessed under every instrument the protocol selected that its design fits, each on its own."""

    def test_a_selected_instrument_the_design_does_not_fit_is_named_not_applicable(self):
        allowed = ("randomized_trials", "observational")
        action = RiskBiasAgent(["r1"], {"r1": "prospective cohort"}, allowed_frameworks=allowed) \
            .choose_action({"status": "running", "risk_of_bias": {}})
        self.assertEqual(action.input["frameworks"], ["observational"])
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "paper.txt"
            path.write_text("confounding was adjusted for")
            entry = RiskBiasTool().execute({"retrieval": {"r1": {"artifact_path": str(path)}}},
                                           type("Action", (), {"input": {"report_id": "r1", **action.input}})()
                                           ).result["assessment"]
        self.assertEqual((list(entry["assessments"]), entry["not_applicable"]), (["observational"], ["randomized_trials"]))

    def test_each_selected_instrument_is_applied_to_the_designs_it_is_for(self):
        from kherad.agents.risk_bias import applicable_frameworks
        allowed = ("observational", "ai_prediction")
        for design, expected in (("machine learning diagnostic accuracy study", ["ai_prediction"]),
                                 ("prospective cohort", ["observational"]),
                                 ("cohort study of a machine learning model", ["observational", "ai_prediction"]),
                                 ("randomised trial", []), ("qualitative interviews", []), (None, [])):
            self.assertEqual([f.name for f in applicable_frameworks(design, allowed=allowed)], expected, design)
        self.assertEqual([f.name for f in applicable_frameworks("anything", "observational", allowed=allowed)],
                         ["observational"], "a reviewer's choice for one report is the whole answer for it")
        # With nothing selected, the design still decides, and a reviewer is asked when it cannot.
        self.assertEqual([f.name for f in applicable_frameworks("machine learning diagnostic accuracy study")],
                         ["ai_prediction", "diagnostic_prediction"])
        self.assertEqual(applicable_frameworks("qualitative interviews"), [])
        action = RiskBiasAgent(["r1"], {"r1": "cohort study of a machine learning model"}, allowed_frameworks=allowed) \
            .choose_action({"status": "running", "risk_of_bias": {}})
        self.assertEqual(action.input["frameworks"], ["observational", "ai_prediction"])
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "paper.txt"
            path.write_text("confounding was adjusted for; external validation and calibration were reported")
            result = RiskBiasTool().execute({"retrieval": {"r1": {"artifact_path": str(path)}}},
                                            type("Action", (), {"input": {"report_id": "r1", **action.input}})()).result
        entry = result["assessment"]
        self.assertEqual(list(entry["assessments"]), ["observational", "ai_prediction"])
        self.assertEqual(entry["not_applicable"], [])
        self.assertEqual(entry["framework"], "observational", "the entry's own fields are the first instrument's")

    def test_each_instrument_is_adjudicated_on_its_own(self):
        from kherad.application.orchestrator import adjudicated_risk_of_bias
        from kherad.domain.contracts import Action, HumanDecision
        entry = {"framework": "ai_prediction", "items": [], "assessments": {
            "ai_prediction": {"framework": "ai_prediction", "items": []},
            "diagnostic_prediction": {"framework": "diagnostic_prediction", "items": []}}}
        decision = HumanDecision(True, "Ada", "read both", "high", payload={"by_framework": {
            "ai_prediction": {"overall_judgment": "high", "domain_judgments": {"validation": "high"}},
            "diagnostic_prediction": {"overall_judgment": "low", "domain_judgments": {}}}})
        judged = adjudicated_risk_of_bias(entry, decision, Action("risk_bias_human_review", input={"gate_id": "g"}))
        self.assertEqual(judged["assessments"]["diagnostic_prediction"]["final_adjudication"]["overall_judgment"], "low")
        self.assertEqual(judged["assessments"]["ai_prediction"]["final_adjudication"]["domain_judgments"], {"validation": "high"})
        self.assertEqual((judged["final_adjudication"]["overall_judgment"], judged["final_adjudication"]["reviewer"]),
                         ("high", "Ada"))
        # The form an adjudication took before a report had several still lands.
        legacy = adjudicated_risk_of_bias({"framework": "observational", "items": []},
                                          HumanDecision(True, "Ada", "", "low", payload={"domain_judgments": {"x": "low"}}),
                                          Action("risk_bias_human_review", input={}))
        self.assertEqual(legacy["final_adjudication"]["overall_judgment"], "low")
        self.assertNotIn("assessments", legacy)

    def test_the_automated_rule_judges_each_instrument_by_its_worst_domain(self):
        from kherad.application.automation import overall_risk_judgment
        state = {"risk_of_bias": {"r1": {"framework": "ai_prediction", "items": [{"domain": "a", "judgment": "low"}],
                                         "assessments": {
                                             "ai_prediction": {"items": [{"domain": "a", "judgment": "low"}]},
                                             "diagnostic_prediction": {"items": [{"domain": "b", "judgment": "high"},
                                                                                 {"domain": "c", "judgment": "low"}]}}}}}
        self.assertEqual(overall_risk_judgment(state, "r1", "diagnostic_prediction"), ("high", {"b": "high", "c": "low"}))
        self.assertEqual(overall_risk_judgment(state, "r1")[0], "low", "without a name: the entry's own instrument")
