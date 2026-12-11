"""A reviewer's risk-of-bias judgement is not lost to the machinery around it.

In a stored review two adjudications were overwritten when the reports were
assessed again, a rejected assessment stayed live with nobody's judgement on
it, and the phase was approved with reports still waiting.
"""
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from kherad.agents.risk_bias import RiskBiasAgent, RiskBiasTool
from kherad.agents.risk_bias.tool import RiskBiasAssessment, RiskBiasItem
from kherad.application.orchestrator import risk_of_bias_decided
from kherad.domain.contracts import Action
from kherad.domain.derivations.workflow import derive_workflow
from kherad.domain.execution import phase_gate_prerequisites, risk_of_bias_awaiting_reviewer
from kherad.domain.state.keys import Gate

PAPER = "Participants were recruited from three clinics."
HUMAN = {"overall_judgment": "some_concerns", "reviewer": "ana", "automated": False}


def uncertain(text, framework, report_id, digest, outcome=None):
    items = [RiskBiasItem(d, "high", "Participants were recruited", None, "r", "low", "Participants were recruited")
             for d in framework.domains]
    return RiskBiasAssessment(report_id, framework.name, framework.version, items, digest)


def reassess(previous):
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "paper.txt"
        path.write_text(PAPER, encoding="utf-8")
        state = {"retrieval": {"r1": {"artifact_path": str(path)}}, "risk_of_bias": {"r1": previous}}
        return RiskBiasTool(uncertain).execute(
            state, type("Action", (), {"input": {"report_id": "r1", "frameworks": ["observational"]}})())


class AnAdjudicationSurvivesReassessment(unittest.TestCase):
    def test_the_reviewers_judgement_stands_over_a_newer_assessment(self):
        observation = reassess({"framework": "observational", "items": [], "final_adjudication": HUMAN})
        entry = observation.result["assessment"]
        self.assertEqual(entry["assessments"]["observational"]["final_adjudication"], HUMAN)
        self.assertTrue(entry["assessments"]["observational"]["reassessed_after_adjudication"])
        self.assertFalse(observation.result["needs_human"], "a reviewer who answered is not asked again")

    def test_a_runners_derived_adjudication_is_not_carried(self):
        observation = reassess({"framework": "observational", "items": [],
                                "final_adjudication": {**HUMAN, "automated": True}})
        self.assertIsNone(observation.result["assessment"]["assessments"]["observational"].get("final_adjudication"))
        self.assertTrue(observation.result["needs_human"])

    def test_nothing_is_carried_past_a_reset_or_a_withdrawal(self):
        for flag in ("reset", "withdrawn"):
            observation = reassess({"framework": "observational", "items": [], "final_adjudication": HUMAN, flag: True})
            self.assertIsNone(observation.result["assessment"]["assessments"]["observational"].get("final_adjudication"))

    def test_the_stage_says_it_was_made_of_an_earlier_assessment(self):
        entry = reassess({"framework": "observational", "items": [], "final_adjudication": HUMAN}
                         ).result["assessment"]
        stage = next(s for s in derive_workflow({"risk_of_bias": {"r1": entry}}, [])["stages"]
                     if s["key"] == "risk_of_bias")
        self.assertTrue(any("assessed again after a reviewer adjudicated" in w for w in stage["warnings"]))


class ARejectedAssessmentIsAssessedAgain(unittest.TestCase):
    def test_rejecting_resets_the_report_with_the_reason(self):
        current = {"risk_of_bias": {"r1": {"framework": "observational", "items": [{"judgment": "low"}]}}}
        action = Action(Gate.RISK_BIAS_HUMAN_REVIEW, requires_human=True, input={"target_id": "r1"})
        update = risk_of_bias_decided(current, SimpleNamespace(approved=False, reviewer="ana", note="misread"), action)
        self.assertEqual((update["risk_of_bias"]["r1"]["reset"], update["risk_of_bias"]["r1"]["reset_reason"]),
                         (True, "rejected by ana: misread"))
        agent = RiskBiasAgent(["r1"], {"r1": "cohort study"})
        nxt = agent.choose_action({"status": "running", "risk_of_bias": update["risk_of_bias"]})
        self.assertEqual((nxt.name, nxt.input["report_id"]), ("assess_risk_of_bias", "r1"))


class ThePhaseWaitsForTheReviewer(unittest.TestCase):
    CHECKPOINT = {"execution_policy": {"mode": "human_in_loop", "human_checkpoints": ["risk_bias"]}}

    def state(self, entry, config=None):
        return {"review_config": config if config is not None else self.CHECKPOINT,
                "eligibility": {"r1": {"human_final_decision": {"decision": "include"}}}, "risk_of_bias": {"r1": entry}}

    def test_an_uncertain_report_nobody_adjudicated_holds_the_phase(self):
        state = self.state({"framework": "observational", "items": [{"judgment": "high", "uncertainty": "low"}]})
        self.assertEqual(risk_of_bias_awaiting_reviewer(state), ["r1"])
        unmet = phase_gate_prerequisites(state, Gate.RISK_OF_BIAS_COMPLETE)
        self.assertTrue(any("have not been adjudicated by a reviewer: r1" in u for u in unmet), unmet)

    def test_adjudicated_or_left_to_the_runner_it_does_not(self):
        adjudicated = {"framework": "observational", "items": [{"judgment": "high"}], "final_adjudication": HUMAN}
        self.assertEqual(risk_of_bias_awaiting_reviewer(self.state(adjudicated)), [])
        runner = {"execution_policy": {"mode": "automated", "human_checkpoints": []}}
        self.assertEqual(risk_of_bias_awaiting_reviewer(
            self.state({"framework": "observational", "items": [{"judgment": "high"}]}, runner)), [])

    def test_a_report_that_could_not_be_assessed_waits_too(self):
        state = self.state({"framework": "observational", "items": [], "not_assessable": "full text unavailable"})
        self.assertEqual(risk_of_bias_awaiting_reviewer(state), ["r1"])


if __name__ == "__main__":
    unittest.main()
