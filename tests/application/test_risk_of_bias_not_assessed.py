"""A protocol may say risk of bias is not assessed, and why; the review then finishes and says so.

Every instrument here was built for a kind of health study. A review of hardware
prototypes stopped at each included report for a person to name an instrument, none
of which applied, and could not be completed without doing so.
"""
from __future__ import annotations

import unittest

from kherad.agents.risk_bias.agent import RiskBiasAgent
from kherad.application.policy import normalise_risk_of_bias_policy
from kherad.domain.derivations import derive_workflow
from kherad.domain.execution import phase_gate_prerequisites
from kherad.domain.state.keys import Gate
from kherad.domain.state.policy import risk_of_bias_not_assessed

REASON = "No instrument exists for hardware prototypes."
STATE = {"status": "running",
         "review_config": {"execution_policy": {"mode": "automated", "human_checkpoints": []},
                           "risk_of_bias_policy": {"frameworks": [], "not_assessed": REASON}},
         "screening": {"r1": {"automated_final_decision": {"decision": "include", "automated": True}}},
         "fulltext_eligibility": {"r1": {"full_text_available": True,
                                         "automated_final_decision": {"decision": "include", "automated": True}}},
         "extraction": {"r1": {"fields": [{"field": "study_design", "value": "hardware prototype"}]}}}


def without_reason():
    return {**STATE, "review_config": {**STATE["review_config"], "risk_of_bias_policy": {"frameworks": []}}}


class TheProtocolSaysSo(unittest.TestCase):
    def test_a_reason_is_kept_and_an_empty_one_means_assessed(self):
        self.assertEqual(normalise_risk_of_bias_policy({"not_assessed": f"  {REASON} "})["not_assessed"], REASON)
        self.assertNotIn("not_assessed", normalise_risk_of_bias_policy({"not_assessed": "  "}))
        self.assertNotIn("not_assessed", normalise_risk_of_bias_policy({"not_assessed": None}))
        self.assertEqual(risk_of_bias_not_assessed(STATE["review_config"]), REASON)
        self.assertIsNone(risk_of_bias_not_assessed({"risk_of_bias_policy": {"frameworks": ["observational"]}}))

    def test_it_cannot_also_name_an_instrument(self):
        for block in ({"frameworks": ["observational"], "not_assessed": REASON},
                      {"default": "observational", "not_assessed": REASON}):
            with self.subTest(block=block), self.assertRaisesRegex(ValueError, "both not assessed and assessed"):
                normalise_risk_of_bias_policy(block)
        with self.assertRaisesRegex(ValueError, "in words"):
            normalise_risk_of_bias_policy({"not_assessed": True})


class ThePhaseAsksNothingOfAnyReport(unittest.TestCase):
    def test_the_agent_goes_to_the_sign_off_and_without_a_reason_asks_for_an_instrument(self):
        action = RiskBiasAgent(None, not_assessed=REASON).choose_action(STATE)
        self.assertEqual((action.name, action.input["not_assessed"]), (Gate.RISK_OF_BIAS_COMPLETE, REASON))
        self.assertEqual(RiskBiasAgent(None).choose_action(without_reason()).name, Gate.SELECT_RISK_FRAMEWORK,
                         "a prototype fits no instrument, which is what stopped the review")

    def test_the_sign_off_is_not_refused_for_reports_with_no_assessment(self):
        self.assertEqual(phase_gate_prerequisites(STATE, Gate.RISK_OF_BIAS_COMPLETE), [])
        self.assertTrue(any("no risk-of-bias assessment" in line
                            for line in phase_gate_prerequisites(without_reason(), Gate.RISK_OF_BIAS_COMPLETE)))


class TheReviewSaysItWasNotDone(unittest.TestCase):
    def test_the_stage_warns_and_the_report_gives_the_reason(self):
        stage = next(s for s in derive_workflow(STATE, [])["stages"] if s["key"] == "risk_of_bias")
        self.assertEqual(stage["metrics"]["not_assessed"], REASON)
        self.assertTrue(any("not assessed in this review" in w and REASON in w for w in stage["warnings"]), stage["warnings"])
        quiet = next(s for s in derive_workflow(without_reason(), [])["stages"] if s["key"] == "risk_of_bias")
        self.assertIsNone(quiet["metrics"]["not_assessed"])
        from kherad.agents.reporting import narrative
        text = "".join(run["text"] for paragraph in narrative._risk_of_bias(STATE, narrative.Studies(STATE))
                       for run in paragraph)
        self.assertIn("was not assessed", text)
        self.assertIn("No instrument exists for hardware prototypes.", text)
        self.assertIn("not yet been assessed", "".join(
            run["text"] for paragraph in narrative._risk_of_bias(without_reason(), narrative.Studies(without_reason()))
            for run in paragraph))


if __name__ == "__main__":
    unittest.main()
