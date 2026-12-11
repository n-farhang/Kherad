"""A review may write its own appraisal checklist, and every included report is judged on it.

The published instruments ask what matters for kinds of health study. A review of
hardware prototypes could say only that risk of bias was not assessed; it could not
ask of each study whether its measurement set-up was described or a baseline compared.
"""
from __future__ import annotations

import unittest

from kherad.agents.risk_bias import REVIEW_CHECKLIST, RiskBiasTool, applicable_frameworks, review_checklist
from kherad.agents.risk_bias.agent import RiskBiasAgent
from kherad.agents.risk_bias.tool import RiskBiasAssessment, RiskBiasItem
from kherad.application.policy import normalise_risk_of_bias_policy
from kherad.domain.contracts import Action

OWN = {"name": "Prototype checklist", "domains": ["Measurement set-up described", "Baseline compared", "Data available"]}
STATE = {"status": "running",
         "review_config": {"execution_policy": {"mode": "automated", "human_checkpoints": []}},
         "screening": {"r1": {"automated_final_decision": {"decision": "include", "automated": True}}},
         "retrieval": {"r1": {"available": True, "artifact_path": "x.txt"}},
         "fulltext_eligibility": {"r1": {"full_text_available": True, "document_hash": "h",
                                         "automated_final_decision": {"decision": "include", "automated": True}}},
         "extraction": {"r1": {"fields": [{"field": "study_design", "value": "hardware prototype"}]}}}


class TheProtocolWritesIt(unittest.TestCase):
    def test_a_checklist_is_a_name_and_its_domains_and_is_selected_once_written(self):
        block = normalise_risk_of_bias_policy({"checklist": {"name": " Prototype  checklist ", "domains": [*OWN["domains"], " ", "Data available"]}})
        self.assertEqual(block["checklist"], OWN)
        self.assertEqual(block["frameworks"], [REVIEW_CHECKLIST])
        both = normalise_risk_of_bias_policy({"checklist": OWN, "frameworks": ["observational", REVIEW_CHECKLIST]})
        self.assertEqual(both["frameworks"], ["observational", REVIEW_CHECKLIST])

    def test_what_is_not_a_checklist_is_refused(self):
        for block, message in (({"checklist": {"domains": ["one"]}}, "between 2 and 12"),
                               ({"checklist": {"name": "x"}}, "list of domains"),
                               ({"frameworks": [REVIEW_CHECKLIST]}, "unknown risk-of-bias framework"),
                               ({"checklist": OWN, "not_assessed": "none fits"}, "both not assessed and assessed")):
            with self.subTest(block=block), self.assertRaisesRegex(ValueError, message):
                normalise_risk_of_bias_policy(block)


class EveryReportIsJudgedOnIt(unittest.TestCase):
    def test_it_is_an_instrument_of_its_own_with_no_citation(self):
        own = review_checklist(OWN)
        self.assertEqual((own.name, own.domains), (REVIEW_CHECKLIST, ("measurement_set_up_described", "baseline_compared", "data_available")))
        self.assertEqual((own.citation, own.adapted, own.short_name), ("", False, "Prototype checklist"))
        self.assertIsNone(review_checklist(None))

    def test_it_applies_whatever_the_design_where_it_is_selected(self):
        own = review_checklist(OWN)
        names = lambda found: [framework.name for framework in found]  # noqa: E731
        self.assertEqual(names(applicable_frameworks("hardware prototype", allowed=[REVIEW_CHECKLIST], checklist=own)), [REVIEW_CHECKLIST])
        self.assertEqual(names(applicable_frameworks(None, allowed=[REVIEW_CHECKLIST], checklist=own)), [REVIEW_CHECKLIST])
        self.assertEqual(names(applicable_frameworks("cohort study", allowed=["observational", REVIEW_CHECKLIST], checklist=own)),
                         ["observational", REVIEW_CHECKLIST])
        self.assertEqual(names(applicable_frameworks("cohort study", allowed=["observational"], checklist=own)), ["observational"],
                         "written but not selected, it is not applied")
        self.assertEqual(applicable_frameworks("hardware prototype", allowed=["observational"]), [],
                         "which is what stopped a review of prototypes at every report")

    def test_the_agent_asks_for_it_and_the_tool_assesses_under_it(self):
        agent = RiskBiasAgent(None, allowed_frameworks=(REVIEW_CHECKLIST,), checklist=OWN)
        action = agent.choose_action(STATE)
        self.assertEqual((action.name, action.input["frameworks"], action.input["checklist"]),
                         ("assess_risk_of_bias", [REVIEW_CHECKLIST], OWN))
        seen = []

        def assessor(text, framework, report_id, digest, **_):
            seen.append(framework)
            return RiskBiasAssessment(report_id, framework.name, framework.version,
                                      [RiskBiasItem(domain, "low", "The set-up is described in section 3.", "methods", "stated", "low") for domain in framework.domains],
                                      digest)
        import tempfile
        from pathlib import Path
        with tempfile.TemporaryDirectory() as folder:
            paper = Path(folder) / "paper.txt"
            paper.write_text("We built a converter. The set-up is described in section 3. " * 20, encoding="utf-8")
            state = {**STATE, "retrieval": {"r1": {"available": True, "artifact_path": str(paper)}}}
            observation = RiskBiasTool(assessor).execute(state, Action(action.name, action.tool, dict(action.input)))
        self.assertTrue(observation.success, observation.message)
        self.assertEqual([framework.name for framework in seen], [REVIEW_CHECKLIST])
        entry = observation.result["state_update"]["risk_of_bias"]["r1"]
        self.assertEqual(entry["framework"], REVIEW_CHECKLIST)
        self.assertEqual([item["domain"] for item in entry["items"]], list(review_checklist(OWN).domains))


if __name__ == "__main__":
    unittest.main()
