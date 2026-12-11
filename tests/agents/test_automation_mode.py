"""One switch for the whole review: agents advise, or agents decide."""
import tempfile
import unittest
from pathlib import Path

from kherad.agents.fulltext import EligibilityDecision, Evidence
from kherad.agents.fulltext.tool import FullTextEligibilityTool
from kherad.agents.risk_bias.tool import RiskBiasTool
from kherad.agents.screening.models import ScreeningDecision
from kherad.agents.screening.tool import ScreeningTool
from kherad.domain.contracts import Action

DOC = "Adults wearing wrist accelerometers were followed for incident diabetes. AUROC was 0.81."


def evaluator(vote, span=None):
    def call(document, criteria, report_id, digest):
        return EligibilityDecision(report_id=report_id, decision=vote, criteria_evaluated=["I1"],
                                   evidence=[Evidence(criterion="I1", value="v", span=span or DOC[:40])],
                                   rationale="r", uncertainty="low", agent="fulltext_agent",
                                   model_version="m", document_hash=digest)
    return call


class EligibilityFollowsThePolicy(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.path = Path(self.tmp.name) / "doc.txt"
        self.path.write_text(DOC)
        self.state = {"retrieval": {"r1": {"artifact_path": str(self.path)}},
                      "inclusion_criteria": ["adults"], "exclusion_criteria": []}
        self.action = Action("assess", "fulltext_eligibility", {"report_id": "r1", "criteria": ["adults"]})

    def tearDown(self):
        self.tmp.cleanup()

    def run_tool(self, human_required):
        tool = FullTextEligibilityTool([evaluator("include")] * 3, human_required=human_required)
        return tool.execute(self.state, self.action)

    def test_with_a_reviewer_it_stops_for_one(self):
        obs = self.run_tool(True)
        self.assertTrue(obs.result["needs_human"])
        self.assertNotIn("automated_final_decision", obs.result["decision"])

    def test_unattended_it_decides_and_says_so(self):
        """This was the gap: screening could run unattended and full text could not,
        so a review set to run without a reviewer still stopped here forever."""
        obs = self.run_tool(False)
        self.assertFalse(obs.result["needs_human"])
        decision = obs.result["decision"]["automated_final_decision"]
        self.assertEqual(decision["decision"], "include")
        self.assertTrue(decision["automated"])
        self.assertIsNone(decision["reviewer"])

    def test_an_automated_call_never_lands_in_the_human_field(self):
        """The whole guarantee: a machine's decision must stay distinguishable."""
        decision = self.run_tool(False).result["decision"]
        self.assertIsNone(decision["human_final_decision"])

    def test_an_unretrievable_report_is_recorded_as_not_retrieved_never_excluded(self):
        """Better than parking it on a gate nobody will answer, and not a judgment of an unread paper."""
        state = {"retrieval": {"r1": {}}, "inclusion_criteria": [], "exclusion_criteria": []}
        obs = FullTextEligibilityTool([evaluator("include")] * 3, human_required=False).execute(state, self.action)
        decision = obs.result["decision"]["automated_final_decision"]
        self.assertEqual(decision["decision"], "not_retrieved")
        self.assertEqual(decision["standardized_reason"], "full_text_unavailable")
        self.assertFalse(obs.result["needs_human"])


class RiskBiasFollowsThePolicy(unittest.TestCase):
    def test_uncertainty_stops_for_a_reviewer_only_when_there_is_one(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "d.txt"; path.write_text(DOC)
            state = {"retrieval": {"r1": {"artifact_path": str(path)}}}
            action = Action("assess", "risk_of_bias_assessment", {"report_id": "r1", "study_design": "cohort"})
            attended = RiskBiasTool(human_required=True).execute(state, action)
            unattended = RiskBiasTool(human_required=False).execute(state, action)
            self.assertFalse(unattended.result["needs_human"])
            # The uncertainty itself is unchanged: running unattended means nobody
            # adjudicated it, not that there was nothing to adjudicate.
            self.assertEqual(attended.result["assessment"]["items"],
                             unattended.result["assessment"]["items"])


class ScreeningAlreadyDid(unittest.TestCase):
    def test_screening_behaves_the_same_way(self):
        def screener(record, state):
            return ScreeningDecision("k", "include", ["I1"], DOC[:30], "r", "low", "screening_agent", "m")
        record = {"record_key": "k", "title": "t", "abstract": DOC}
        action = Action("screen", "s", {"record_key": "k", "record": record})
        payload = ScreeningTool([screener] * 3, human_required=False).execute({}, action).result["decision"]
        self.assertEqual(payload["automated_final_decision"]["decision"], "include")
        self.assertIsNone(payload["human_final_decision"])
