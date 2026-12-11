"""Cochrane RoB 1.0, applied where a protocol selects it.

Most published Cochrane reviews judged their trials with RoB 1.0, so a judgement
made with the same tool can be set beside theirs without mapping RoB 2 onto it.
RoB 1.0 suits the same designs as RoB 2; a review that selects neither is
assessed with the current tool alone.
"""
import unittest

from kherad.agents.risk_bias.evaluator import LLMRiskBiasAssessor
from kherad.agents.risk_bias.tool import FRAMEWORKS_BY_NAME, applicable_frameworks
from kherad.infrastructure.llm import LLMSettings
from tests.support.rob2 import PAPER

ROB1 = FRAMEWORKS_BY_NAME["randomized_trials_rob1"]


class Client:
    def __init__(self, reply):
        self.reply, self.system, self.user = reply, None, None

    def complete_json(self, system, user):
        self.system, self.user = system, user
        return self.reply


class Selection(unittest.TestCase):
    def test_rob1_only_where_the_protocol_selects_it(self) -> None:
        def names(**kwargs):
            return [f.name for f in applicable_frameworks("randomised controlled trial", **kwargs)]
        self.assertEqual(names(), ["randomized_trials"])
        self.assertEqual(names(allowed=["randomized_trials_rob1"]), ["randomized_trials_rob1"])
        self.assertEqual(names(allowed=["randomized_trials", "randomized_trials_rob1"]),
                         ["randomized_trials", "randomized_trials_rob1"])
        self.assertEqual(applicable_frameworks("non-randomised trial", allowed=["randomized_trials_rob1"]), [])

    def test_rob1_is_the_published_tool_not_an_adaptation(self) -> None:
        self.assertFalse(ROB1.adapted)
        self.assertEqual(ROB1.levels, ("low", "high", "unclear"))


class Assessor(unittest.TestCase):
    def test_judged_on_the_handbook_criteria_and_its_own_three_levels(self) -> None:
        quote = "computer-generated random numbers"
        client = Client({"domains": [
            {"domain": "sequence_generation", "judgment": "low", "evidence_span": quote},
            {"domain": "allocation_concealment", "judgment": "some_concerns", "evidence_span": "held centrally"},
            {"domain": "blinding_outcome_assessment", "judgment": "high", "evidence_span": "unblinded nurses"},
            {"domain": "incomplete_outcome_data", "judgment": "low", "evidence_span": None}]})
        result = LLMRiskBiasAssessor(LLMSettings(model="m"), client)(PAPER, ROB1, "r1", "h")
        levels = {item.domain: item.judgment for item in result.items}
        self.assertIn("Table 8.5.d", client.user)
        self.assertIn("only those three levels", client.system)
        self.assertEqual(levels["sequence_generation"], "low")
        self.assertEqual(levels["allocation_concealment"], "unclear")    # RoB 1.0 has no "some concerns"
        self.assertEqual(levels["blinding_outcome_assessment"], "high")
        self.assertEqual(levels["incomplete_outcome_data"], "unclear")   # nothing quoted
        self.assertEqual(len(result.items), 7)


if __name__ == "__main__":
    unittest.main()
