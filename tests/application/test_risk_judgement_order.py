"""One order ranks risk-of-bias judgements, wherever an overall one is read off the domains.

The review found three: for {some concerns, unclear} the runner's adjudication
said unclear and the narrative and the table said some concerns, for one state.
"""
import itertools
import unittest

from kherad.agents.reporting.narrative import _overall as narrative_overall
from kherad.agents.synthesis.tables import _overall as table_overall
from kherad.application.automation import overall_risk_judgment
from kherad.domain.risk_judgement import HIGH, UNCLEAR, worst

LEVELS = ("low", "some_concerns", "unclear", "high")


class EveryReaderAgrees(unittest.TestCase):
    def test_on_every_set_of_domain_judgements_in_any_order(self):
        for n in range(1, 5):
            for judged in itertools.product(LEVELS, repeat=n):
                items = [{"domain": f"d{i}", "judgment": j} for i, j in enumerate(judged)]
                state = {"risk_of_bias": {"r": {"framework": "x", "items": items}}}
                runner, _ = overall_risk_judgment(state, "r")
                self.assertEqual({runner, narrative_overall({"items": items}, {}), table_overall(items)},
                                 {worst(judged)}, judged)

    def test_unclear_outranks_some_concerns_and_high_outranks_both(self):
        self.assertEqual(worst(["some_concerns", "unclear"]), "unclear")
        self.assertEqual(worst(["unclear", "high", "low"]), "high")
        self.assertEqual(HIGH, {"high", "serious", "critical"})
        self.assertEqual(UNCLEAR, {"unclear", "no_information"})


if __name__ == "__main__":
    unittest.main()
