"""Sensitivity and specificity stay the pair a study reported, and each outcome is drawn where a figure helps.

The synthesis used to put every sensitivity in one group and every specificity in
another, so the same four studies were plotted twice, each half of each result
alone; and it drew a forest plot for every metric, including ones that move with
prevalence and so cannot be compared across samples. Test accuracy is read, and
pooled, as a pair (Cochrane DTA Handbook ch.10-11; Reitsma et al. 2005).
"""
from __future__ import annotations

import unittest

from kherad.agents.synthesis.harmonisation import LexicalHarmoniser
from kherad.agents.synthesis.pairing import paired_accuracy
from kherad.domain.derivations.stages.synthesis import outcome_sections
from tests.support.synthesis import auc, run


def acc(report, metric, value, index, *, analysis="LSTM", outcome="depression"):
    measure = auc(report, 0.8, 0.7, 0.9, outcome=outcome, analysis=analysis)
    return {**measure, "measure_id": f"{report}#{index}", "normalized_metric": metric, "metric_label": metric,
            "original_metric": metric, "normalized_value": value, "original_value": value, "reported_interval": None}


def same(dimension, measure):
    return measure["labels"].get(dimension)


class Pairing(unittest.TestCase):
    def test_a_studys_sensitivity_is_paired_with_the_specificity_beside_it(self):
        found = paired_accuracy([acc("a", "sensitivity", 0.39, 2), acc("a", "specificity", 0.74, 3),
                                 acc("a", "sensitivity", 0.84, 5, analysis="RF"),
                                 acc("a", "specificity", 0.26, 6, analysis="RF")], same)
        self.assertEqual([(p["analysis"], p["sensitivity"], p["specificity"]) for p in found["depression"]["pairs"]],
                         [("LSTM", 0.39, 0.74), ("RF", 0.84, 0.26)])

    def test_halves_that_are_not_next_to_each_other_are_not_a_pair(self):
        found = paired_accuracy([acc("a", "sensitivity", 0.39, 2), acc("a", "accuracy", 0.6, 3),
                                 acc("a", "specificity", 0.74, 4)], same)
        self.assertEqual(found["depression"]["pairs"], [])
        self.assertEqual(found["depression"]["unpaired"], {"sensitivity": 1, "specificity": 1})

    def test_the_same_result_twice_is_shown_once(self):
        """Rounded and recomputed from the table; or with the other class taken as positive."""
        found = paired_accuracy([acc("a", "sensitivity", 0.82, 1), acc("a", "specificity", 0.844, 2),
                                 acc("a", "sensitivity", 0.8235, 7), acc("a", "specificity", 0.84375, 8),
                                 acc("a", "sensitivity", 0.844, 11), acc("a", "specificity", 0.82, 12)], same)
        self.assertEqual(len(found["depression"]["pairs"]), 1)
        self.assertEqual(found["depression"]["duplicates"], 2)

    def test_two_studies_are_never_one_pair(self):
        found = paired_accuracy([acc("a", "sensitivity", 0.39, 1), acc("b", "specificity", 0.74, 2)], same)
        self.assertEqual(found["depression"]["pairs"], [])


class NeverPooledAlone(unittest.TestCase):
    def test_sensitivity_is_described_even_where_pooling_is_authorised(self):
        measures = [acc(r, "sensitivity", v, 1) for r, v in (("a", 0.8), ("b", 0.7), ("c", 0.75))]
        for m in measures:
            m["pooled_value"], m["standard_error"] = 1.0, 0.2
        payload = run(measures, allow=True, harmoniser=LexicalHarmoniser())
        analysis = payload["groups"][0]["analysis"]
        self.assertEqual(analysis["status"], "described")
        self.assertIn("pooled only jointly", analysis["reason"])


class Sections(unittest.TestCase):
    def test_each_outcome_draws_its_pairs_and_its_discrimination_and_tabulates_the_rest(self):
        payload = run([acc("a", "sensitivity", 0.39, 1), acc("a", "specificity", 0.74, 2),
                       acc("a", "accuracy", 0.6, 3), acc("b", "accuracy", 0.7, 1),
                       auc("a", 0.80, 0.70, 0.90), auc("b", 0.75, 0.65, 0.85)],
                      harmoniser=LexicalHarmoniser())
        [section] = outcome_sections(payload, {})
        self.assertEqual(section["outcome"], "depression")
        self.assertEqual(len(section["pairs"]), 1)
        self.assertEqual([g["metric"] for g in section["plotted"]], ["auroc"])
        self.assertEqual([g["metric"] for g in section["tabulated"]], ["accuracy"])

    def test_declared_outcomes_come_first_and_in_order_even_with_nothing_found(self):
        from kherad.application.policy import normalise_synthesis_strategy
        strategy = normalise_synthesis_strategy({"outcomes": ["schizophrenia", "depression"]})
        payload = run([auc("a", 0.80, 0.70, 0.90)], strategy=strategy, harmoniser=LexicalHarmoniser())
        self.assertEqual([(s["outcome"], s["studies"]) for s in outcome_sections(payload, {})],
                         [("schizophrenia", 0), ("depression", 1)])

    def test_a_synthesis_made_before_pairs_were_kept_still_shows_its_sensitivity(self):
        payload = run([acc("a", "sensitivity", 0.39, 1), acc("a", "specificity", 0.74, 2)],
                      harmoniser=LexicalHarmoniser())
        payload.pop("paired_accuracy")
        [section] = outcome_sections(payload, {})
        self.assertEqual(sorted(g["metric"] for g in section["tabulated"]), ["sensitivity", "specificity"])


if __name__ == "__main__":
    unittest.main()
