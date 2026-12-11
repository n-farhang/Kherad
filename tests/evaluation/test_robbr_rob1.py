"""The scorer for RoB 1.0 on RoBBR's Cochrane test trials: the pure parts, with no file and no model."""
import unittest

from risk_of_bias import robbr_rob1 as robbr  # noqa: E402

import tests.support.evaluation_scripts  # noqa: F401  (puts the evaluation scripts on the path)

FIVE = [("random sequence generation (selection bias)", "low"), ("allocation concealment (selection bias)", "unclear"),
        ("blinding of participants and personnel (performance bias) all outcomes", "high"),
        ("blinding of outcome assessment (detection bias) all outcomes", "low"),
        ("incomplete outcome data (attrition bias) all outcomes", "low")]
SAID = dict(zip(robbr.DOMAINS, ("low", "unclear", "high", "low", "low"), strict=True))


class NamedTests(unittest.TestCase):
    def test_an_item_is_one_of_the_five_by_the_words_in_its_name(self):
        self.assertEqual([robbr.named(item) for item, _ in FIVE], [[domain] for domain in robbr.DOMAINS])

    def test_blinding_as_a_whole_names_both_blinding_domains_however_it_is_worded(self):
        both = ["blinding_participants_personnel", "blinding_outcome_assessment"]
        self.assertEqual(robbr.named("blinding (performance bias and detection bias) all outcomes"), both)
        self.assertEqual(robbr.named("blinding for adverse events (performance and detection bias)"), both)

    def test_an_item_outside_the_five_names_none(self):
        self.assertEqual(robbr.named("selective reporting (reporting bias)"), [])
        self.assertEqual(robbr.named("baseline characteristics"), [])


class TruthTests(unittest.TestCase):
    def test_a_trial_judged_once_on_each_domain_reads_the_same_three_ways(self):
        for reading in robbr.READINGS:
            self.assertEqual(robbr.truth(FIVE, reading), {domain: [label] for domain, (_, label) in zip(robbr.DOMAINS, FIVE, strict=True)})

    def test_a_domain_judged_per_outcome_takes_its_most_severe_label_or_any_of_them(self):
        items = [*FIVE, ("blinding of outcome assessment (detection bias) mortality", "high")]
        self.assertEqual(robbr.truth(items, "most_severe")["blinding_outcome_assessment"], ["high"])
        self.assertEqual(robbr.truth(items, "any_match")["blinding_outcome_assessment"], ["low", "high"])
        self.assertIsNone(robbr.truth(items, "exact"), "a domain judged twice has no one label")

    def test_blinding_as_a_whole_stands_for_a_domain_only_where_it_is_not_judged_alone(self):
        items = [*FIVE[:3], FIVE[4], ("blinding (performance bias and detection bias) all outcomes", "unclear")]
        right = robbr.truth(items, "most_severe")
        self.assertEqual(right["blinding_participants_personnel"], ["high"])
        self.assertEqual(right["blinding_outcome_assessment"], ["unclear"])
        self.assertIsNone(robbr.truth(items, "exact"), "a label shared by two domains is not one domain's own")

    def test_a_trial_with_none_of_the_five_is_left_out(self):
        self.assertIsNone(robbr.truth([("selective reporting (reporting bias)", "low")], "most_severe"))

    def test_a_trial_with_fewer_than_five_is_scored_on_those_it_has(self):
        self.assertEqual(set(robbr.truth(FIVE[:2], "most_severe")), set(robbr.DOMAINS[:2]))


class AccuracyTests(unittest.TestCase):
    def test_accuracy_is_the_proportion_of_labelled_domains_at_a_level_that_counts(self):
        right = robbr.truth(FIVE, "most_severe")
        self.assertEqual(robbr.accuracy(right, SAID), 1.0)
        self.assertAlmostEqual(robbr.accuracy(right, {**SAID, "sequence_generation": "high"}), 0.8)

    def test_a_trial_not_assessed_is_wrong_in_every_domain(self):
        self.assertEqual(robbr.accuracy(robbr.truth(FIVE, "most_severe"), None), 0.0)


class ScoredTests(unittest.TestCase):
    def trials(self):
        return [{"row": 0, "review": 0, "characters": 10, "items": [list(item) for item in FIVE]},
                {"row": 1, "review": 1, "characters": 10, "items": [list(item) for item in FIVE[:2]]}]

    def test_each_trial_has_its_accuracy_and_the_two_floors(self):
        judged = {0: {"items": {domain: {"judgment": level} for domain, level in SAID.items()}}, 1: {"error": "no answer"}}
        first, second = robbr.scored(self.trials(), judged, "most_severe")
        self.assertEqual((first["accuracy"], second["accuracy"]), (1.0, 0.0))
        self.assertAlmostEqual(first["low"], 0.6)
        self.assertIsNone(second["said"])
        self.assertIsNone(second["labels"]["incomplete_outcome_data"])

    def test_the_report_counts_a_trial_not_assessed_and_reads_the_interval_against_the_published_figure(self):
        judged = {0: {"items": {domain: {"judgment": level} for domain, level in SAID.items()}}, 1: {"error": "no answer"}}
        report = robbr.measured(robbr.scored(self.trials(), judged, "most_severe"), draws=200)
        self.assertEqual((report["trials"], report["reviews"], report["not_assessed"]), (2, 2, 1))
        self.assertEqual(report["accuracy"][0], 50.0)
        self.assertEqual(report["against_published"], "not distinguishable")


if __name__ == "__main__":
    unittest.main()
