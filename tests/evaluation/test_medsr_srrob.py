"""The scorer for RoB 1.0 on MedSR-Copilot's test trials: the pure parts, with no file and no model."""
import unittest
from pathlib import Path

from medsr import medsr_srrob as srrob  # noqa: E402

import tests.support.evaluation_scripts  # noqa: F401  (puts the evaluation scripts on the path)

FIVE = dict(zip(srrob.DOMAINS, ("low", "unclear", "high", "high", "low"), strict=True))


class TextOfTests(unittest.TestCase):
    def test_the_text_is_what_stands_between_the_two_markers(self):
        prompt = "**Inputs:**\n\n1. **Full text**: ## A trial\n\nBody.\n\n**Risk of Bias Domains (Cochrane RoB 1.0)**\nrules"
        self.assertEqual(srrob.text_of(prompt), "## A trial\n\nBody.")

    def test_a_marker_inside_the_text_does_not_end_it_early(self):
        prompt = "1. **Full text**: one\n\n**Risk of Bias Domains: a\n\nlater **Risk of Bias Domains again"
        self.assertEqual(srrob.text_of(prompt), "one")

    def test_a_prompt_of_another_shape_is_refused(self):
        with self.assertRaises(ValueError):
            srrob.text_of("no markers here")


class TrialScoreTests(unittest.TestCase):
    def test_the_score_is_the_proportion_of_labelled_domains_at_the_same_level(self):
        said = {**FIVE, "incomplete_outcome_data": "unclear"}
        self.assertAlmostEqual(srrob.trial_score(FIVE, said), 0.8)

    def test_a_domain_the_file_does_not_label_is_left_out(self):
        labels = {**FIVE, "blinding_outcome_assessment": None}
        self.assertEqual(srrob.trial_score(labels, {**FIVE, "blinding_outcome_assessment": "low"}), 1.0)

    def test_a_row_not_assessed_is_wrong_in_every_domain(self):
        self.assertEqual(srrob.trial_score(FIVE, None), 0.0)

    def test_a_row_with_no_label_has_no_score(self):
        self.assertIsNone(srrob.trial_score(dict.fromkeys(srrob.DOMAINS), FIVE))


class RuleTests(unittest.TestCase):
    def test_the_four_readings_of_an_interval(self):
        self.assertEqual(srrob.against_published(0.72, 0.80), "above")
        self.assertEqual(srrob.against_published(0.60, 0.69), "below")
        self.assertEqual(srrob.against_published(0.66, 0.75), "at its level")
        self.assertEqual(srrob.against_published(0.62, 0.74), "not distinguishable")

    def test_the_commonest_level_is_taken_domain_by_domain(self):
        usual = srrob.commonest([FIVE, FIVE, {**FIVE, "sequence_generation": "high"}])
        self.assertEqual(usual["sequence_generation"], "low")
        self.assertEqual(usual["blinding_participants_personnel"], "high")

    def test_the_interval_resamples_whole_reviews(self):
        trials = [{"review": 1, "x": 1.0}, {"review": 1, "x": 1.0}, {"review": 2, "x": 0.0}]
        centre, low, high = srrob.interval(trials, "x", draws=200)
        self.assertAlmostEqual(centre, 66.7, places=1)
        self.assertEqual((low, high), (0.0, 100.0))


class MeasuredTests(unittest.TestCase):
    def test_a_set_is_measured_against_both_floors(self):
        trials = [{"review": n % 3, "labels": FIVE, "said": FIVE, "accuracy": 1.0} for n in range(6)]
        found = srrob.measured(trials, draws=100)
        self.assertEqual(found["accuracy"], [100.0, 100.0, 100.0])
        self.assertEqual(found["always_low"][0], 40.0)
        self.assertEqual(found["commonest_level"][0], 100.0)
        self.assertEqual(found["against_published"], "above")


class OwnTextTests(unittest.TestCase):
    def test_a_trial_is_assessed_once_when_it_has_a_report_and_no_judgement(self):
        reports = {"1": (22, Path("1.xml")), "2": (22, Path("2.pdf")), "3": (41, Path("3.xml"))}
        self.assertEqual(srrob.to_assess(["1", "1", "2", "3", "4"], reports, {"2"}),
                         [("1", 22, Path("1.xml")), ("3", 41, Path("3.xml"))])

    def test_a_trial_of_a_review_kept_unseen_is_assessed_like_any_other(self):
        reports = {"1": (79, Path("1.xml")), "3": (67, Path("3.xml"))}
        self.assertEqual(srrob.to_assess(["1", "3"], reports, set()), [("1", 79, Path("1.xml")), ("3", 67, Path("3.xml"))])


class SuppliedTests(unittest.TestCase):
    def test_a_supplied_copy_is_a_file_named_for_the_pubmed_identifier(self):
        import tempfile
        with tempfile.TemporaryDirectory() as name:
            first, second = Path(name) / "a", Path(name) / "b"
            first.mkdir(); second.mkdir()
            (first / "123.pdf").write_bytes(b"x"); (first / "notes.txt").write_text("x"); (first / "list.pdf").write_bytes(b"x")
            (second / "123.xml").write_text("x"); (second / "456.PDF").write_bytes(b"x")
            found = srrob.supplied((first, second, Path(name) / "absent"))
        self.assertEqual({pmid: path.name for pmid, path in found.items()}, {"123": "123.pdf", "456": "456.PDF"})


class CombinedTests(unittest.TestCase):
    def test_a_row_is_read_from_its_report_or_else_from_the_files_text(self):
        wrong = dict.fromkeys(srrob.DOMAINS, "unclear")
        trials = [{"row": 0, "labels": FIVE, "said": FIVE, "source": "retrieved", "review": 1},
                  {"row": 1, "labels": FIVE, "said": FIVE, "source": "supplied", "review": 1},
                  {"row": 2, "labels": FIVE, "said": None, "source": "none", "review": 2}]
        file_text = {number: {"items": {domain: {"judgment": level} for domain, level in wrong.items()}} for number in range(3)}
        only_retrieved = srrob.combined(trials, file_text)
        every_report = srrob.combined(trials, file_text, ("retrieved", "supplied"))
        self.assertEqual([row["accuracy"] for row in only_retrieved], [1.0, 0.2, 0.2])
        self.assertEqual([row["accuracy"] for row in every_report], [1.0, 1.0, 0.2])
        self.assertEqual(every_report[2]["said"], wrong)


if __name__ == "__main__":
    unittest.main()
