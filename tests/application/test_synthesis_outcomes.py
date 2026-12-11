"""A synthesis is about the outcomes the review declared; everything else is listed apart, with why.

Before this, every number an included paper printed became a group: a review of
machine learning for diagnosing chronic disease synthesised a model's accuracy
at predicting its participants' age beside the outcomes it asked about, and 37
of its 48 groups held one study. SWiM asks for the grouping and its rationale
and for the criteria that prioritise results (Campbell et al., BMJ 2020, items 1
and 4).
"""
from __future__ import annotations

import unittest

from kherad.agents.synthesis.harmonisation import LexicalHarmoniser, lexical_category
from kherad.agents.synthesis.outcomes import set_aside_reason
from kherad.application.policy import normalise_synthesis_strategy
from kherad.domain.derivations import derive_workflow
from tests.support.synthesis import auc, md, run

DECLARED = normalise_synthesis_strategy({"outcomes": [
    {"name": "depression", "definition": "detection or diagnosis of depression", "aliases": ["mdd", "depressive"]},
    {"name": "schizophrenia"}]})


def metric(report, name, value, *, outcome, reported=None):
    """A measure of any metric, with its reported name."""
    measure = auc(report, 0.8, 0.7, 0.9, outcome=outcome)
    return {**measure, "normalized_metric": name, "original_metric": reported or name, "metric_label": reported or name,
            "normalized_value": value, "original_value": value}


class Declaring(unittest.TestCase):
    def test_a_name_alone_is_an_outcome_and_a_name_is_declared_once(self):
        self.assertEqual(normalise_synthesis_strategy({"outcomes": ["depression"]})["outcomes"],
                         [{"name": "depression", "definition": "", "aliases": []}])
        with self.assertRaisesRegex(ValueError, "declared twice"):
            normalise_synthesis_strategy({"outcomes": ["Depression", "depression"]})
        with self.assertRaisesRegex(ValueError, "needs a name"):
            normalise_synthesis_strategy({"outcomes": [{"definition": "no name"}]})
        with self.assertRaisesRegex(ValueError, "longer than"):
            normalise_synthesis_strategy({"outcomes": [{"name": "x", "definition": "d" * 1001}]})
        self.assertEqual(normalise_synthesis_strategy({"outcomes": [{"name": "x", "aliases": "a; b ;"}]})
                         ["outcomes"][0]["aliases"], ["a", "b"])

    def test_other_names_place_a_differently_worded_outcome(self):
        other = {"depression": ["mdd", "depressive"]}
        self.assertEqual(lexical_category("outcome", "MDD presence defined by PHQ-9 >= 10", ["depression"], other),
                         "depression")
        self.assertEqual(lexical_category("outcome", "depressive episode detection", ["depression"], other),
                         "depression")
        self.assertEqual(lexical_category("outcome", "biological sex", ["depression"], other), "biological sex")


class DefiningCategories(unittest.TestCase):
    """A named category may say what it means, and the harmoniser that reads meaning is told."""

    NAMES = {"comparison": ["Drug 2 mg per day vs placebo", "Drug vs placebo in specific patient groups"]}
    MEANT = {"comparison": {"Drug 2 mg per day vs placebo": "  standard dose,\n 12 weeks "}}

    def test_a_definition_is_kept_folded_and_only_for_a_named_category(self):
        strategy = normalise_synthesis_strategy({"categories": self.NAMES, "category_definitions": self.MEANT})
        self.assertEqual(strategy["category_definitions"],
                         {"comparison": {"Drug 2 mg per day vs placebo": "standard dose, 12 weeks"}})
        self.assertNotIn("category_definitions",
                         normalise_synthesis_strategy({"categories": self.NAMES, "category_definitions": {}}))
        for bad in ({"comparison": {"Another drug vs placebo": "x"}}, {"outcome": {"Drug 2 mg per day vs placebo": "x"}},
                    {"comparison": {"Drug 2 mg per day vs placebo": " "}}, {"comparison": ["x"]},
                    {"comparison": {"Drug 2 mg per day vs placebo": "d" * 1001}}):
            with self.subTest(bad=str(bad)[:40]), self.assertRaises(ValueError):
                normalise_synthesis_strategy({"categories": self.NAMES, "category_definitions": bad})

    def test_the_harmoniser_is_given_them_beside_the_outcomes_definitions(self):
        from kherad.agents.synthesis import outcomes
        strategy = normalise_synthesis_strategy({"categories": self.NAMES, "category_definitions": self.MEANT,
                                                 "outcomes": [{"name": "pain", "definition": "pain at rest"}]})
        self.assertEqual(outcomes.definitions(strategy),
                         {"Drug 2 mg per day vs placebo": "standard dose, 12 weeks", "pain": "pain at rest"})
        seen = {}

        def harmoniser(values, *, categories=None, context="", aliases=None, definitions=None):
            seen.update(definitions or {})
            return LexicalHarmoniser()(values, categories=categories)
        run([md("t1", -1.0, 0.5, outcome="pain")], strategy=strategy, harmoniser=harmoniser)
        self.assertIn("Drug 2 mg per day vs placebo", seen)


class OnlyTheDeclaredOutcomesAreGroups(unittest.TestCase):
    def test_other_outcomes_are_listed_apart_not_grouped(self):
        payload = run([auc("a", 0.80, 0.70, 0.90, outcome="depression screening"),
                       auc("b", 0.75, 0.65, 0.85, outcome="MDD presence"),
                       auc("c", 0.70, 0.60, 0.80, outcome="biological sex covariate")],
                      strategy=DECLARED, harmoniser=LexicalHarmoniser())
        self.assertEqual([(g["dimensions"]["outcome"], len(g["study_ids"])) for g in payload["groups"]],
                         [("depression", 2)])
        self.assertEqual([(f["report_id"], f["read_as"]) for f in payload["additional_findings"]],
                         [("c", "biological sex covariate")])
        self.assertIn("not one of the declared synthesis outcomes", payload["additional_findings"][0]["reason"])

    def test_every_declared_outcome_says_what_was_found_for_it_including_nothing(self):
        payload = run([auc("a", 0.80, 0.70, 0.90, outcome="depression")], strategy=DECLARED,
                      harmoniser=LexicalHarmoniser())
        self.assertEqual([(d["name"], d["studies"]) for d in payload["declared_outcomes"]],
                         [("depression", 1), ("schizophrenia", 0)])

    def test_a_study_with_no_number_is_narrative_only_for_a_declared_outcome(self):
        payload = run([auc("a", 0.80, 0.70, 0.90, outcome="depression")], strategy=DECLARED,
                      harmoniser=LexicalHarmoniser(),
                      studies={"n1": {"outcome": "schizophrenia detection"}, "n2": {"outcome": "cancer incidence"}})
        narrative = [g for g in payload["groups"] if g["analysis"]["status"] == "narrative"]
        self.assertEqual([(g["dimensions"]["outcome"], g["report_ids"]) for g in narrative], [("schizophrenia", ["n1"])])
        self.assertEqual([f["report_id"] for f in payload["additional_findings"]], ["n2"])

    def test_without_a_declaration_every_outcome_still_forms_groups_and_the_stage_says_so(self):
        payload = run([auc("a", 0.80, 0.70, 0.90, outcome="depression"),
                       auc("b", 0.70, 0.60, 0.80, outcome="cancer incidence")], harmoniser=LexicalHarmoniser())
        self.assertEqual(len(payload["groups"]), 2)
        stage = next(s for s in derive_workflow({"synthesis": payload}, [])["stages"] if s["key"] == "synthesis")
        self.assertTrue(any("Nothing chose the outcomes this synthesis is about: no model is configured" in w
                            for w in stage["warnings"]))

    def test_a_declared_outcome_no_study_reported_is_said_as_a_gap(self):
        payload = run([auc("a", 0.80, 0.70, 0.90, outcome="depression")], strategy=DECLARED,
                      harmoniser=LexicalHarmoniser())
        stage = next(s for s in derive_workflow({"synthesis": payload}, [])["stages"] if s["key"] == "synthesis")
        self.assertTrue(any("No included study reported schizophrenia" in w for w in stage["warnings"]))
        self.assertEqual([d["name"] for d in stage["metrics"]["declared_outcomes"]], ["depression", "schizophrenia"])


class KeptApart(unittest.TestCase):
    """Studies that reported one declared outcome and were each left in a group alone: said, with what differs."""

    PAIN = normalise_synthesis_strategy({"outcomes": [{"name": "pain"}], "subgroups": []})

    def stage(self, payload):
        return next(s for s in derive_workflow({"synthesis": payload}, [])["stages"] if s["key"] == "synthesis")

    def test_two_studies_at_two_time_points_are_said_to_be_apart_by_time_point(self):
        payload = run([md("a", -1.0, 0.4, timepoint="48 hours"), md("b", -0.5, 0.4, timepoint="7 days")],
                      strategy=self.PAIN, harmoniser=LexicalHarmoniser())
        [pain] = payload["declared_outcomes"]
        self.assertEqual(pain["kept_apart"], [{"metric": "mean_difference", "studies": 2,
                                               "by": {"time_horizon": ["1 week", "2 days"]}}])   # each duration in one spelling
        [warning] = [w for w in self.stage(payload)["warnings"] if "group of its own" in w]
        self.assertIn("by time point (pain; to treat them as one, declare the outcome's time window)", warning)

    def test_studies_pooled_together_are_not_said_to_be_apart(self):
        payload = run([md("a", -1.0, 0.4), md("b", -0.5, 0.4), md("c", -0.2, 0.4, timepoint="5 years")],
                      strategy=self.PAIN, harmoniser=LexicalHarmoniser())
        self.assertNotIn("kept_apart", payload["declared_outcomes"][0])
        self.assertFalse([w for w in self.stage(payload)["warnings"] if "group of its own" in w])

    def test_one_study_at_two_time_points_is_not_two_studies_apart(self):
        payload = run([md("a", -1.0, 0.4, timepoint="6 weeks"), md("a2", -0.5, 0.4, timepoint="12 months", study="a")],
                      strategy=self.PAIN, harmoniser=LexicalHarmoniser())
        self.assertNotIn("kept_apart", payload["declared_outcomes"][0])

    def test_a_declared_window_pools_them_and_the_warning_goes(self):
        strategy = normalise_synthesis_strategy({"outcomes": [{"name": "pain", "time_window": "longest"}], "subgroups": []})
        payload = run([md("a", -1.0, 0.4, timepoint="48 hours"), md("b", -0.5, 0.4, timepoint="7 days")],
                      strategy=strategy, harmoniser=LexicalHarmoniser())
        self.assertNotIn("kept_apart", payload["declared_outcomes"][0])


class ResultsNoSynthesisCanUse(unittest.TestCase):
    def test_training_performance_and_unrecognised_metrics_are_set_apart_declared_or_not(self):
        payload = run([auc("a", 0.80, 0.70, 0.90, outcome="depression"),
                       metric("b", "accuracy", 0.99, outcome="depression", reported="training accuracy"),
                       metric("c", "unrecognised:oob error rate", 0.12, outcome="depression", reported="oob error rate")],
                      harmoniser=LexicalHarmoniser())
        reasons = {f["report_id"]: f["reason"] for f in payload["additional_findings"]}
        self.assertIn("apparent performance on the training data", reasons["b"])
        self.assertIn("is not one the synthesis recognises", reasons["c"])
        self.assertEqual([g["dimensions"]["metric"] for g in payload["groups"]], ["auroc"])

    def test_a_study_that_trained_and_tested_is_not_apparent_performance(self):
        """Only the metric's own name decides: 'trained on the training set' describes the analysis."""
        measure = metric("a", "auroc", 0.8, outcome="depression", reported="AUROC")
        measure["labels"]["analysis"] = "model trained on the training set, evaluated on the held-out test set"
        self.assertIsNone(set_aside_reason(measure, "depression", set()))


if __name__ == "__main__":
    unittest.main()


class TimeWindows(unittest.TestCase):
    """A declared outcome's time window says which time points pool, as a Cochrane protocol pre-specifies them."""

    def strategy(self, window):
        return normalise_synthesis_strategy({"outcomes": [{"name": "pain", "time_window": window}], "subgroups": []})

    def test_a_window_is_a_range_or_the_longest_follow_up_and_nothing_else(self):
        self.assertEqual(self.strategy("3 to <5 years")["outcomes"][0]["time_window"],
                         {"from": 3.0, "to": 5.0, "unit": "years", "label": "3 to <5 years"})
        self.assertEqual(self.strategy({"from": 0, "to": 3, "unit": "year"})["outcomes"][0]["time_window"]["label"],
                         "0 to <3 years")
        self.assertEqual(self.strategy("end of follow-up")["outcomes"][0]["time_window"]["select"], "longest")
        self.assertNotIn("time_window", self.strategy("")["outcomes"][0])
        for bad in ("preschool age", {"from": 5, "to": 3, "unit": "years"}, {"from": 1, "to": 2, "unit": "fortnights"}):
            with self.assertRaisesRegex(ValueError, "'pain'.*time window"):
                self.strategy(bad)

    def test_a_window_stored_as_text_is_read_parsed(self):
        """Reviews created before creation normalised the strategy hold the window's text."""
        from kherad.agents.synthesis.outcomes import windows
        stored = {"outcomes": [{"name": "IQ", "time_window": "0 to <3 years"}, {"name": "pain", "time_window": "longest"}]}
        self.assertEqual(windows(stored)["IQ"]["label"], "0 to <3 years")
        self.assertEqual(windows(stored)["pain"]["select"], "longest")

    def test_time_points_inside_a_range_pool_and_one_outside_does_not(self):
        payload = run([md("a", 0.6, 0.3, timepoint="36 months chronological age"),
                       md("b", -0.1, 0.2, timepoint="4.5 years corrected age"),
                       md("c", 0.2, 0.2, timepoint="2 years corrected age")],
                      strategy=self.strategy("3 to <5 years"), harmoniser=LexicalHarmoniser())
        by_time = {g["dimensions"]["time_horizon"]: g["report_ids"] for g in payload["groups"]}
        self.assertEqual(by_time, {"3 to <5 years": ["a", "b"], "2 years": ["c"]})

    def test_longest_takes_each_studys_longest_follow_up_over_its_primary_result(self):
        early = {**md("a", -1.0, 0.4, timepoint="6 weeks"), "labels": {"outcome": "pain", "time_horizon": "6 weeks",
                                                                        "primary": True}}
        late = md("a2", -0.1, 0.4, timepoint="12 months", study="a")
        payload = run([early, late, md("b", -0.2, 0.4, timepoint="24 weeks")], strategy=self.strategy("longest"),
                      harmoniser=LexicalHarmoniser())
        [group] = payload["groups"]
        self.assertEqual(group["dimensions"]["time_horizon"], "longest follow-up")
        self.assertEqual(sorted(row["measure_id"] for row in group["analysis"]["forest"]), ["a2#1", "b#1"])
