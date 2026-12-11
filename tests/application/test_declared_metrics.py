"""A review declares the metrics its studies report; the synthesis then groups results on them.

The registry holds health and machine-learning measures. A converter's efficiency in per
cent or a latency in milliseconds matched nothing, was set aside as unrecognised, and a
review of them had a synthesis with no groups.
"""
from __future__ import annotations

import unittest

from kherad.agents.synthesis import SynthesisTool
from kherad.agents.synthesis.measures import measure_record
from kherad.application.policy import normalise_declared_metrics, normalise_synthesis_strategy
from kherad.domain.contracts import Action
from kherad.domain.evidence.metrics import canonical_metric, declared_metrics, field_metric, metric_of_key

METRICS = [{"name": "Peak efficiency", "unit": "%", "aliases": ["efficiency", "peak_efficiency"], "higher_is_better": True},
           {"name": "Precision", "unit": "mm"}]
KEY = "declared:peak_efficiency"


def measured(report, name, value, low, high, units="%"):
    record = measure_record(report_id=report, index=1, metric=canonical_metric(name), reported_metric=name, value=value,
                            units=units, low=low, high=high, evidence_span=f"{name} of {value}", verified=True,
                            origin="field", labels={"outcome": "conversion"})
    return {**record, "study_id": report}


def synthesis(strategy, allow=True):
    with declared_metrics(strategy.get("metrics")):
        measures = [measured("a", "Peak efficiency", 96.5, 96.0, 97.0), measured("b", "efficiency", 97.2, 96.8, 97.6),
                    measured("c", "peak_efficiency", 95.8, 95.0, 96.6), measured("d", "Peak efficiency", 0.97, 0.96, 0.98, "ratio"),
                    measured("e", "Power density", 4.2, 4.0, 4.4, "kW/L")]
    action = Action("synthesize_evidence", "evidence_synthesis", {
        "measures": measures, "allow_meta_analysis": allow, "strategy": strategy, "studies": {}})
    return SynthesisTool(None, None).execute({}, action).result["synthesis"]


class TheProtocolDeclaresThem(unittest.TestCase):
    def test_a_metric_is_a_name_and_whatever_else_the_review_says_of_it(self):
        strategy = normalise_synthesis_strategy({"metrics": [{"name": " Peak  efficiency ", "unit": "%", "aliases": ["efficiency", " "],
                                                              "higher_is_better": True, "lower": 0, "upper": 100}]})
        self.assertEqual(strategy["metrics"], [{"name": "Peak efficiency", "aliases": ["efficiency"], "unit": "%",
                                                "higher_is_better": True, "lower": 0.0, "upper": 100.0}])
        self.assertNotIn("metrics", normalise_synthesis_strategy({"metrics": []}))

    def test_what_cannot_be_a_metric_is_refused(self):
        for value, message in (("efficiency", "must be a list"), ([{"unit": "%"}], "needs a name"),
                               ([{"name": "a"}, {"name": "b", "aliases": ["A"]}], "declared twice"),
                               ([{"name": "a", "lower": 5, "upper": 1}], "below its upper"),
                               ([{"name": "a", "higher_is_better": "yes"}], "true or false")):
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, message):
                normalise_declared_metrics(value)


class ANameIsReadAsTheReviewDeclaredIt(unittest.TestCase):
    def test_declared_names_are_read_only_while_the_review_is_at_hand(self):
        self.assertIsNone(canonical_metric("Peak efficiency"))
        self.assertEqual(canonical_metric("precision").key, "ppv", "the registry's lenient reading, without a declaration")
        with declared_metrics(METRICS):
            self.assertEqual(canonical_metric("peak_efficiency").key, KEY)
            self.assertEqual(field_metric("Efficiency").label, "Peak efficiency (%)")
            self.assertEqual(canonical_metric("precision").key, "declared:precision", "a declared name is read first")
            self.assertEqual(canonical_metric("positive predictive value").key, "ppv")
            self.assertEqual(metric_of_key(KEY).unit, "%")
        self.assertIsNone(metric_of_key(KEY))


class TheSynthesisGroupsThem(unittest.TestCase):
    def group(self, payload, metric):
        return next(g for g in payload["groups"] if g["dimensions"]["metric"] == metric)

    def test_declared_results_form_a_group_and_pool_as_reported(self):
        payload = synthesis({"metrics": METRICS})
        found = self.group(payload, KEY)
        self.assertEqual(sorted(found["study_ids"]), ["a", "b", "c", "d"])
        analysis = found["analysis"]
        self.assertEqual((analysis["status"], analysis["metric_label"], analysis["pooling_scale"]),
                         ("pooled", "Peak efficiency (%)", "identity"))
        self.assertEqual(analysis["k_poolable"], 3, "the result in another unit is described, not pooled")
        self.assertTrue(95.8 < analysis["pooled"]["estimate"] < 97.2, analysis["pooled"])
        excluded = next(row for row in analysis["excluded"] if row["study_id"] == "d")
        self.assertTrue(any("reported in ratio, not the %" in reason for reason in excluded["reasons"]), excluded)

    def test_a_metric_nobody_declared_is_still_set_aside_and_named(self):
        payload = synthesis({"metrics": METRICS})
        self.assertFalse(any(g["dimensions"]["metric"].startswith("declared:power") for g in payload["groups"]))
        self.assertTrue(any("Power density" in str(f.get("reason")) or "power density" in str(f).lower()
                            for f in payload.get("additional_findings") or []), payload.get("additional_findings"))

    def test_without_a_declaration_nothing_is_grouped(self):
        payload = synthesis({})
        self.assertFalse(any(str(g["dimensions"]["metric"]).startswith("declared:") for g in payload["groups"]))


class TheRegistryDoesNotReadAnotherFieldsWordAsItsOwn(unittest.TestCase):
    def test_words_engineering_uses_for_other_things_name_no_health_metric(self):
        for name in ("cache hit rate", "selectivity", "hazard rate", "percentage improvement"):
            with self.subTest(name=name):
                self.assertIsNone(canonical_metric(name))
        for name, key in (("hazard ratio", "hazard_ratio"), ("HR", "hazard_ratio"), ("detection rate", "sensitivity"),
                          ("specificity", "specificity"), ("prevalence", "proportion")):
            with self.subTest(name=name):
                self.assertEqual(canonical_metric(name).key, key)

    def test_a_value_with_a_unit_that_is_not_per_cent_is_not_read_as_a_percentage(self):
        from kherad.domain.evidence.metrics import REGISTRY, unify_value
        accuracy = REGISTRY["accuracy"]
        self.assertAlmostEqual(unify_value(accuracy, 85).value, 0.85)
        self.assertAlmostEqual(unify_value(accuracy, 85, "%").value, 0.85)
        self.assertIsNone(unify_value(accuracy, 2, "mm"), "a positioning accuracy of 2 mm is not an accuracy of 0.02")


if __name__ == "__main__":
    unittest.main()
