"""The statistics a synthesis rests on, checked against published numbers.

Every expected value here comes from a source a reviewer can look up: metafor's
analysis of the BCG vaccine trials (Viechtbauer 2010), the worked examples in
Debray et al. (Stat Methods Med Res 2019) and the Cochrane Handbook ch. 6, and
Wan et al.'s (2014) table of eta(n). A formula that drifts from them is wrong,
however plausible its output looks.
"""
from __future__ import annotations

import math
import unittest

from kherad.domain.evidence.conversions import (
    Table2x2,
    auc_from_counts,
    diagnostic_measures,
    hedges_g,
    log_odds_ratio,
    mean_sd_from_quantiles,
    se_from_interval,
    se_from_p,
    smd_to_log_odds_ratio,
)
from kherad.domain.evidence.distributions import chi2_sf, t_quantile
from kherad.domain.evidence.horizons import horizon_label
from kherad.domain.evidence.meta_analysis import describe, leave_one_out, pool, subgroup_difference
from kherad.domain.evidence.metrics import REGISTRY, canonical_metric, field_metric, metric_key, unify_value
from tests.support.bcg import bcg_log_rr


class Distributions(unittest.TestCase):
    def test_t_and_chi_squared_match_their_tables(self):
        self.assertAlmostEqual(t_quantile(0.975, 1), 12.7062, places=4)
        self.assertAlmostEqual(t_quantile(0.975, 12), 2.1788, places=4)
        # The Handbook's divisor for a group mean's 95% CI with n = 25 (§6.5.2.2).
        self.assertAlmostEqual(2 * t_quantile(0.975, 24), 4.128, places=3)
        self.assertAlmostEqual(chi2_sf(3.841459, 1), 0.05, places=6)
        self.assertAlmostEqual(chi2_sf(18.307, 10), 0.05, places=4)


class Pooling(unittest.TestCase):
    """metafor::rma(measure = "RR") on dat.bcg."""

    def test_reml_reproduces_metafor(self):
        result = pool(bcg_log_rr(), tau2_estimator="REML", hksj=False)
        self.assertAlmostEqual(result.estimate, -0.7145, places=4)
        self.assertAlmostEqual(result.se, 0.1798, places=4)
        self.assertAlmostEqual(result.tau2, 0.3132, places=4)
        self.assertAlmostEqual(result.q, 152.2330, places=3)
        self.assertEqual(result.df, 12)

    def test_dersimonian_laird_reproduces_metafor(self):
        result = pool(bcg_log_rr(), tau2_estimator="DL", hksj=False)
        self.assertAlmostEqual(result.tau2, 0.3088, places=4)
        self.assertAlmostEqual(result.estimate, -0.7141, places=4)

    def test_hksj_is_never_narrower_than_the_standard_interval(self):
        standard = pool(bcg_log_rr(), hksj=False)
        adjusted = pool(bcg_log_rr(), hksj=True)
        self.assertGreaterEqual(adjusted.ci[1] - adjusted.ci[0], standard.ci[1] - standard.ci[0])
        uneven = pool([(0.0, 0.1), (1.0, 0.1), (0.5, 0.6)], hksj=True)
        self.assertGreater(uneven.tau2, 0)
        self.assertTrue(any("truncated to 1" in note for note in uneven.notes))

    def test_hksj_needs_more_than_two_studies_and_some_heterogeneity(self):
        """RevMan's rule (Cochrane Handbook v6.5 §10.10.4.4): two agreeing trials are not 'no evidence'."""
        two = pool([(math.log(0.60), 0.15), (math.log(0.62), 0.16)], hksj=True)
        self.assertEqual(two.interval_method, "Wald (normal)")
        self.assertLess(math.exp(two.ci[1]), 1.0)
        self.assertTrue(any("more than two studies" in note for note in two.notes))
        homogeneous = pool([(0.10, 0.2), (0.11, 0.2), (0.09, 0.2)], hksj=True)
        self.assertEqual(homogeneous.tau2, 0.0)
        self.assertEqual(homogeneous.interval_method, "Wald (normal)")
        self.assertIn("Hartung", pool(bcg_log_rr(), hksj=True).interval_method)

    def test_the_prediction_interval_needs_three_studies_and_uses_t_on_k_minus_2(self):
        self.assertIsNone(pool([(0.1, 0.1), (0.3, 0.1)]).prediction_interval)
        result = pool(bcg_log_rr())
        half = t_quantile(0.975, 11) * math.sqrt(result.tau2 + pool(bcg_log_rr(), hksj=False).se ** 2)
        self.assertAlmostEqual(result.prediction_interval[1] - result.estimate, half, places=9)

    def test_fixed_effect_weights_are_inverse_variance(self):
        result = pool([(1.0, 1.0), (2.0, 0.5)], random_effects=False)
        self.assertAlmostEqual(result.estimate, (1 * 1 + 2 * 4) / 5)
        self.assertEqual([round(w) for w in result.weights_percent], [20, 80])

    def test_one_study_is_not_a_meta_analysis(self):
        with self.assertRaises(ValueError):
            pool([(0.1, 0.1)])

    def test_the_subgroup_test_compares_subgroup_estimates(self):
        test = subgroup_difference({"a": (0.0, 0.1), "b": (0.5, 0.1)})
        self.assertAlmostEqual(test["q_between"], 12.5)
        self.assertEqual(test["df"], 1)
        self.assertLess(test["p_value"], 0.001)
        self.assertIsNone(subgroup_difference({"a": (0.0, 0.1)}))

    def test_leave_one_out_drops_each_study_once(self):
        rows = leave_one_out(bcg_log_rr()[:4], ["a", "b", "c", "d"])
        self.assertEqual([r["omitted"] for r in rows], ["a", "b", "c", "d"])

    def test_a_description_reports_spread_not_an_unweighted_mean(self):
        summary = describe([0.6, 0.7, 0.8, 0.9], null=0.5)
        self.assertEqual((summary["k"], summary["median"], summary["min"], summary["max"]), (4, 0.75, 0.6, 0.9))
        self.assertNotIn("mean", summary)
        self.assertEqual(summary["direction"]["above_null"], 4)


class Conversions(unittest.TestCase):
    def test_debray_c_statistic_from_event_counts(self):
        derived = auc_from_counts(0.67, 90, 843)
        self.assertAlmostEqual(derived.value, 0.708, places=3)
        self.assertAlmostEqual(derived.se, 0.134, places=3)

    def test_handbook_standard_error_from_a_p_value(self):
        derived = se_from_p(0.03, 0.008)
        self.assertAlmostEqual(0.03 / derived.se, 2.652, places=3)
        self.assertAlmostEqual(derived.se, 0.0113, places=4)

    def test_an_interval_is_divided_on_the_pooling_scale(self):
        odds = se_from_interval(REGISTRY["odds_ratio"], 0.32, 1.04)
        self.assertAlmostEqual(odds.se, (math.log(1.04) - math.log(0.32)) / 3.919928, places=6)
        auc = se_from_interval(REGISTRY["auroc"], 0.57, 0.76)
        logit = lambda p: math.log(p / (1 - p))  # noqa: E731
        self.assertAlmostEqual(auc.se, (logit(0.76) - logit(0.57)) / 3.919928, places=6)
        self.assertIsNone(se_from_interval(REGISTRY["auroc"], 0.9, 1.0), "a bound at 1 has no logit")

    def test_wan_eta_matches_the_published_table(self):
        # Wan's closed form approximates the table's exact expected values to
        # within about 0.005 at the smallest n, and converges as n grows.
        for n, eta in ((5, 0.990), (41, 1.303)):
            derived = mean_sd_from_quantiles(n, 0.0, q1=-0.5, q3=0.5)
            self.assertAlmostEqual(1 / derived.se, eta, delta=0.005)

    def test_luo_mean_from_a_median_and_range(self):
        derived = mean_sd_from_quantiles(100, 10.0, minimum=0.0, maximum=30.0)
        w = 4 / (4 + 100 ** 0.75)
        self.assertAlmostEqual(derived.value, w * 15 + (1 - w) * 10)

    def test_two_by_two_tables(self):
        odds = log_odds_ratio(10, 100, 20, 100)
        self.assertAlmostEqual(odds.value, math.log((10 * 80) / (90 * 20)))
        self.assertAlmostEqual(odds.se, math.sqrt(1 / 10 + 1 / 90 + 1 / 20 + 1 / 80))
        zero = log_odds_ratio(0, 50, 5, 50)
        self.assertTrue(zero.assumptions and "0.5 added" in zero.assumptions[0])
        self.assertIsNone(log_odds_ratio(0, 50, 0, 50), "a double-zero study says nothing about the contrast")

    def test_hedges_g_carries_its_small_sample_correction(self):
        g = hedges_g(10, 2, 20, 8, 2, 20)
        self.assertAlmostEqual(g.value, 1.0 * (1 - 3 / (4 * 40 - 9)))

    def test_a_confusion_matrix_determines_every_accuracy_measure(self):
        measures = diagnostic_measures(Table2x2(tp=40, fp=10, fn=5, tn=45))
        self.assertAlmostEqual(measures["sensitivity"].value, math.log(40 / 5))
        self.assertAlmostEqual(measures["specificity"].se, math.sqrt(1 / 45 + 1 / 10))
        self.assertAlmostEqual(measures["diagnostic_odds_ratio"].value, math.log(40 * 45 / (10 * 5)))

    def test_chinn_smd_to_log_odds(self):
        self.assertAlmostEqual(smd_to_log_odds_ratio(0.5, 0.1).value, 0.5 * math.pi / math.sqrt(3))


class Metrics(unittest.TestCase):
    """One quantity, whatever the paper called it."""

    def test_the_names_papers_use_read_as_one_metric(self):
        cases = {
            "auroc": ["AUC", "AUROC", "ROC AUC", "Area Under the ROC Curve", "c-statistic",
                      "area under the receiver operating characteristic curve (AUC)"],
            "balanced_accuracy": ["Unweighted Average Recall UAR", "balanced accuracy"],
            "sensitivity": ["recall", "Sensitivity", "true positive rate"],
            "ppv": ["precision", "positive predictive value", "PPV"],
            "odds_ratio": ["OR", "aOR", "odds ratio", "adjusted odds ratio"],
            "diagnostic_odds_ratio": ["diagnostic odds ratio"],
            "risk_ratio": ["relative risk", "RR"],
            "hazard_ratio": ["HR", "adjusted hazard ratio"],
            "auprc": ["AUPRC", "area under the precision-recall curve", "average precision"],
            "f1": ["F1", "F1-score", "F-measure"],
            "standardised_mean_difference": ["SMD", "Hedges' g", "Cohen's d"],
            "rmse": ["RMSE", "root mean squared error"],
        }
        for key, names in cases.items():
            for name in names:
                with self.subTest(name=name):
                    self.assertEqual(canonical_metric(name).key, key)

    def test_an_unknown_metric_is_never_guessed(self):
        self.assertIsNone(canonical_metric("Jaccard Coefficient"), "a coefficient is not a regression coefficient")
        self.assertEqual(metric_key("Jaccard Coefficient"), "unrecognised:jaccard coefficient")
        for name in ("unheard-of score", "proof score", "self-score"):
            self.assertIsNone(canonical_metric(name), f"{name!r} ends in 'f score' but is not an F1")
        self.assertEqual(canonical_metric("F score").key, "f1")

    def test_a_field_name_is_read_strictly(self):
        self.assertEqual(field_metric("AUROC").key, "auroc")
        self.assertEqual(field_metric("hazard_ratio").key, "hazard_ratio")
        self.assertIsNone(field_metric("risk_factor_or_exposure"), "contains 'or', is not an odds ratio")
        self.assertIsNone(field_metric("sample_size"))

    def test_a_percentage_becomes_a_proportion_once_and_visibly(self):
        accuracy = REGISTRY["accuracy"]
        self.assertEqual(unify_value(accuracy, 94, "%").value, 0.94)
        unlabelled = unify_value(accuracy, 85.1, None)
        self.assertAlmostEqual(unlabelled.value, 0.851)
        self.assertTrue(unlabelled.assumptions)
        self.assertEqual(unify_value(accuracy, 0.84, None).value, 0.84)
        self.assertIsNone(unify_value(accuracy, 140, None), "not a proportion on any scale")
        self.assertIsNone(unify_value(REGISTRY["odds_ratio"], -0.2, None))


class Horizons(unittest.TestCase):
    def test_one_duration_in_any_unit_is_one_horizon(self):
        self.assertEqual({horizon_label(x) for x in ("24 h", "24 hours", "1 day", "one day")}, {"1 day"})
        self.assertEqual(horizon_label("12 months"), horizon_label("1 year"))
        self.assertEqual(horizon_label("10-year"), "10 years")
        self.assertNotEqual(horizon_label("12 months"), horizon_label("12 weeks"))
        self.assertEqual(horizon_label("cross-sectional"), "cross-sectional")
        self.assertEqual(horizon_label("December 21st – March 21st"), "december 21st march 21st",
                         "not a duration: its words are kept, folded")


if __name__ == "__main__":
    unittest.main()
