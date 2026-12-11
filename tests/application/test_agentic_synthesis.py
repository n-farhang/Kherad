"""Synthesis and reporting through the orchestrator: measures, groups, the pooling guard and the report."""
import math
import unittest

from kherad.agents.reporting import ReportingTool, build_evidence_table, reconcile_prisma
from kherad.agents.synthesis import SynthesisAgent, SynthesisTool
from kherad.agents.synthesis.measures import Z95, dimension_value, field_measures
from kherad.application.orchestrator import Orchestrator
from kherad.domain.contracts import Action, HumanDecision
from kherad.infrastructure.store import ReviewStateStore


class SynthesisTests(unittest.TestCase):
    def test_valid_pool_and_provenance(self):
        measures = [
            {"report_id": "r1", "field": "auc", "original_value": .8, "original_metric": "AUROC", "normalized_value": .8, "normalized_metric": "AUROC", "units": None, "transformation": "identity", "assumptions": [], "evidence_span": "AUROC 0.8", "source_location": "p2", "standard_error": .05},
            {"report_id": "r2", "field": "auc", "original_value": .9, "original_metric": "AUROC", "normalized_value": .9, "normalized_metric": "AUROC", "units": None, "transformation": "identity", "assumptions": [], "evidence_span": "AUROC 0.9", "source_location": "p3", "standard_error": .04},
        ]
        store = ReviewStateStore(":memory:")
        store.create("syn", 1, {"status": "running"})
        runner = Orchestrator("syn", store, SynthesisAgent(measures, {"r1": {"population": "adults", "outcome": "mortality", "metric": "AUROC", "time_horizon": "1y"}, "r2": {"population": "adults", "outcome": "mortality", "metric": "AUROC", "time_horizon": "1y"}}, allow_meta_analysis=True), {"evidence_synthesis": SynthesisTool()})
        self.assertEqual(runner.run()["synthesis"]["method"], "meta-analysis")
        runner.approve_human(HumanDecision(True, "reviewer", "approved"))
        self.assertEqual(store.get_state("syn")["status"], "completed")
        self.assertEqual(store.reconstruct_state("syn"), store.get_state("syn"))

    def test_incompatible_metrics_are_not_pooled(self):
        first = {"report_id": "r1", "field": "x", "original_value": 1, "original_metric": "AUROC", "normalized_value": 1, "normalized_metric": "AUROC", "units": None, "transformation": "identity", "assumptions": [], "evidence_span": "a", "standard_error": .1}
        second = {**first, "report_id": "r2", "original_metric": "F1", "normalized_metric": "F1", "evidence_span": "b"}
        observation = SynthesisTool().execute({}, type("Action", (), {"input": {"measures": [first, second], "studies": {}}})())
        self.assertEqual(observation.result["synthesis"]["method"], "descriptive_quantitative")

    def test_prisma_reconciliation_and_tables(self):
        state = {"prisma": {"records_identified": 5, "unique_records": 4, "duplicate_occurrences": 1, "records_screened": 4, "title_abstract_excluded": 2, "records_requiring_full_text": 2, "reports_assessed": 2, "reports_excluded": 1, "studies_included": 1}, "extraction": {"r1": {"fields": [{"field": "outcome"}]}}, "risk_of_bias": {"r1": {"framework": "observational"}}, "synthesis_groups": [{"group_id": "group-1", "report_ids": ["r1"]}]}
        self.assertEqual(reconcile_prisma(state), [])
        self.assertEqual(build_evidence_table(state)[0]["synthesis_group"], "group-1")

    def test_reporting_agent_generates_traceable_report(self):
        state = {"status": "completed", "search": {}, "retrieval": {}, "screening": {}, "fulltext_eligibility": {}, "extraction": {}, "risk_of_bias": {}, "synthesis": {}, "prisma_report": {}, "criteria_approved": True, "search_sufficient": True, "deduplicated": True, "screening_complete": True, "fulltext_complete": True, "risk_bias_complete": True, "synthesis_approved": True, "report_approved": True, "prisma": {"records_identified": 1, "unique_records": 1, "duplicate_occurrences": 0, "records_screened": 1, "title_abstract_excluded": 0, "records_requiring_full_text": 1, "reports_assessed": 1, "reports_excluded": 0, "studies_included": 1}}
        action = Action("generate_prisma_report", "prisma_reporting", {"events": []})
        report = ReportingTool().execute(state, action)
        self.assertEqual(report.result["report"]["reconciliation_errors"], [])


if __name__ == "__main__":
    unittest.main()


class DerivingAStandardErrorFromAnInterval(unittest.TestCase):
    """Papers print intervals, not standard errors.

    Requiring a standard error left a synthesis with one measure out of five
    when four had reported their precision perfectly well, as a 95% interval.
    An AUROC is bounded, so its interval is converted on the logit scale, where
    it is symmetric (Debray et al. 2019), not on the scale it was printed on.
    """

    @staticmethod
    def _fields(**values):
        return {name: {"value": value, "evidence_span": f"AUC {value}"} for name, value in values.items()}

    @staticmethod
    def _one(fields):
        found = field_measures(fields, "r1")
        return found[0] if found else None

    def test_a_reported_standard_error_is_carried_to_the_logit_by_the_delta_method(self):
        measure = self._one(self._fields(auc=0.80, auc_se=0.01))
        self.assertAlmostEqual(measure["standard_error"], 0.01 / (0.8 * 0.2))
        self.assertEqual(measure["se_source"], "reported, delta method")

    def test_an_interval_is_converted_on_the_logit_scale_and_the_assumption_recorded(self):
        measure = self._one(self._fields(auc=0.67, auc_ci_lower=0.57, auc_ci_upper=0.76))
        logit = lambda p: math.log(p / (1 - p))  # noqa: E731
        self.assertAlmostEqual(measure["standard_error"], (logit(0.76) - logit(0.57)) / (2 * Z95))
        self.assertAlmostEqual(measure["pooled_value"], logit(0.67))
        self.assertEqual(measure["reported_interval"], [0.57, 0.76])
        self.assertEqual((measure["lower_ci"], measure["upper_ci"]), (0.57, 0.76))
        self.assertIn("symmetric on the logit scale", measure["assumptions"][0])

    def test_a_reported_error_is_preferred_over_a_converted_one(self):
        measure = self._one(self._fields(auc=0.80, auc_se=0.02, auc_ci_lower=0.10, auc_ci_upper=0.90))
        self.assertAlmostEqual(measure["standard_error"], 0.02 / 0.16)

    def test_an_estimate_without_usable_uncertainty_is_described_but_not_poolable(self):
        for fields in (self._fields(auc=0.8),
                       self._fields(auc=0.8, auc_ci_lower=0.9, auc_ci_upper=0.9),
                       self._fields(auc=0.8, auc_ci_lower=0.9, auc_ci_upper=0.5)):
            with self.subTest(fields=sorted(fields)):
                measure = self._one(fields)
                self.assertIsNone(measure["standard_error"])
                self.assertTrue(measure["exclusions"])
        for fields in (self._fields(auc_se=0.1), self._fields(auc="0.93 for the extended model", auc_se=0.05)):
            with self.subTest(fields=sorted(fields)):
                self.assertIsNone(self._one(fields), "no number, no measure")


class ADimensionCarriesItsUnit(unittest.TestCase):
    """A follow-up length is a number and a unit, not a number.

    The extractor records 12 with units "months" and 8.5 with units "years".
    Reading the value alone lost the unit twice: the page showed a bare 12, and
    grouping compared 12 months against 12 weeks and found them equal.
    """

    def test_the_unit_is_appended_when_the_value_does_not_carry_it(self):
        self.assertEqual(dimension_value({"value": 12, "units": "months"}), "12 months")
        self.assertEqual(dimension_value({"value": 8.5, "units": "years"}), "8.5 years")

    def test_a_unit_already_in_the_value_is_not_repeated(self):
        self.assertEqual(dimension_value({"value": "12 weeks", "units": "weeks"}), "12 weeks")
        # The value uses the singular; a plain substring test appended anyway
        # and produced "12-week weeks".
        self.assertEqual(dimension_value({"value": "12-week", "units": "weeks"}), "12-week")
        self.assertEqual(dimension_value({"value": "1 week", "units": "weeks"}), "1 week")

    def test_a_unit_that_only_looks_contained_is_still_appended(self):
        self.assertEqual(dimension_value({"value": "24", "units": "months"}), "24 months")
        self.assertEqual(dimension_value({"value": "biweekly", "units": "days"}), "biweekly days")

    def test_a_value_without_a_unit_is_left_alone(self):
        self.assertEqual(dimension_value({"value": "1 week", "units": None}), "1 week")

    def test_nothing_reported_is_still_nothing(self):
        self.assertIsNone(dimension_value({"value": None, "units": "months"}))
        self.assertIsNone(dimension_value(None))

    def test_the_same_number_in_different_units_no_longer_groups_together(self):
        from kherad.agents.synthesis.tool import group_evidence

        studies = {
            "s1": {"population": "adults", "outcome": "COPD", "metric": "AUROC",
                   "time_horizon": dimension_value({"value": 12, "units": "months"})},
            "s2": {"population": "adults", "outcome": "COPD", "metric": "AUROC",
                   "time_horizon": dimension_value({"value": 12, "units": "weeks"})},
        }
        self.assertEqual(len(group_evidence(studies)), 2)
