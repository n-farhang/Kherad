"""The comparison tables: one row per study, every cell with its evidence, nothing silently dropped."""
from __future__ import annotations

import unittest

from kherad.agents.synthesis.tables import (
    NOT_REPORTED,
    UNVERIFIED,
    comparison_tables,
    results_table,
    risk_of_bias_tables,
    row_tables,
    study_characteristics,
    synthesis_summary,
)


def field(name, value, span="quote", valid=True, units=None):
    return {"field": name, "value": value, "evidence_span": span, "location": "results", "confidence": 0.9,
            "units": units, "verification": {"valid": valid}}


STATE = {
    "review_id": "rev-1",
    "review_config": {"extraction_schema": {"fields": ["population", "outcome", "metric", "metric_value",
                                                        "metric_value_se", "metric_value_ci_lower",
                                                        "metric_value_ci_upper", "sample_size", "device"]}},
    "records": {
        "10.1/a": {"title": "Wrist accelerometry and diabetes", "authors": ["Ada Lovelace", "B Babbage"],
                   "journal": "J Sleep", "publication_date": "2024-03-01"},
        "10.1/b": {"title": "Same study, second report", "authors": ["Ada Lovelace"], "journal": "J Sleep", "publication_date": "2025-01-01"},
        "10.1/c": {"title": "COPD from step counts", "authors": ["Grace Hopper"], "journal": "Chest", "year": "2023"},
    },
    "report_study_links": {"10.1/b": "10.1/a"},
    "extraction": {
        "10.1/a": {"extraction_form": "fields", "fields": [
            field("population", "adults 40-69"), field("outcome", "incident diabetes"), field("metric", "AUROC"),
            field("metric_value", 0.81), field("sample_size", 120, units="participants"),
            field("device", "wrist accelerometer", valid=False)]},
        "10.1/b": {"extraction_form": "fields", "fields": [field("metric_value_ci_lower", 0.7), field("metric_value_ci_upper", 0.9)]},
        "10.1/c": {"extraction_form": "relational", "fields": [field("population", "UK Biobank")], "structured": {
            "design": "cohort", "participants": {"n_analysed": 300, "population": "adults 60-78", "evidence_span": "300 adults"},
            "arms": [{"arm_id": "a1", "label": "steps model"}], "outcomes": [{"outcome_id": "o1", "name": "incident COPD", "kind": "time_to_event"}],
            "results": [{"outcome_id": "o1", "arm_id": "a1", "timepoint": "8 years", "n": 300,
                         "effect": {"metric": "HR", "value": 1.4, "ci_low": 1.1, "ci_high": 1.8, "p": 0.01},
                         "evidence_span": "HR 1.4 (95% CI 1.1 to 1.8)", "location": "Table 2"}]}},
        "10.1/old": {"withdrawn": True, "fields": [field("population", "should not appear")]},
    },
    "risk_of_bias": {
        "10.1/a": {"framework": "ai_prediction", "items": [
            {"domain": "data_leakage", "judgment": "low", "evidence_span": "held out", "rationale": "held-out set", "verification": {"valid": True}},
            {"domain": "validation", "judgment": "high", "evidence_span": "no external validation", "verification": {"valid": False}}],
            "final_adjudication": {"overall_judgment": "high", "reviewer": "Ada", "note": "adjudicated high", "automated": False,
                                   "domain_judgments": {"data_leakage": "unclear"}}},
        "10.1/c": {"framework": "ai_prediction", "items": [
            {"domain": "data_leakage", "judgment": "low", "evidence_span": "x", "verification": {"valid": True}},
            {"domain": "calibration", "judgment": "unclear", "evidence_span": "y", "verification": {"valid": True}}]},
    },
    "synthesis": {"method": "descriptive_quantitative", "groups": [
        {"group_id": "group-1", "comparable": False, "report_ids": ["10.1/a", "10.1/b"], "rationale": "differing dimensions",
         "dimensions": {"population": "adults 40-69", "outcome": "incident diabetes", "metric": "AUROC", "time_horizon": None}},
        {"group_id": "group-2", "comparable": True, "report_ids": ["10.1/c"], "rationale": "pooled",
         "dimensions": {"population": "adults 60-78", "outcome": "incident COPD", "metric": "HR", "time_horizon": "8 years"}}],
        "result": {"method": "descriptive_quantitative", "n": 2, "values": [
            {"report_id": "10.1/a", "normalized_value": 0.81, "standard_error": 0.05, "assumptions": ["derived from the interval"],
             "evidence_span": "AUROC 0.81 (0.71 to 0.91)"},
            {"report_id": "10.1/b", "normalized_value": 0.85, "standard_error": None, "assumptions": []}]}},
}


def row(table, row_id):
    return next(r for r in table["rows"] if r["id"] == row_id)


class StudyCharacteristics(unittest.TestCase):
    def test_one_row_per_study_with_its_reports_and_every_schema_field(self):
        table = study_characteristics(STATE)
        self.assertEqual(sorted(r["id"] for r in table["rows"]), ["10.1/a", "10.1/c"], "two reports of one study are one row; a withdrawn extraction is not a row")
        self.assertEqual([r["values"]["study"] for r in table["rows"]], sorted(r["values"]["study"] for r in table["rows"]),
                         "ordered by the name a reader cites")
        keys = [c["key"] for c in table["columns"]]
        for name in STATE["review_config"]["extraction_schema"]["fields"]:
            self.assertIn(name, keys)
        first = row(table, "10.1/a")
        self.assertEqual(first["values"]["reports"], "10.1/a; 10.1/b")
        self.assertEqual(first["values"]["study"], "Lovelace et al., 2024", "named as a reader cites it, not by its DOI")
        self.assertEqual(first["evidence"]["study"]["reports"], ["10.1/a", "10.1/b"])
        shown = [c["key"] for c in table["columns"] if not c.get("download_only")]
        self.assertEqual(shown[:2], ["study", "title"])
        for gone in ("first_author", "year", "journal"):
            self.assertNotIn(gone, keys, "the study's name carries its author and year; the journal told a reader nothing")
        self.assertEqual({c["key"] for c in table["columns"] if c.get("download_only")}, {"reports", "link"},
                         "the identifiers a row is traced by stay in the download")
        self.assertEqual(first["values"]["sample_size"], "120 participants")
        from kherad.agents.synthesis.tables import _field_value
        self.assertEqual(_field_value({"value": "40–69 years", "units": "years"}), "40–69 years", "a unit is not repeated")
        self.assertEqual(first["values"]["metric_value_ci_lower"], 0.7, "a field the second report supplied fills the study's row")

    def test_a_missing_value_says_so_and_an_unverified_one_is_flagged_not_dropped(self):
        first = row(study_characteristics(STATE), "10.1/a")
        self.assertIsNone(first["values"]["metric_value_se"]); self.assertEqual(first["flags"]["metric_value_se"], NOT_REPORTED)
        self.assertEqual(first["values"]["device"], "wrist accelerometer"); self.assertEqual(first["flags"]["device"], UNVERIFIED)
        self.assertEqual(first["evidence"]["population"]["span"], "quote")
        self.assertEqual(first["evidence"]["population"]["confidence"], 0.9)

    def test_a_relational_extraction_adds_design_participants_arms_and_outcomes(self):
        table = study_characteristics(STATE)
        keys = [c["key"] for c in table["columns"]]
        self.assertTrue({"design", "participants", "arms", "outcomes"} <= set(keys))
        copd = row(table, "10.1/c")["values"]
        self.assertEqual((copd["design"], copd["participants"], copd["arms"], copd["outcomes"]),
                         ("cohort", "adults 60-78 n = 300", "steps model", "incident COPD"))


class OneScalePerMetricColumn(unittest.TestCase):
    """A metric column shows every study on the metric's own scale, the way the synthesis reads it."""

    STATE = {"review_config": {"extraction_schema": {"fields": ["auroc", "auroc_se", "auroc_n", "metric", "metric_value",
                                                                "metric_value_ci_lower", "follow_up"]}},
             "records": {"s1": {"title": "One"}, "s2": {"title": "Two"}, "s3": {"title": "Three"}},
             "extraction": {
                 "s1": {"fields": [field("auroc", "85%"), field("auroc_se", 2.1), field("auroc_n", 120),
                                   field("metric", "AUROC"), field("metric_value", 81),
                                   field("metric_value_ci_lower", 80), field("follow_up", 12, units="months")]},
                 "s2": {"fields": [field("auroc", 0.82), field("metric", "accuracy"),
                                   field("metric_value", 94, units="%")]},
                 "s3": {"fields": [field("auroc", "0.9 (0.8 to 0.95)"), field("metric", "unheard-of score"),
                                   field("metric_value", 7)]}}}

    def test_percentages_and_proportions_become_one_scale_and_the_reported_value_is_kept(self):
        rows = {r["id"]: r for r in study_characteristics(self.STATE)["rows"]}
        self.assertEqual((rows["s1"]["values"]["auroc"], rows["s2"]["values"]["auroc"]), (0.85, 0.82))
        self.assertEqual(rows["s1"]["evidence"]["auroc"]["reported"], "85%")
        self.assertEqual(rows["s1"]["evidence"]["auroc"]["transformation"], "percentage to proportion")

    def test_a_generic_metric_value_is_read_on_the_metric_its_own_row_names(self):
        rows = {r["id"]: r for r in study_characteristics(self.STATE)["rows"]}
        self.assertEqual(rows["s1"]["values"]["metric_value"], 0.81, "a bare 81 AUROC can only be a percentage")
        self.assertTrue(rows["s1"]["evidence"]["metric_value"]["assumptions"], "and the reading is said")
        self.assertEqual(rows["s1"]["values"]["metric_value_ci_lower"], 0.8, "the bound on the value's own scale")
        self.assertEqual(rows["s2"]["values"]["metric_value"], 0.94)

    def test_what_cannot_be_put_on_the_scale_is_shown_as_reported_and_marked(self):
        rows = {r["id"]: r for r in study_characteristics(self.STATE)["rows"]}
        self.assertEqual((rows["s3"]["values"]["auroc"], rows["s3"]["flags"]["auroc"]), ("0.9 (0.8 to 0.95)", "not_unified"))
        self.assertEqual(rows["s3"]["values"]["metric_value"], 7, "an unknown metric is not guessed at")
        self.assertNotIn("metric_value", rows["s3"]["flags"])
        self.assertEqual(rows["s1"]["values"]["follow_up"], "12 months", "a column that is not a metric is untouched")
        self.assertEqual((rows["s1"]["values"]["auroc_se"], rows["s1"]["values"]["auroc_n"]), (2.1, 120),
                         "a metric's SE and n are about the value, not values on its scale")
        self.assertNotIn("auroc_n", rows["s1"]["flags"])

    def test_a_metric_column_says_its_scale(self):
        labels = {c["key"]: c["label"] for c in study_characteristics(self.STATE)["columns"]}
        self.assertEqual(labels["auroc"], "auroc (AUROC / c-statistic, 0-1)")
        self.assertEqual(labels["metric_value"], "metric value (on each study's metric's scale)")
        self.assertEqual(labels["auroc_se"], "auroc se")


class Results(unittest.TestCase):
    def test_flat_form_rows_one_per_report_with_derived_precision_from_the_synthesis(self):
        table = results_table(STATE)
        rows = {r["id"]: r for r in table["rows"]}
        a = rows["10.1/a:10.1/a"]
        self.assertEqual((a["values"]["metric"], a["values"]["value"], a["values"]["n"]), ("AUROC", 0.81, "120 participants"))
        self.assertEqual(a["values"]["se"], 0.05, "the synthesis derived a standard error the paper did not give")
        self.assertIn("derived from the interval", a["evidence"]["se"]["location"])
        b = rows["10.1/a:10.1/b"]
        self.assertEqual(b["values"]["ci"], "0.7 to 0.9")
        self.assertEqual(b["flags"]["value"], NOT_REPORTED)

    def test_relational_form_rows_one_per_result(self):
        row = next(r for r in results_table(STATE)["rows"] if r["id"].startswith("10.1/c"))
        v = row["values"]
        self.assertEqual((v["outcome"], v["comparison"], v["timepoint"], v["metric"], v["value"], v["ci"], v["p"], v["n"]),
                         ("incident COPD", "steps model", "8 years", "HR", 1.4, "1.1 to 1.8", 0.01, 300))
        self.assertEqual(row["evidence"]["value"]["span"], "HR 1.4 (95% CI 1.1 to 1.8)")
        self.assertEqual(row["flags"].get("events"), NOT_REPORTED)


class RiskOfBias(unittest.TestCase):
    def test_one_column_per_domain_and_the_reviewer_s_judgement_where_adjudicated(self):
        [table] = risk_of_bias_tables(STATE)
        keys = [c["key"] for c in table["columns"]]
        self.assertEqual(keys[5:], ["data_leakage", "validation", "overfitting", "outcome_definition", "calibration",
                                    "generalizability", "reporting"], "the instrument's own domains, in its order")
        self.assertEqual((table["key"], table["title"]), ("risk_of_bias_ai_prediction",
                                                          "Risk of bias — Adapted from PROBAST / PROBAST-AI — prediction models"))
        a, c = table["rows"]
        self.assertEqual((a["values"]["overall"], a["values"]["adjudicated_by"], a["values"]["note"]), ("high", "Ada", "adjudicated high"))
        self.assertEqual(a["values"]["data_leakage"], "unclear", "a domain the reviewer adjudicated shows their judgement")
        self.assertTrue(a["evidence"]["data_leakage"]["adjudicated"])
        self.assertEqual(a["flags"]["validation"], UNVERIFIED)
        self.assertEqual(c["values"]["overall"], "unclear", "no adjudication: the worst domain")
        self.assertIsNone(c["values"]["adjudicated_by"])
        self.assertEqual(c["flags"]["validation"], NOT_REPORTED)


    def test_each_instrument_is_its_own_table_and_lists_every_report(self):
        two = {**STATE, "risk_of_bias": {
            "10.1/a": {"framework": "ai_prediction", "not_applicable": [], "assessments": {
                "ai_prediction": {"framework": "ai_prediction", "items": [
                    {"domain": "validation", "judgment": "high", "evidence_span": "no external validation",
                     "verification": {"valid": True}}]},
                "diagnostic_prediction": {"framework": "diagnostic_prediction", "items": [
                    {"domain": "reference_standard", "judgment": "low", "evidence_span": "clinician diagnosis",
                     "verification": {"valid": True}}]}}},
            "10.1/c": {"framework": "ai_prediction", "not_applicable": ["diagnostic_prediction"], "items": [
                {"domain": "calibration", "judgment": "unclear", "evidence_span": "y", "verification": {"valid": True}}]}}}
        # In catalogue order, the same in every review: RoB 2, ROBINS-I, QUADAS-2, ROBIS, PROBAST.
        diagnostic, prediction = risk_of_bias_tables(two)
        self.assertEqual((diagnostic["key"], prediction["key"]), ("risk_of_bias_diagnostic_prediction", "risk_of_bias_ai_prediction"))
        self.assertNotIn("reference_standard", [c["key"] for c in prediction["columns"]])
        self.assertEqual([r["id"] for r in diagnostic["rows"]], ["10.1/a", "10.1/c"])
        a, c = diagnostic["rows"]
        self.assertEqual((a["values"]["overall"], a["values"]["reference_standard"]), ("low", "low"))
        self.assertEqual((c["values"]["overall"], c["values"]["reference_standard"]), ("not applicable", "—"))


class SynthesisSummary(unittest.TestCase):
    def test_each_risk_of_bias_instrument_has_its_own_column(self):
        table = synthesis_summary(STATE)
        self.assertEqual(table["columns"][-1], {"key": "high_risk_ai_prediction",
                                                "label": "High risk of bias — PROBAST (adapted)"})
        g1, g2 = table["rows"]
        self.assertEqual(g1["values"]["high_risk_ai_prediction"], "1 of 1", "10.1/a adjudicated high; 10.1/b not assessed")
        self.assertEqual(g2["values"]["high_risk_ai_prediction"], "0 of 1 (1 not yet adjudicated)",
                         "10.1/c assessed, never adjudicated: judged on its worst domain, and said to be provisional")

    def test_one_row_per_group_with_studies_and_descriptive_statistics(self):
        table = synthesis_summary(STATE)
        g1, g2 = table["rows"]
        self.assertEqual(g1["values"]["studies"], "10.1/a", "two reports of one study count once")
        self.assertEqual((g1["values"]["n_measures"], g1["values"]["min"], g1["values"]["max"], g1["values"]["median"]), (2, 0.81, 0.85, 0.83))
        self.assertNotIn("mean", g1["values"], "an unweighted mean of estimates is not a synthesis")
        self.assertEqual(g1["values"]["comparable"], "no"); self.assertEqual(g1["flags"]["time_horizon"], NOT_REPORTED)
        self.assertEqual(g2["values"]["comparable"], "yes"); self.assertEqual(g2["flags"]["n_measures"], NOT_REPORTED)
        self.assertIn("descriptive_quantitative", table["description"])


class Everything(unittest.TestCase):
    def test_all_four_tables_are_pure_and_keyed(self):
        payload = comparison_tables(STATE)
        self.assertEqual([t["key"] for t in payload["tables"]],
                         ["studies", "results", "risk_of_bias_ai_prediction", "synthesis"])
        self.assertEqual(payload["review_id"], "rev-1"); self.assertEqual(payload["studies"], 2)
        self.assertEqual(comparison_tables(STATE), payload, "a pure function of the state")
        empty = comparison_tables({"review_id": "x"})
        self.assertTrue(all(t["rows"] == [] for t in empty["tables"]))


class AGroupThatRepeatsIsATableOfItsRows(unittest.TestCase):
    """A paper's six parameters were stored as six rows and appeared in no table and no download."""

    def state(self):
        def cell(value, span, valid=True, units=None):
            return {"value": value, "units": units, "evidence_span": span, "verification": {"valid": valid}}
        rows = [{"Parameter value": cell(36, "CFR was 36%", units="%"), "Parameter class": {"value": "Severity", "coded": True}},
                {"Parameter value": cell(50, "a rate of 50%", valid=False), "Parameter class": {"value": None, "coded": True}}]
        return {"review_id": "rev-1",
                "review_config": {"extraction_schema": {"fields": ["Parameter class", "Parameter value", "Deaths"],
                                                        "groups": {"Parameters": ["Parameter class", "Parameter value"],
                                                                   "Outbreaks": ["Deaths"]}}},
                "records": {"10.1/a": {"title": "Lassa in Edo", "authors": ["Ada Lovelace"], "publication_date": "2024-03-01"}},
                "extraction": {"10.1/a": {"fields": [], "rows": {"Parameters": rows, "Outbreaks": []}},
                               "10.1/b": {"fields": [], "withdrawn": True, "rows": {"Parameters": rows}}}}

    def test_one_line_per_row_with_its_quote_and_a_chosen_value_said_to_be_chosen(self):
        (table,) = row_tables(self.state())
        self.assertEqual((table["key"], len(table["rows"])), ("rows_parameters", 2), "no table for a group with no row")
        self.assertEqual([c["key"] for c in table["columns"]][:4], ["study", "row", "Parameter class", "Parameter value"])
        first, second = table["rows"]
        self.assertEqual((first["values"]["row"], first["values"]["Parameter value"], first["values"]["Parameter class"]),
                         (1, "36 %", "Severity"))
        self.assertEqual(first["evidence"]["Parameter value"]["span"], "CFR was 36%")
        self.assertEqual(first["evidence"]["Parameter class"], {"chosen": True})
        self.assertEqual({k: v for k, v in second["flags"].items() if k != "link"},
                         {"Parameter value": UNVERIFIED, "Parameter class": NOT_REPORTED})
        self.assertIn("rows_parameters", [t["key"] for t in comparison_tables(self.state())["tables"]])


if __name__ == "__main__":
    unittest.main()
