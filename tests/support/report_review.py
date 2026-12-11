"""A finished review's state and counts, for tests of what is written about it."""
from __future__ import annotations

import math

from kherad.agents.synthesis import SynthesisTool
from kherad.domain.contracts import Action


def logit(p: float) -> float:
    return math.log(p / (1 - p))


def auc(report: str, value: float, low: float, high: float, metric: str = "auroc", label: str = "AUROC / c-statistic"):
    return {"measure_id": f"{report}#1", "report_id": report, "study_id": report, "normalized_metric": metric,
            "metric_label": label, "normalized_value": value, "original_value": value,
            "pooled_value": logit(value), "standard_error": (logit(high) - logit(low)) / 3.92, "exclusions": [],
            "verified": True, "quote_carries_value": True, "labels": {"outcome": "depression"},
            "evidence_span": f"{value}", "assumptions": [], "pooling_scale": "logit",
            "reported_interval": [low, high], "se_source": "interval"}


RECORDS = {
    "10.1/a": {"authors": ["Rykov Y", "Thach TQ"], "publication_date": "2021-03-01", "doi": "10.1/a",
               "title": "Digital biomarkers for depression", "journal": "JMIR"},
    "10.1/b": {"authors": ["Price, George D", "Heinz, Michael V"], "publication_date": "2024", "doi": "10.1/b",
               "title": "Detecting depression"},
    "10.1/c": {"authors": ["Adriana Kramer Fiala Machado PhD"], "publication_date": "2023", "pmid": "123",
               "title": "Sleep clusters"},
    "10.1/d": {"authors": [], "title": "Workers' activity profiles associated with predicted risk", "url": "javascript:alert(1)"},
}


def review(allow: bool = True) -> dict:
    measures = [auc("10.1/a", 0.80, 0.75, 0.85), auc("10.1/b", 0.70, 0.60, 0.80), auc("10.1/c", 0.75, 0.70, 0.80),
                {**auc("10.1/a", 0.9, 0.85, 0.95, "accuracy", "Accuracy"), "measure_id": "10.1/a#2"},
                {**auc("10.1/b", 0.8, 0.75, 0.85, "accuracy", "Accuracy"), "measure_id": "10.1/b#2"}]
    action = Action("synthesize_evidence", "evidence_synthesis", {
        "measures": measures, "allow_meta_analysis": allow,
        "studies": {"10.1/d": {"outcome": "cardiovascular risk"}}})
    synthesis = SynthesisTool().execute({}, action).result["synthesis"]
    extraction = {r: {"fields": [{"field": "population", "value": "Working adults"},
                                 {"field": "sample_size", "value": 100 + i}, {"field": "study_design", "value": d}]}
                  for i, (r, d) in enumerate([("10.1/a", "cross-sectional study"), ("10.1/b", "prospective cohort"),
                                              ("10.1/c", "cross-sectional survey"), ("10.1/d", None)])}
    return {
        "review_config": {"execution_policy": {"mode": "automated", "human_checkpoints": []}},
        "records": RECORDS, "extraction": extraction, "synthesis": synthesis,
        "fulltext_eligibility": {r: {"automated_final_decision": {"decision": "include", "automated": True}}
                                 for r in RECORDS},
        "risk_of_bias": {
            "10.1/a": {"framework": "ai_prediction", "items": [
                {"domain": "data_leakage", "judgment": "high"}, {"domain": "calibration", "judgment": "unclear"}],
                "final_adjudication": {"overall_judgment": "high", "reviewer": "Ada", "automated": False}},
            "10.1/b": {"framework": "ai_prediction", "items": [{"domain": "data_leakage", "judgment": "low"}]},
            "10.1/c": {"framework": "observational", "items": [{"domain": "confounding", "judgment": "some_concerns"}]},
        },
    }


COUNTS = {"records_identified": 40, "identified_from_databases": 30, "identified_from_hand_search": 10,
          "duplicate_occurrences": 5, "unique_records": 35, "records_screened": 35, "title_abstract_excluded": 20,
          "records_requiring_full_text": 15, "reports_not_retrieved": 1, "reports_assessed": 14, "reports_excluded": 10,
          "reports_included": 4, "studies_included": 4}
