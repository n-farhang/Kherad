"""Extracted measures and a synthesis run over them."""
from __future__ import annotations

import math

from kherad.agents.synthesis import SynthesisTool
from kherad.domain.contracts import Action


def logit(p: float) -> float:
    return math.log(p / (1 - p))


def auc(report: str, value: float, low: float, high: float, *, outcome: str = "depression", study: str | None = None,
        population: str = "adults", primary: bool | None = None, quote: str | None = None, verified: bool = True,
        analysis: str | None = None) -> dict:
    labels = {"outcome": outcome, "population": population}
    if primary is not None:
        labels["primary"] = primary
    if analysis:
        labels["analysis"] = analysis
    return {"measure_id": f"{report}#{analysis or 1}", "report_id": report, "study_id": study or report,
            "normalized_metric": "auroc", "metric_label": "AUROC / c-statistic", "normalized_value": value,
            "original_value": value, "pooled_value": logit(value), "standard_error": (logit(high) - logit(low)) / 3.92,
            "exclusions": [], "verified": verified, "quote_carries_value": True, "labels": labels,
            "evidence_span": quote or f"AUC {value}", "assumptions": [], "pooling_scale": "logit",
            "reported_interval": [low, high], "se_source": "interval"}


def run(measures, *, allow=True, strategy=None, harmoniser=None, studies=None, selector=None, **extra):
    action = Action("synthesize_evidence", "evidence_synthesis", {
        "measures": measures, "allow_meta_analysis": allow, "strategy": strategy or {}, "studies": studies or {},
        **extra})
    return SynthesisTool(harmoniser, selector).execute({}, action).result["synthesis"]


def group(payload, metric, outcome=None):
    for g in payload["groups"]:
        if g["dimensions"]["metric"] == metric and (outcome is None or g["dimensions"]["outcome"] == outcome):
            return g
    raise AssertionError(f"no {metric} group in {[g['dimensions'] for g in payload['groups']]}")


def md(report: str, value: float, se: float, *, scale: str | None = None, timepoint: str = "6 months",
       outcome: str = "pain", study: str | None = None) -> dict:
    labels = {"outcome": outcome, "time_horizon": timepoint, **({"scale": scale} if scale else {})}
    return {"measure_id": f"{report}#1", "report_id": report, "study_id": study or report, "normalized_metric": "mean_difference",
            "metric_label": "Mean difference", "normalized_value": value, "original_value": value, "pooled_value": value,
            "standard_error": se, "exclusions": [], "verified": True, "quote_carries_value": None, "labels": labels,
            "evidence_span": "x", "assumptions": [], "pooling_scale": "identity", "se_source": "computed"}


def trial(report: str, value: float, comparison: str, outcome: str = "Mortality") -> dict:
    measure = auc(report, value, value - 0.05, value + 0.05, outcome=outcome)
    measure["labels"]["comparison"] = comparison
    return measure


def groups(payload: dict) -> dict[tuple[str, str], list[str]]:
    return {(g["dimensions"]["outcome"], g["dimensions"].get("comparison")): g["study_ids"] for g in payload["groups"]}
