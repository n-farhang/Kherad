"""Turning extracted fields into the numbers a synthesis can work with.

Neither a decision nor an execution: the agent decides whether to attempt a
synthesis and the tool performs it, and both need the same reading of what a
report actually said. A grouping dimension is a value with its unit; an
estimate is poolable only with its uncertainty, however the paper chose to
print it.

Every number a report carries becomes a **measure**, not only the one field
the protocol named for pooling. A report extracted with ``metric: "Area Under
the ROC Curve"``, ``metric_value: 0.68``, ``sensitivity: 45 %`` and
``specificity: 0.82`` holds three measures -- an AUROC, a sensitivity and a
specificity -- and each is read into its canonical metric, put on its natural
scale (a percentage becomes a proportion), and given a standard error on its
pooling scale where the report printed enough to derive one. How, and on what
assumption, travels with it.

The relational form -- arms, outcomes, results -- is read by
:mod:`kherad.agents.synthesis.results`, into the same shape.
"""
from __future__ import annotations

import math
import re
from statistics import NormalDist
from typing import Any

from kherad.domain.evidence.conversions import auc_from_counts, count_se, se_from_interval, se_from_p
from kherad.domain.evidence.metrics import (
    Metric,
    canonical_metric,
    field_metric,
    same_unit,
    to_pooling_scale,
    unify_value,
)

#: The multiplier a 95% interval is built with, from the normal distribution
#: rather than the 1.96 everyone quotes.
Z95 = NormalDist().inv_cdf(0.975)

#: The descriptive dimensions a study carries into the synthesis.
DIMENSIONS = ("population", "outcome", "metric", "time_horizon")
#: Fields naming the metric of a paired value field, and the value fields.
METRIC_NAME_FIELDS = ("metric", "effect_measure", "performance_metric", "measure")
VALUE_FIELDS = ("metric_value", "effect_size", "estimate", "value", "performance")
#: Suffixes that make a field the uncertainty of another rather than a finding.
COMPANIONS = ("_se", "_ci_lower", "_ci_upper", "_ci_level", "_ci", "_sd", "_n", "_p", "_lower", "_upper")
#: Fields that give the denominator of a count-based proportion.
SIZE_FIELDS = ("n_test", "test_size", "test_set_size", "sample_size", "n_participants", "participants")


def _number(entry: Any) -> float | None:
    value = entry.get("value") if isinstance(entry, dict) else entry
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, (int, float)):
        return float(value) if math.isfinite(float(value)) else None
    match = re.fullmatch(r"\s*(-?\d+(?:\.\d+)?)\s*%?\s*", str(value))
    return float(match.group(1)) if match else None


def _units(entry: Any) -> str | None:
    if not isinstance(entry, dict):
        return None
    units = entry.get("units")
    if not units and isinstance(entry.get("value"), str) and str(entry["value"]).strip().endswith("%"):
        return "%"
    return units


def unified_field(metric: Metric, entry: Any):
    """An extracted field's value on its metric's natural scale, read exactly as the synthesis reads it.

    None when the value is not a single number, or cannot lie on the metric's
    scale: the caller shows it as reported rather than guess. Returns
    ``domain.evidence.metrics.Unified``.
    """
    number = _number(entry)
    return unify_value(metric, number, _units(entry)) if number is not None else None


def field_key(name: Any) -> str:
    """A field's name as the synthesis looks it up: "Sample size" is ``sample_size``."""
    return re.sub(r"[\s-]+", "_", str(name or "").strip().lower())


def dimension_value(entry: Any) -> Any:
    """One grouping dimension, with the unit the value was reported in.

    The extractor records "12" with units "months" and "8.5" with units
    "years", and reading the value alone lost the unit twice over: the page
    showed a bare 12, and -- worse -- grouping compared 12 months against 12
    weeks and found them equal. A follow-up length is not a number; it is a
    number and a unit, and the two are one dimension.
    """
    if not isinstance(entry, dict):
        return None
    value = entry.get("value")
    if value is None:
        return None
    text = str(value).strip()
    units = str(entry.get("units") or "").strip()
    if not units:
        return text
    # Match the unit as a word and in either number, or "12-week" with units
    # "weeks" reads as "12-week weeks": a plain substring test misses the
    # singular the value actually used.
    stem = re.escape(units.rstrip("s").lower())
    if stem and re.search(rf"(?<![a-z]){stem}s?(?![a-z])", text.lower()):
        return text
    return f"{text} {units}"


#: Metrics whose value is in the outcome's own units: two of them are comparable only
#: on one instrument's scale (Cochrane Handbook v6.5 §10.5.1). An SMD is not among them.
SCALE_BOUND = frozenset({"mean_difference", "mean", "mae", "rmse", "mse"})
#: An instrument's range, "0 to 10", "0-100 mm", "(1–5)": it starts at 0 or 1, so
#: "6-12 months" in an outcome's name is not read as one.
INSTRUMENT_RANGE = re.compile(r"(?<![\d.])([01])\s*(?:-|–|—|to)\s*(\d+(?:\.\d+)?)(?![\d.])")


#: A length a visual analogue scale is drawn in: 0-10 cm and 0-100 mm are two scales here.
_LENGTH = re.compile(r"\b(mm|cm)\b")


def _scale_text(text: str) -> str:
    """A range with its length unit ("0–100 mm"), else the units' words; the instrument's name is not the scale."""
    text = text.lower()
    match = INSTRUMENT_RANGE.search(text)
    if match:
        length = _LENGTH.search(text)
        return f"{match[1]}–{float(match[2]):g}" + (f" {length[1]}" if length else "")
    return " ".join(re.sub(r"[^a-z%/]+", " ", text).split())


def outcome_scale(measure: dict[str, Any], review_wording: frozenset[str] = frozenset()) -> str:
    """The scale a measure's value is on, as a key; ``""`` when the report did not say.

    The units the result or its outcome was recorded with, else a range printed
    in the outcome's own name or definition ("VAS pain (0-100 mm)"). A pain
    score's mean difference of -1 on a 0-10 scale and -10 on a 0-100 scale
    are the same effect, and pooled as two numbers they are neither.

    A name or definition that is the review's own wording (``review_wording``,
    folded) is not the report's: an extractor that copied "Mean pain (0 to 10)"
    from the review onto a trial scored in millimetres said nothing about the
    trial's scale.
    """
    labels = measure.get("labels") or {}
    for text in (measure.get("units"), labels.get("scale")):
        if text and str(text).strip():
            return _scale_text(str(text))
    for text in (labels.get("outcome_reported"), labels.get("outcome"), labels.get("outcome_definition")):
        if " ".join(str(text or "").lower().split()) in review_wording:
            continue
        if INSTRUMENT_RANGE.search(str(text or "")):
            return _scale_text(str(text))
    return ""


def quote_carries(quote: str, value: float | None) -> bool | None:
    """Whether the quote prints the number, as reported or as a percentage."""
    if value is None or not quote:
        return None
    for token in re.findall(r"-?\d+(?:[.,]\d+)?", quote.replace("−", "-")):
        try:
            number = float(token.replace(",", "."))
        except ValueError:
            continue
        if any(math.isclose(number, target, rel_tol=1e-9, abs_tol=1e-9) for target in (value, value * 100, value / 100)):
            return True
    return False


def measure_record(*, report_id: str, index: int, metric: Metric | None, reported_metric: str, value: float,
                   units: Any = None, low: float | None = None, high: float | None = None, level: float = 95.0,
                   se: float | None = None, p: float | None = None, n: float | None = None,
                   evidence_span: str = "", location: Any = None, verified: bool | None = None,
                   origin: str, labels: dict[str, Any] | None = None,
                   se_natural: bool = True, extra_assumptions: list[str] | None = None,
                   n_events: float | None = None, n_non_events: float | None = None,
                   pooled: float | None = None) -> dict[str, Any]:
    """One measure, unified. Always returned: a measure that cannot be pooled is still described.

    ``se`` is on the natural scale unless ``se_natural`` is false (it is then
    already on the pooling scale, and ``pooled`` may give the pooling-scale value
    it belongs to, where a continuity correction made it differ from the natural
    value's image). The result carries the natural value
    (``normalized_value``), the pooling-scale value and SE, and every assumption.
    """
    assumptions = list(extra_assumptions or [])
    transformation = ["as reported"]
    key = metric.key if metric else f"unrecognised:{reported_metric.strip().lower()}"
    record: dict[str, Any] = {
        "measure_id": f"{report_id}#{index}", "report_id": report_id, "field": reported_metric,
        "original_value": value, "original_metric": reported_metric, "normalized_metric": key,
        "metric_label": metric.label if metric else reported_metric, "units": units,
        "evidence_span": evidence_span or "", "source_location": location, "origin": origin,
        "verified": verified, "quote_carries_value": quote_carries(evidence_span or "", value),
        "normalized_value": value, "pooled_value": None, "standard_error": None, "se_source": None,
        "pooling_scale": metric.scale if metric else None, "lower_ci": None, "upper_ci": None,
        "reported_interval": [low, high] if low is not None or high is not None else None,
        "ci_level": level, "n": n, "p_value": p, "labels": dict(labels or {}), "exclusions": [],
        "prevalence_dependent": bool(metric and metric.prevalence_dependent),
    }
    if metric is None:
        record["exclusions"].append(f"the metric {reported_metric!r} is not one this system recognises")
        record.update(transformation="unrecognised metric", assumptions=assumptions)
        return record
    if not same_unit(metric, units):
        # A declared metric is one measure in one unit; milliseconds beside seconds is not a group.
        record["exclusions"].append(f"reported in {units!s}, not the {metric.unit} the review declared for {metric.label}")
    unified = unify_value(metric, value, units)
    if unified is None:
        record["exclusions"].append(f"{value:g} is outside the range a {metric.label} can take")
        record.update(transformation="out of range", assumptions=assumptions)
        return record
    factor = unified.value / value if value else 1.0
    if unified.transformation != "as reported":
        transformation = [unified.transformation]
        assumptions.extend(unified.assumptions)
    natural = unified.value
    lo = low * factor if low is not None else None
    hi = high * factor if high is not None else None
    record.update(normalized_value=natural, lower_ci=lo, upper_ci=hi,
                  pooled_value=pooled if pooled is not None else to_pooling_scale(metric, natural))
    derived = None
    if se is not None and se > 0:
        se_scaled = se * factor if se_natural else se
        if not se_natural or metric.scale == "identity":
            record.update(standard_error=se_scaled, se_source="reported")
        else:
            # The delta method: SE on the pooling scale is SE times the
            # derivative of the transformation at the estimate.
            slope = {"log": 1 / natural if natural > 0 else None,
                     "logit": 1 / (natural * (1 - natural)) if 0 < natural < 1 else None,
                     "fisher_z": 1 / (1 - natural ** 2) if -1 < natural < 1 else None}.get(metric.scale)
            if slope:
                record.update(standard_error=se_scaled * slope, se_source="reported, delta method")
                assumptions.append(f"a reported standard error carried to the {metric.scale} scale by the delta method")
    if record["standard_error"] is None and lo is not None and hi is not None:
        derived = se_from_interval(metric, lo, hi, level=level, n=n)
        if derived is not None:
            record.update(standard_error=derived.se, se_source="interval")
            transformation.append(derived.how)
            assumptions.extend(derived.assumptions)
    if record["standard_error"] is None and p is not None and record["pooled_value"]:
        derived = se_from_p(record["pooled_value"], p)
        if derived is not None:
            record.update(standard_error=derived.se, se_source="p value")
            transformation.append(derived.how)
            assumptions.extend(derived.assumptions)
    if record["standard_error"] is None and n_events and n_non_events and metric.key in {"auroc", "c_index"}:
        derived = auc_from_counts(natural, n_events, n_non_events)
        if derived is not None:
            record.update(standard_error=derived.se, se_source="event counts")
            transformation.append(derived.how)
            assumptions.extend(derived.assumptions)
    if record["standard_error"] is None and n and metric.count_based:
        derived = count_se(metric, natural, n)
        if derived is not None:
            record.update(standard_error=derived.se, pooled_value=derived.value, se_source="count")
            transformation.append(derived.how)
            assumptions.extend(derived.assumptions)
    if record["pooled_value"] is None:
        record["exclusions"].append(f"a {metric.label} of {natural:g} has no finite value on the {metric.scale} scale")
    if record["standard_error"] is None:
        record["exclusions"].append("no standard error, interval, exact p value or denominator to derive one from")
    if lo is not None and hi is not None and not lo <= natural <= hi:
        record["exclusions"].append(f"the interval {lo:g} to {hi:g} does not contain the estimate {natural:g}")
    record.update(transformation="; ".join(transformation), assumptions=assumptions)
    return record


def _companions(values: dict[str, Any], stem: str) -> dict[str, Any]:
    get = lambda suffix: _number(values.get(f"{stem}{suffix}"))  # noqa: E731
    return {"se": get("_se"), "low": get("_ci_lower") if get("_ci_lower") is not None else get("_lower"),
            "high": get("_ci_upper") if get("_ci_upper") is not None else get("_upper"),
            "level": get("_ci_level") or 95.0, "n": get("_n"), "p": get("_p")}


def _study_size(values: dict[str, Any]) -> tuple[float | None, str | None]:
    for name in SIZE_FIELDS:
        n = _number(values.get(name))
        if n is not None and n >= 1:
            return n, name
    return None, None


def field_measures(values: dict[str, dict[str, Any]], report_id: str, *, labels: dict[str, Any] | None = None,
                   pooled_field: str | None = None) -> list[dict[str, Any]]:
    """Every measure a flat extraction holds.

    Two shapes, both read: a metric named in one field with its value in
    another (``metric`` + ``metric_value``), and a field named for its metric
    (``AUROC``, ``sensitivity``). The same value found both ways is one measure.
    """
    out: list[dict[str, Any]] = []
    size, size_field = _study_size({field_key(k): v for k, v in values.items()})
    value_fields = ([pooled_field] if pooled_field else []) + [f for f in VALUE_FIELDS if f != pooled_field]
    seen: set[tuple[str, float]] = set()

    def add(name: str, reported_metric: str, metric: Metric | None) -> None:
        entry = values.get(name) or {}
        value = _number(entry)
        if value is None:
            return
        extras = _companions(values, name)
        n = extras["n"]
        assumptions: list[str] = []
        if n is None and size is not None and metric is not None and metric.key in {"accuracy", "proportion"}:
            n = size
            assumptions.append(f"the denominator of this {metric.label.lower()} was taken to be the study's "
                               f"{str(size_field).replace('_', ' ')} ({size:g}); the paper may have evaluated on another unit")
        record = measure_record(
            report_id=report_id, index=len(out) + 1, metric=metric, reported_metric=reported_metric, value=value,
            units=_units(entry), low=extras["low"], high=extras["high"], level=extras["level"], se=extras["se"],
            p=extras["p"], n=n, evidence_span=str(entry.get("evidence_span") or ""), location=entry.get("location"),
            verified=(entry.get("verification") or {}).get("valid"), origin=f"field:{name}", labels=labels,
            extra_assumptions=assumptions)
        key = (record["normalized_metric"], round(float(record["normalized_value"]), 9))
        if key in seen:
            return
        seen.add(key)
        out.append(record)

    paired: set[str] = set()
    for name_field in METRIC_NAME_FIELDS:
        named = values.get(name_field)
        if named and named.get("value") not in (None, ""):
            for value_field in value_fields:
                if value_field in values:
                    add(value_field, str(named["value"]), canonical_metric(named["value"]))
                    paired.add(value_field)
                    break
            break
    for name in values:
        if name in METRIC_NAME_FIELDS or name in paired or name.endswith(COMPANIONS):
            continue
        metric = field_metric(name)
        if metric is None and name == pooled_field:
            # The protocol named this field as the estimate; with no metric field
            # beside it, its own name is the only statement of what it measures.
            metric = canonical_metric(name)
        if metric is not None:
            add(name, name, metric)
    return out
