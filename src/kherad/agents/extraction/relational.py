"""Comparison groups, outcomes and results: extraction shaped like a study.

A flat list of fields can say "AUROC 0.81". It cannot say *which arm*, *at which
timepoint*, *against which comparator*, and it cannot carry the interval around
the number. So a review extracting into flat fields can describe its studies but
cannot pool them: the synthesis needs an effect and its uncertainty, and the only
way it could get one here was a schema that happened to contain both ``metric``
and ``metric_se``, which no real extraction produces.

This is the relational shape instead, and it is deliberately the smallest one
that supports meta-analysis:

    arms        who was compared with whom, in which role, and how many were in each
    outcomes    what was measured, on what scale, at what time
    results     one number per outcome, per arm or per contrast, with its
                interval and the sentence it came from

Everything is optional and everything carries a quote. A study reported without
arms is still a valid extraction; it simply cannot be pooled, and the review
says so rather than inventing a comparison.
"""
from __future__ import annotations

import math
import re
from typing import Any

from kherad.domain.evidence.metrics import outcome_without_metric

#: Effect measures that are ratios, and are therefore combined on the log scale.
#: Pooling an odds ratio arithmetically is a textbook error: the sampling
#: distribution is symmetric in the log, not in the ratio.
RATIO_METRICS = frozenset({"or", "odds_ratio", "rr", "risk_ratio", "hr", "hazard_ratio",
                           "irr", "rate_ratio", "ratio_of_means"})
#: Differences and other measures already on an additive scale.
DIFFERENCE_METRICS = frozenset({"md", "mean_difference", "smd", "standardised_mean_difference",
                                "rd", "risk_difference", "auroc", "auc", "accuracy", "sensitivity",
                                "specificity", "correlation", "beta", "difference"})

OUTCOME_KINDS = frozenset({"binary", "continuous", "time_to_event", "diagnostic", "other"})
#: Which way an outcome's scale runs, as the report states it; the synthesis turns a difference to the review's
#: (agents/synthesis/orientation: BETTER, WORSE).
DIRECTIONS = ("higher_is_better", "higher_is_worse")

#: z for a two-sided interval at the level actually reported.
_Z = {80: 1.281552, 90: 1.644854, 95: 1.959964, 99: 2.575829}


def _number(value: Any) -> float | None:
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, (int, float)):
        return float(value) if math.isfinite(float(value)) else None
    try:
        parsed = float(str(value).strip().replace(",", ""))
    except (TypeError, ValueError):
        return None
    return parsed if math.isfinite(parsed) else None


def normalise_metric(metric: Any) -> str:
    return str(metric or "").strip().lower().replace(" ", "_").replace("-", "_")


def is_ratio(metric: Any) -> bool:
    return normalise_metric(metric) in RATIO_METRICS


def standard_error(effect: dict[str, Any]) -> tuple[float | None, str, list[str]]:
    """``(se, transformation, assumptions)`` for one reported effect.

    A standard error the paper reports is used as reported. Otherwise it is
    derived from the interval, on the log scale for a ratio, which is the only
    derivation that is safe to make without the raw data.
    """
    metric = normalise_metric(effect.get("metric"))
    given = _number(effect.get("se") if effect.get("se") is not None else effect.get("standard_error"))
    if given is not None and given > 0:
        return given, "as reported", []
    low, high = _number(effect.get("ci_low")), _number(effect.get("ci_high"))
    if low is None or high is None or high <= low:
        return None, "none", []
    level = int(_number(effect.get("ci_level")) or 95)
    z = _Z.get(level)
    if z is None:
        return None, "none", [f"confidence level {level}% is not one this system converts"]
    if is_ratio(metric):
        if low <= 0:
            return None, "none", ["a ratio interval that reaches zero cannot be logged"]
        se = (math.log(high) - math.log(low)) / (2 * z)
        return (se if se > 0 else None), f"from the {level}% interval on the log scale", [
            "the interval is assumed symmetric on the log scale"]
    se = (high - low) / (2 * z)
    return (se if se > 0 else None), f"from the {level}% interval", [
        "the interval is assumed symmetric"]


def pooled_value(effect: dict[str, Any]) -> float | None:
    """The estimate on the scale it would be combined on."""
    value = _number(effect.get("value"))
    if value is None:
        return None
    if is_ratio(effect.get("metric")):
        return math.log(value) if value > 0 else None
    return value


def validate(structured: dict[str, Any]) -> list[str]:
    """Everything wrong with one report's relational extraction, in plain words.

    These are arithmetic and referential checks only. They cannot tell whether
    the extraction is *right*, but a result quoting more events than
    participants, or an interval that excludes its own point estimate, is wrong
    whatever the paper says, and is exactly the kind of error that survives
    review because nobody recomputes it.
    """
    problems: list[str] = []
    arms = {str(arm.get("arm_id")): arm for arm in structured.get("arms") or []}
    outcomes = {str(o.get("outcome_id")): o for o in structured.get("outcomes") or []}
    for arm_id, arm in arms.items():
        analysed, randomised = _number(arm.get("n_analysed")), _number(arm.get("n_randomised"))
        if analysed is not None and analysed < 0:
            problems.append(f"arm {arm_id}: analysed count cannot be negative")
        if analysed is not None and randomised is not None and analysed > randomised:
            problems.append(f"arm {arm_id}: {analysed:g} analysed but {randomised:g} randomised")
    for outcome_id, outcome in outcomes.items():
        kind = str(outcome.get("kind") or "other").lower()
        if kind not in OUTCOME_KINDS:
            problems.append(f"outcome {outcome_id}: unknown kind {outcome.get('kind')!r}")
        if outcome.get("direction") not in (None, "", *DIRECTIONS):
            problems.append(f"outcome {outcome_id}: direction {outcome.get('direction')!r} is neither "
                            f"{' nor '.join(DIRECTIONS)}; the synthesis reads it as unstated")
        if outcome.get("name") and outcome_without_metric(outcome.get("name")) is None:
            problems.append(f"outcome {outcome_id}: {outcome.get('name')!r} names a metric, not what was measured; "
                            "the synthesis reads the study's own outcome in its place")
    for index, result in enumerate(structured.get("results") or [], 1):
        where = f"result {index}"
        outcome_id = str(result.get("outcome_id") or "")
        if outcome_id and outcome_id not in outcomes:
            problems.append(f"{where}: refers to outcome {outcome_id}, which is not in the extraction")
        arm_id = result.get("arm_id")
        if arm_id and str(arm_id) not in arms:
            problems.append(f"{where}: refers to arm {arm_id}, which is not in the extraction")
        n, events = _number(result.get("n")), _number(result.get("events"))
        if events is not None and n is not None and events > n:
            problems.append(f"{where}: {events:g} events among {n:g} participants")
        if events is not None and events < 0:
            problems.append(f"{where}: event count cannot be negative")
        sd = _number(result.get("sd"))
        if sd is not None and sd < 0:
            problems.append(f"{where}: standard deviation cannot be negative")
        effect = result.get("effect") or {}
        value, low, high = _number(effect.get("value")), _number(effect.get("ci_low")), _number(effect.get("ci_high"))
        if low is not None and high is not None and low > high:
            problems.append(f"{where}: interval lower bound is above the upper bound")
        elif value is not None and low is not None and high is not None and not (low <= value <= high):
            problems.append(f"{where}: the interval {low:g} to {high:g} does not contain the estimate {value:g}")
        p = _number(effect.get("p"))
        if p is not None and not 0 <= p <= 1:
            problems.append(f"{where}: p value {p:g} is outside 0 to 1")
        problems.extend(_table_problems(where, result))
        quoted = _unquoted(result, effect)
        if quoted:
            problems.append(f"{where}: the quote does not print {', '.join(quoted)}")
        if effect and value is not None and not normalise_metric(effect.get("metric")):
            problems.append(f"{where}: an effect was extracted without saying what measure it is")
    total = _number((structured.get("participants") or {}).get("n_analysed"))
    arm_total = sum(filter(None, (_number(a.get("n_analysed")) for a in arms.values())))
    if total is not None and arm_total and arm_total > total:
        problems.append(f"the arms account for {arm_total:g} participants but the study reports {total:g}")
    return problems


def _table_problems(where: str, result: dict[str, Any]) -> list[str]:
    """A confusion matrix, median or events split that cannot be what the paper printed."""
    problems = []
    cells = {k: _number(result.get(k)) for k in ("tp", "fp", "fn", "tn")}
    given = {k: v for k, v in cells.items() if v is not None}
    if any(v < 0 for v in given.values()):
        problems.append(f"{where}: a 2x2 cell cannot be negative")
    if given and len(given) < 4:
        problems.append(f"{where}: a 2x2 table with {len(given)} of its four cells")
    n = _number(result.get("n"))
    if len(given) == 4 and n is not None and abs(sum(given.values()) - n) > 0.5:
        problems.append(f"{where}: the 2x2 cells sum to {sum(given.values()):g}, not the {n:g} analysed")
    q1, median, q3 = (_number(result.get(k)) for k in ("q1", "median", "q3"))
    if None not in (q1, median, q3) and not q1 <= median <= q3:  # type: ignore[operator]
        problems.append(f"{where}: the median {median:g} is not between its quartiles {q1:g} and {q3:g}")
    events, non_events = _number(result.get("n_events")), _number(result.get("n_non_events"))
    if events is not None and non_events is not None and n is not None and abs(events + non_events - n) > 0.5:
        problems.append(f"{where}: {events:g} with and {non_events:g} without the outcome do not make {n:g}")
    return problems


def _unquoted(result: dict[str, Any], effect: dict[str, Any]) -> list[str]:
    """The reported numbers of a result that its own quote does not print.

    Checking that the quote is in the document proves the sentence exists, not
    that the number came from it: a model that quotes the right sentence and
    copies the wrong cell passes the first check and fails this one. A number
    counts as printed as reported or as a percentage (0.94 for "94%").
    """
    quote = str(result.get("evidence_span") or "")
    if not quote:
        return []
    printed = []
    for token in re.findall(r"-?\d+(?:[.,]\d+)?", quote.replace("\u2212", "-")):
        try:
            printed.append(float(token.replace(",", ".")))
        except ValueError:
            continue
    missing = []
    for name, value in (("the estimate", _number(effect.get("value"))), ("the interval's lower bound", _number(effect.get("ci_low"))),
                        ("the interval's upper bound", _number(effect.get("ci_high")))):
        if value is None:
            continue
        if not any(math.isclose(abs(x), abs(target), rel_tol=1e-9, abs_tol=1e-9)
                   for x in printed for target in (value, value * 100, value / 100)):
            missing.append(f"{name} {value:g}")
    return missing


def evidence_spans(structured: dict[str, Any]) -> list[tuple[str, str]]:
    """``(where, quote)`` for everything quotable, so each can be checked."""
    spans: list[tuple[str, str]] = []
    for arm in structured.get("arms") or []:
        if arm.get("evidence_span"):
            spans.append((f"arm {arm.get('arm_id')}", str(arm["evidence_span"])))
    for outcome in structured.get("outcomes") or []:
        if outcome.get("evidence_span"):
            spans.append((f"outcome {outcome.get('outcome_id')}", str(outcome["evidence_span"])))
    for index, result in enumerate(structured.get("results") or [], 1):
        if result.get("evidence_span"):
            spans.append((f"result {index}", str(result["evidence_span"])))
    return spans


def summary(structured: dict[str, Any]) -> dict[str, Any]:
    """What was extracted, for a phase table or a record page."""
    results = structured.get("results") or []
    poolable = [r for r in results if standard_error((r.get("effect") or {}))[0] is not None
                and pooled_value(r.get("effect") or {}) is not None]
    return {"design": structured.get("design"), "arms": len(structured.get("arms") or []),
            "outcomes": len(structured.get("outcomes") or []), "results": len(results),
            "poolable_results": len(poolable)}
