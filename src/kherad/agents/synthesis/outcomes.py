"""Which extracted results a synthesis is about, and why the rest are set apart.

Every number an included paper printed used to become a synthesis group of its
own: a review of machine learning for diagnosing chronic disease synthesised a
model's accuracy at predicting its participants' age, and the hazard ratio of
each of eight cancers, beside the outcomes it asked about. SWiM asks for the
grouping to be stated with its rationale and for the criteria used to
prioritise results (Campbell et al., BMJ 2020;368:l6890, items 1 and 4); a
grouping that is whatever the papers happened to report has neither.

The reviewer declares the outcomes the synthesis is about. Declared, only they
form groups, and every other result is listed apart with the reason, so
nothing is hidden and nothing competes with the answer for attention. Two kinds
of result are set apart whether or not anything is declared, because they are
not results a synthesis can use at all: a metric the synthesis does not
recognise, and performance measured on the data a model was trained on.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

from kherad.agents.synthesis.instruments import declared_instruments
from kherad.agents.synthesis.orientation import declared_direction
from kherad.agents.synthesis.rescaling import declared_range
from kherad.domain.declared_outcomes import declared

#: The reported name of a metric measured on the training data. Apparent
#: performance is optimistic by construction and is not a validation result
#: (Debray et al., BMJ 2017;356:i6460; TRIPOD). Read from the metric's own
#: name only: a study's description of its analysis ("trained on the training
#: set, tested on ...") names training without its result being apparent.
_APPARENT = re.compile(r"\b(training|train|resubstitution|apparent)\b", re.IGNORECASE)

UNRECOGNISED = "unrecognised:"


def categories(strategy: dict[str, Any] | None) -> dict[str, list[str]]:
    """The categories each dimension is harmonised into: any named directly, and the declared outcomes."""
    named = {k: list(v) for k, v in ((strategy or {}).get("categories") or {}).items()}
    names = [o["name"] for o in declared(strategy)]
    if names:
        named["outcome"] = list(dict.fromkeys([*names, *named.get("outcome", [])]))
    return named


def review_wording(strategy: dict[str, Any] | None) -> frozenset[str]:
    """The declared outcomes' names and definitions, folded: words the review wrote, not a report."""
    return frozenset(" ".join(str(text).lower().split()) for o in declared(strategy)
                     for text in (o.get("name"), o.get("definition")) if text)


def declared_scales(strategy: dict[str, Any] | None) -> dict[str, tuple[float, float]]:
    """The range each declared outcome names in its own name or definition, which its differences are carried onto."""
    found = {o["name"]: declared_range(o["name"], o.get("definition")) for o in declared(strategy)}
    return {name: scale for name, scale in found.items() if scale}


def declared_directions(strategy: dict[str, Any] | None) -> dict[str, str]:
    """Which way each declared outcome's scale runs, where it says (``orientation.declared_direction``)."""
    found = {o["name"]: declared_direction(o) for o in declared(strategy)}
    return {name: direction for name, direction in found.items() if direction}


@dataclass(frozen=True)
class OutcomeRules:
    """What the declared outcomes say about comparing results: time windows, scales, directions, own words, instruments."""

    windows: dict[str, dict[str, Any]] = field(default_factory=dict)
    scales: dict[str, tuple[float, float]] = field(default_factory=dict)
    directions: dict[str, str] = field(default_factory=dict)
    review_wording: frozenset[str] = frozenset()
    instruments: dict[str, tuple[str, ...]] = field(default_factory=dict)
    twins: dict[str, tuple[str, ...]] = field(default_factory=dict)

    @classmethod
    def of(cls, strategy: dict[str, Any] | None) -> "OutcomeRules":
        return cls(windows(strategy), declared_scales(strategy), declared_directions(strategy), review_wording(strategy),
                   declared_orders(strategy), twins(strategy))


def twins(strategy: dict[str, Any] | None) -> dict[str, tuple[str, ...]]:
    """Each declared outcome's others defined in the very same words: one outcome the review names twice."""
    by_definition: dict[str, list[str]] = {}
    for o in declared(strategy):
        text = " ".join(str(o.get("definition") or "").lower().split())
        if text:
            by_definition.setdefault(text, []).append(o["name"])
    return {name: tuple(n for n in names if n != name)
            for names in by_definition.values() if len(names) > 1 for name in names}


def declared_orders(strategy: dict[str, Any] | None) -> dict[str, tuple[str, ...]]:
    """Each declared outcome's instruments in order of preference, where it gives them (``instruments``)."""
    found = {o["name"]: declared_instruments(o) for o in declared(strategy)}
    return {name: order for name, order in found.items() if order}


def windows(strategy: dict[str, Any] | None) -> dict[str, dict[str, Any]]:
    """Each declared outcome's time window, where it has one (``domain.evidence.horizons.parse_time_window``)."""
    return {o["name"]: o["time_window"] for o in declared(strategy) if o.get("time_window")}


def aliases(strategy: dict[str, Any] | None) -> dict[str, dict[str, list[str]]]:
    """Other names a declared outcome goes by, for the harmoniser that matches words."""
    found = {o["name"]: list(o.get("aliases") or []) for o in declared(strategy) if o.get("aliases")}
    return {"outcome": found} if found else {}


def definitions(strategy: dict[str, Any] | None) -> dict[str, str]:
    """What each declared outcome and each defined category means, for the harmoniser that reads meaning."""
    named = {name: text for entries in ((strategy or {}).get("category_definitions") or {}).values()
             for name, text in entries.items()}
    return {**named, **{o["name"]: o["definition"] for o in declared(strategy) if o.get("definition")}}


def set_aside_reason(measure: dict[str, Any], outcome: str, names: set[str], given: str | None = None) -> str | None:
    """Why this result is not in a synthesis group, or ``None`` when it is.

    ``outcome`` is the category the harmoniser read the result's outcome as;
    ``names`` the declared outcomes (empty when none were declared); ``given``
    the outcome selector's own reason for setting this wording aside, if it did.
    """
    metric = str(measure.get("normalized_metric") or "")
    reported = str(measure.get("original_metric") or measure.get("metric_label") or "")
    if _APPARENT.search(reported):
        return f"apparent performance on the training data ({reported}), not a validation result"
    if metric.startswith(UNRECOGNISED):
        return f"its metric ({reported or metric[len(UNRECOGNISED):]}) is not one the synthesis recognises"
    if names and outcome not in names:
        return (f"set aside by the outcome selector: {given}" if given
                else f"its outcome ({outcome}) is not one of the declared synthesis outcomes")
    return None


def label_summary(measures: list[dict[str, Any]], silent: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
    """Every outcome wording extracted, with how many studies reported it and with which metrics.

    What the outcome selector decides from: a wording ten studies reported with
    an AUROC is a different candidate from one a single study mentioned in words.
    """
    studies: dict[str, set[str]] = {}
    metrics: dict[str, set[str]] = {}
    for m in measures:
        label = (m.get("labels") or {}).get("outcome")
        if label in (None, ""):
            continue
        studies.setdefault(str(label), set()).add(str(m.get("study_id")))
        metrics.setdefault(str(label), set()).add(str(m.get("metric_label") or m.get("normalized_metric")))
    for key, dims in silent.items():
        if dims.get("outcome"):
            studies.setdefault(str(dims["outcome"]), set()).add(str(key))
            metrics.setdefault(str(dims["outcome"]), set()).add("no number reported")
    return [{"label": label, "studies": len(studies[label]), "metrics": sorted(metrics[label])}
            for label in sorted(studies)]


def finding(measure: dict[str, Any], outcome: str, reason: str) -> dict[str, Any]:
    """One result listed apart: which study, what it reported, and why it is not synthesised."""
    labels = measure.get("labels") or {}
    return {"measure_id": measure.get("measure_id"), "report_id": measure.get("report_id"),
            "study_id": measure.get("study_id"), "outcome": labels.get("outcome"), "read_as": outcome,
            "metric": measure.get("normalized_metric"), "metric_label": measure.get("metric_label"),
            "value": measure.get("normalized_value"), "reason": reason}


#: What a group's key holds beside the characteristics studies may be kept apart by.
_NOT_A_CHARACTERISTIC = frozenset({"outcome", "metric", "scale"})


def kept_apart(groups: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Where several studies report one outcome with one metric and no group holds two of them: what differs.

    A synthesis of 173 groups, 156 of them one study, read as a healthy completion: three
    trials reported one outcome at 48 hours, 72 hours and 7 days, and each time point was a
    group of its own. Keeping them apart is the rule (one time point per pool) and may be
    right; what was missing is saying so, with the characteristic that did it, so a reviewer
    who treats them as one outcome can declare its time window or name its categories.
    """
    by_metric: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for group in groups:
        dims = group.get("dimensions") or {}
        if dims.get("metric"):
            by_metric.setdefault((str(dims["metric"]), str(dims.get("scale") or "")), []).append(group)
    found = []
    for (metric, _), mine in sorted(by_metric.items()):
        studies = {s for g in mine for s in g.get("study_ids") or []}
        if len(studies) < 2 or any(len(set(g.get("study_ids") or [])) > 1 for g in mine):
            continue
        said = {d: sorted({str((g.get("dimensions") or {}).get(d)) for g in mine})
                for d in sorted({d for g in mine for d in g.get("dimensions") or {}} - _NOT_A_CHARACTERISTIC)}
        found.append({"metric": metric, "studies": len(studies),
                      "by": {d: values for d, values in said.items() if len(values) > 1}})
    return found


def coverage(groups: list[dict[str, Any]], strategy: dict[str, Any] | None) -> list[dict[str, Any]]:
    """Each declared outcome with how many studies and groups the synthesis found for it.

    A declared outcome no study reported is a finding about the evidence base
    -- a gap -- and is said, not left to be inferred from its absence. So is one
    several studies reported and none was pooled for (:func:`kept_apart`).
    """
    rows = []
    for outcome in declared(strategy):
        mine = [g for g in groups if (g.get("dimensions") or {}).get("outcome") == outcome["name"]]
        rows.append({"name": outcome["name"], "definition": outcome.get("definition") or "",
                     "groups": len(mine), "studies": len({s for g in mine for s in g.get("study_ids") or []}),
                     **({"time_window": outcome["time_window"]["label"]} if outcome.get("time_window") else {}),
                     **({"instruments": list(order)} if (order := declared_instruments(outcome)) else {}),
                     # Only where it happened: studies that reported it and were pooled with no other.
                     **({"kept_apart": apart} if (apart := kept_apart(mine)) else {})})
    return rows
