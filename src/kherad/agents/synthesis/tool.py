"""Performing the synthesis: harmonise, group, then analyse each group on its own.

Pooling used to be all or nothing: one common metric across every measure,
every group comparable, not one validation issue anywhere, or no pooling at
all. A review with an AUROC in four studies and an accuracy in six therefore
pooled neither, and a single unverified quote in one study blocked the
synthesis of every other outcome. Now each group -- one outcome, one metric --
stands or falls by itself, and what kept a study or a group out is said where
it happened.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

from kherad.agents.synthesis import outcomes
from kherad.agents.synthesis.analysis import analyse
from kherad.agents.synthesis.harmonisation import (
    DECLARED,
    NOT_REPORTED,
    LexicalHarmoniser,
    described,
    same_as,
    with_declared,
)
from kherad.agents.synthesis.instruments import rank_instrument
from kherad.agents.synthesis.measures import SCALE_BOUND, measure_record, outcome_scale
from kherad.agents.synthesis.orientation import orient
from kherad.agents.synthesis.pairing import paired_accuracy
from kherad.agents.synthesis.rescaling import carry
from kherad.agents.synthesis.risk import for_outcome, judgements
from kherad.domain.contracts import Action, Observation
from kherad.domain.evidence.horizons import LONGEST, duration_days, in_window
from kherad.domain.evidence.meta_analysis import TAU2_ESTIMATORS
from kherad.domain.evidence.metrics import canonical_metric, declared_metrics
from kherad.domain.state.keys import Phase

#: Characteristics a pooled group is split by when the protocol names none. The time
#: point is not one of them: it is part of every group, so one study's 6-week result
#: is never pooled with another's at 12 months (Cochrane Handbook v6.5 §10.5.1's "same
#: outcome" includes when it was measured).
DEFAULT_SUBGROUPS = ("population",)
#: Measure problems that are faults in the extraction, as opposed to a study
#: simply not reporting enough to pool.
_FAULTS = ("outside the range", "does not contain the estimate", "quote was not found", "does not print the value",
           "cites another study")


@dataclass
class SynthesisGroup:
    group_id: str
    report_ids: list[str]
    dimensions: dict[str, Any]
    rationale: str
    comparable: bool


def group_evidence(studies: dict[str, dict[str, Any]], dimensions: tuple[str, ...] = ("population", "outcome", "metric", "time_horizon")) -> list[SynthesisGroup]:
    """Studies whose declared dimensions are identical, grouped. A description, not the synthesis's grouping."""
    buckets: dict[tuple[Any, ...], list[str]] = {}
    for report_id, study in studies.items():
        key = tuple(study.get(d) for d in dimensions)
        buckets.setdefault(key, []).append(report_id)
    groups: list[SynthesisGroup] = []
    for index, (key, report_ids) in enumerate(buckets.items(), 1):
        comparable = len(report_ids) > 1 and all(value is not None for value in key)
        groups.append(SynthesisGroup(
            f"group-{index}", report_ids, dict(zip(dimensions, key)),
            "Declared data items match and no dependence was reported." if comparable else
            "Missing or differing data items prevent defensible pooling.",
            comparable,
        ))
    return groups


def shared_study_reports(links: dict[str, str], report_ids: list[str]) -> dict[str, list[str]]:
    """Studies among ``report_ids`` that more than one report describes."""
    by_study: dict[str, list[str]] = {}
    for report_id in dict.fromkeys(report_ids):
        by_study.setdefault(links.get(report_id, report_id), []).append(report_id)
    return {study: reports for study, reports in by_study.items() if len(reports) > 1}


def _number(value: Any) -> float | None:
    return float(value) if isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value) else None


def coerce(item: dict[str, Any], studies: dict[str, dict[str, Any]], index: int) -> dict[str, Any]:
    """A measure in the unified shape, whether it came from the agent or was supplied as it once was.

    A supplied measure names its metric and gives a value and SE on the scale
    its metric is reported on, except a ``log_`` metric, which was already
    logged. It is read through the same unification as an extracted one.
    """
    labels = {**(studies.get(str(item.get("report_id"))) or {}), **(item.get("labels") or {})}
    if "measure_id" in item:
        return {**item, "labels": labels}
    name = str(item.get("normalized_metric") or item.get("original_metric") or "")
    logged = name.lower().startswith("log_")
    value = _number(item.get("normalized_value"))
    low, high = _number(item.get("lower_ci")), _number(item.get("upper_ci"))
    if logged:
        name = name[4:]
        value = math.exp(value) if value is not None else None
        low, high = (math.exp(low) if low is not None else None), (math.exp(high) if high is not None else None)
    record = measure_record(
        report_id=str(item.get("report_id")), index=index, metric=canonical_metric(name), reported_metric=name,
        value=value if value is not None else float("nan"), units=item.get("units"), low=low, high=high,
        se=_number(item.get("standard_error")), se_natural=not logged, evidence_span=str(item.get("evidence_span") or ""),
        location=item.get("source_location"), origin="supplied", labels=labels,
        extra_assumptions=list(item.get("assumptions") or []))
    if value is None:
        record["exclusions"] = ["no numeric value"]
    return record


def asked_for(measure: dict[str, Any], dimension: str) -> str:
    """The category a targeted extraction asked this result for, in one dimension; empty where it was not asked."""
    return str(measure["labels"].get(f"placed_{dimension}") or "")


def _wordings(measures: list[dict[str, Any]], silent: dict[str, dict[str, Any]], dimensions: list[str]) -> dict[str, list[str]]:
    """Each dimension's values as the reports word them, for the harmoniser.

    A result a targeted extraction asked for one group is placed there (``asked_for``),
    and its wording is not harmonised.
    """
    return {d: sorted({str(m["labels"][d]) for m in measures if m["labels"].get(d) not in (None, "") and not asked_for(m, d)}
                      | ({str(dims["outcome"]) for dims in silent.values() if dims.get("outcome")} if d == "outcome" else set()))
            for d in dimensions}


def _options(strategy: dict[str, Any], random_effects: bool) -> dict[str, Any]:
    estimator = str(strategy.get("tau2_estimator") or "REML").upper()
    return {"random_effects": random_effects,
            "tau2_estimator": estimator if estimator in TAU2_ESTIMATORS else "REML",
            "hksj": bool(strategy.get("hksj", True))}


def _faults(measures: list[dict[str, Any]]) -> list[str]:
    issues = []
    for m in measures:
        for reason in (m.get("exclusions") or []) + (["its quote was not found in the document"] if m.get("verified") is False else []) + (
                ["its quote does not print the value"] if m.get("quote_carries_value") is False else []):
            if any(fault in reason for fault in _FAULTS):
                issues.append(f"{m['report_id']}: {m.get('metric_label')} {m.get('original_value')!s}: {reason}")
    return issues


def _narrative_groups(silent: dict[str, dict[str, Any]], category_of, start: int) -> list[dict[str, Any]]:
    """Included studies that gave the synthesis no number, grouped by outcome.

    Leaving them out made a synthesis over studies that reported only in words
    look like a synthesis over nothing. They are part of the evidence base and
    of a narrative synthesis, and the reason they are not in a quantitative
    group is said.
    """
    by_outcome: dict[str, list[str]] = {}
    for key, dims in sorted(silent.items()):
        by_outcome.setdefault(category_of("outcome", {"labels": dims}), []).append(key)
    return [{"group_id": f"group-{start + i}", "report_ids": keys, "study_ids": keys, "measure_ids": [],
             "dimensions": {"outcome": outcome, "metric": None}, "outcome_labels": [], "comparable": False,
             "rationale": "no numeric result with a recognisable metric was extracted from these studies",
             "analysis": {"status": "narrative", "k_studies": len(keys), "k_poolable": 0, "pooled": None,
                          "reason": "no numeric result with a recognisable metric was extracted"}}
            for i, (outcome, keys) in enumerate(sorted(by_outcome.items()), 1)]


def _select_outcomes(selector: Any, strategy: dict[str, Any], measures: list[dict[str, Any]],
                     silent: dict[str, dict[str, Any]], data: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    """Who decides what the synthesis is about, and what they decided.

    The reviewer's declared outcomes when the strategy says so (or declares
    some and names no one else); every outcome reported when it says ``all``;
    otherwise, by default, the agent's critical choice. Returns the strategy
    with the outcomes in effect, and the record of the choice.
    """
    declared = outcomes.declared(strategy)
    mode = strategy.get("outcome_selection") or ("reviewer" if declared else "agent")
    if mode == "reviewer":
        return strategy, {"by": "reviewer" if declared else "none",
                          "reason": None if declared else "the reviewer chose to declare the outcomes and has declared none"}
    if mode == "all":
        return {**strategy, "outcomes": []}, {"by": "none", "reason": "the review groups every outcome reported"}
    if selector is None:
        return {**strategy, "outcomes": []}, {"by": "none", "reason": "no model is configured to choose the outcomes, "
                                              "so every outcome reported forms groups"}
    chosen = selector(outcomes.label_summary(measures, silent), question=str(data.get("research_question") or ""),
                      title=str(data.get("title") or ""), criteria=list(data.get("inclusion_criteria") or []))
    if chosen is None:
        return {**strategy, "outcomes": []}, {
            "by": "none", "model_version": getattr(selector, "model_version", None),
            "reason": "the model could not choose the outcomes, so every outcome reported forms groups"}
    return {**strategy, "outcomes": [{k: o[k] for k in ("name", "definition", "aliases")}
                                     for o in chosen["outcomes"]]}, chosen


def _set_apart(measures: list[dict[str, Any]], silent: dict[str, dict[str, Any]], category_of,
               names: set[str], why: dict[str, str] | None = None) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """The results a synthesis groups, and the ones it lists apart with why.

    ``silent`` -- studies that gave no number -- loses those whose outcome is
    not declared: a narrative group is part of the synthesis too, and one on an
    outcome the review did not ask about belongs with the other results apart.
    """
    kept, additional = [], []
    for m in measures:
        outcome = category_of("outcome", m)
        reason = outcomes.set_aside_reason(m, outcome, names, (why or {}).get(str((m.get("labels") or {}).get("outcome"))))
        if reason:
            additional.append(outcomes.finding(m, outcome, reason))
        else:
            kept.append(m)
    for key, dims in list(silent.items()) if names else []:
        outcome = category_of("outcome", {"labels": dims})
        if outcome not in names:
            given = (why or {}).get(str(dims.get("outcome")))
            additional.append({"report_id": key, "study_id": key, "outcome": dims.get("outcome"), "read_as": outcome,
                               "metric": None, "metric_label": None, "value": None,
                               "reason": f"no numeric result, and set aside by the outcome selector: {given}" if given
                               else f"no numeric result, and its outcome ({outcome}) is not one of the declared "
                                    "synthesis outcomes"})
            silent.pop(key)
    return kept, additional


def comparability_groups(measures: list[dict[str, Any]], group_by: list[str], category_of,
                         rules: outcomes.OutcomeRules | None = None,
                         same: dict[str, list[dict[str, Any]]] | None = None,
                         also: dict[str, dict[str, list[str]]] | None = None) -> dict[tuple[str, ...], list[dict[str, Any]]]:
    """Measures keyed by what makes them comparable: outcome, metric, the protocol's
    ``group_by`` (always including the time point), and -- for a metric in the
    outcome's own units -- the scale it was measured on, last ("" for any other).

    The time point is the outcome's declared window where it has one: every time
    point inside a range shares the window's name, and under "longest" every time
    point does, with each study's longest follow-up ranked first
    (``follow_up_rank``) for the one estimate a study contributes. A mean
    difference or SMD is first turned to run the way its outcome declares
    (:mod:`kherad.agents.synthesis.orientation`), and a mean difference on a
    known range carried onto the range it declares
    (:mod:`kherad.agents.synthesis.rescaling`). Where the outcome lists its
    instruments in order of preference, each measure is ranked by its own
    (``instrument_rank``, :mod:`kherad.agents.synthesis.instruments`), and a
    measure of an outcome the review defines identically under another name is
    a candidate under both (:func:`counted_under_twins`). So is a measure of an
    outcome, or of a ``group_by`` category, that the harmoniser read as one thing
    with another of the reviewer's categories (``same``, :func:`under_same`), and one
    whose own value the harmoniser read as meeting other reviewer categories too
    (``also``): a review counts one result under every outcome it meets.
    """
    rules = rules or outcomes.OutcomeRules()
    windows = rules.windows
    read_as_one = same_as(same, "outcome")

    def outcome_of(m: dict[str, Any]) -> str:
        return m.get("counted_as") or category_of("outcome", m)

    def of(dimension: str, m: dict[str, Any]) -> str:
        window = windows.get(outcome_of(m)) if dimension == "time_horizon" else None
        if window and (window.get("select") == LONGEST or in_window(m["labels"].get("time_horizon"), window)):
            return str(window["label"])
        return outcome_of(m) if dimension == "outcome" else category_of(dimension, m)

    buckets: dict[tuple[str, ...], list[dict[str, Any]]] = {}
    for m in counted_under_twins(measures, lambda m: category_of("outcome", m), rules.twins, read_as_one,
                                 (also or {}).get("outcome")):
        outcome = outcome_of(m)
        if (windows.get(outcome) or {}).get("select") == LONGEST:
            m["follow_up_rank"] = -(duration_days(m["labels"].get("time_horizon")) or 0.0)
        if rules.instruments.get(outcome):
            rank_instrument(m, rules.instruments[outcome], rules.review_wording)
        if rules.directions.get(outcome):
            orient(m, rules.directions[outcome], rules.review_wording)
        if rules.scales.get(outcome):
            carry(m, rules.scales[outcome], rules.review_wording)
        scale = (outcome_scale(m, rules.review_wording) or NOT_REPORTED) if m["normalized_metric"] in SCALE_BOUND else ""
        for placed, copy in under_same(m, {d: of(d, m) for d in group_by}, same, also):
            key = (outcome, m["normalized_metric"], *(placed[d] for d in group_by), scale)
            buckets.setdefault(key, []).append(copy)
    return buckets


def _with_declared(harmonisation: dict[str, Any], strategy: dict[str, Any]) -> dict[str, Any]:
    """The harmonisation with the categories the reviewer declared one thing beside those the model read as one."""
    declared = strategy.get("same_categories") or {}
    if not declared:
        return harmonisation
    same = with_declared(harmonisation.get("same"), declared, outcomes.categories(strategy))
    notes = [f"{dimension}: the reviewer declared {' and '.join(repr(n) for n in names)} one thing the review "
             "analyses under each name; a result under one is a candidate under each"
             for dimension, sets in declared.items() for names in sets]
    return {**harmonisation, **({"same": same} if same else {}), "notes": [*(harmonisation.get("notes") or []), *notes]}


def _who(same: dict[str, list[dict[str, Any]]] | None, dimension: str, category: str) -> str:
    """Who said a category is one thing with another: the reviewer where their declaration is in its reason."""
    entry = next((e for e in (same or {}).get(dimension) or [] if category in (e.get("categories") or [])), {})
    return "the reviewer declared" if DECLARED in str(entry.get("rationale") or "") else "the harmoniser read as"


def under_same(measure: dict[str, Any], placed: dict[str, str], same: dict[str, list[dict[str, Any]]] | None,
               also: dict[str, dict[str, list[str]]] | None = None) -> list[tuple[dict[str, str], dict[str, Any]]]:
    """A measure where it was placed, and a copy under each category the harmoniser read as one with its own,
    or read its own value as meeting too (``also``).

    The first is the measure itself, where its values were placed. Each other is a
    copy that says which category it is counted under and why, so a reader of the
    group can tell a result that was placed there from one that was carried there.
    """
    out = [(placed, measure)]
    for dimension, category in placed.items():
        read = same_as(same, dimension).get(category, ())
        met = [name for name in ((also or {}).get(dimension) or {}).get(str((measure.get("labels") or {}).get(dimension)), ())
               if name != category and name not in read]
        for there, m in list(out):
            for other in [*read, *met]:
                why = (f"which {_who(same, dimension, other)} one thing with {category!r}" if other in read
                       else "which the harmoniser read its own value as meeting too")
                out.append(({**there, dimension: other},
                            {**m, "labels": dict(m.get("labels") or {}), "carried": True,
                             "assumptions": [*(m.get("assumptions") or []),
                                             f"counted also under the {dimension} {other!r}, {why}"]}))
    return out


def counted_under_twins(measures: list[dict[str, Any]], outcome_of, twins: dict[str, tuple[str, ...]],
                        read_as_one: dict[str, tuple[str, ...]] | None = None,
                        also: dict[str, list[str]] | None = None) -> list[dict[str, Any]]:
    """Each measure, and a copy of it under each declared outcome the review defines word for word as its own,
    that the harmoniser read as one thing with it (``read_as_one``), or that the harmoniser read the measure's
    own outcome as meeting too (``also``, keyed by the outcome as reported); the copy says which.

    A review may analyse one outcome twice under two names -- "Mean overall pain
    (0 to 10)" and "Mean overall pain (0 to 10 points)", both "overall knee pain,
    preferentially ... from VAS/NRS/WOMAC/KOOS". A harmoniser placing each
    wording under one name split a trial's VAS into one and its WOMAC pain into
    the other, so neither group held both and the review's order of instruments
    chose nothing. Defined identically, they are one outcome: a measure of
    either is a candidate for both, and the copy says so.
    """
    out = []
    for m in measures:
        out.append(m)
        own = outcome_of(m)
        defined = twins.get(own, ())
        joined = (read_as_one or {}).get(own, ())
        met = (also or {}).get(str((m.get("labels") or {}).get("outcome")), ())
        for twin in dict.fromkeys(t for t in [*defined, *joined, *met] if t != own):
            why = (f"which the review defines as it does {own!r}" if twin in defined
                   else f"which the harmoniser read as one thing with {own!r}" if twin in joined
                   else "which the harmoniser read the reported outcome as meeting too")
            out.append({**m, "labels": dict(m.get("labels") or {}), "counted_as": twin, "carried": True,
                        "assumptions": [*(m.get("assumptions") or []), f"counted also under {twin!r}, {why}"]})
    return out


class SynthesisTool:
    name = "evidence_synthesis"

    def __init__(self, harmoniser: Any = None, selector: Any = None) -> None:
        self.harmoniser = harmoniser or LexicalHarmoniser()
        #: Chooses the outcomes the synthesis is about when the reviewer has not;
        #: ``None`` without a model, and every outcome reported then forms groups.
        self.selector = selector

    def execute(self, state: dict[str, Any], action: Action) -> Observation:
        # A stored key the review declared is looked up as its metric, not as one nobody knows.
        with declared_metrics((action.input.get("strategy") or {}).get("metrics")):
            return self._synthesise(state, action)

    def _synthesise(self, state: dict[str, Any], action: Action) -> Observation:
        data = action.input
        strategy = dict(data.get("strategy") or {})
        links = data.get("report_study_links") or {}
        measures = [coerce(item, data.get("studies") or {}, i) for i, item in enumerate(data.get("measures") or [], 1)]
        for m in measures:
            # A recorded link is the study of record, whatever the measure was built with.
            m["study_id"] = links.get(m["report_id"]) or m.get("study_id") or m["report_id"]
        group_by = [d for d in strategy.get("group_by") or [] if d not in {"outcome", "metric", "time_horizon"}]
        group_by.append("time_horizon")
        named = strategy.get("subgroups")
        subgroups = [d for d in (named if isinstance(named, list) else DEFAULT_SUBGROUPS)
                     if d not in group_by and d not in {"outcome", "metric"}]
        dimensions = list(dict.fromkeys(["outcome", *group_by, *subgroups]))
        studies = {key: dims for key, dims in (data.get("studies") or {}).items() if isinstance(dims, dict)}
        covered = {m["study_id"] for m in measures} | {m["report_id"] for m in measures}
        silent = {key: dims for key, dims in studies.items() if key not in covered}
        values = _wordings(measures, silent, dimensions)
        strategy, selection = _select_outcomes(self.selector, strategy, measures, silent, data)
        # The declared outcomes are the outcome categories; their other names and definitions, and what
        # the reports say of a value beyond its name, go only to a harmoniser that has a use for them.
        extra = {k: v for k, v in (("aliases", outcomes.aliases(strategy)), ("described", described(measures, dimensions)),
                                   ("definitions", outcomes.definitions(strategy))) if v}
        harmonisation = _with_declared(self.harmoniser(values, categories=outcomes.categories(strategy) or None,
                                                       context=str(data.get("research_question") or ""), **extra), strategy)
        mapping = harmonisation.get("mapping") or {}
        if selection["by"] == "agent":
            # The selector placed every wording itself; that one judgement decides
            # the outcome, not a second reading by the harmoniser.
            placed = {label: o["name"] for o in selection["outcomes"] for label in o["aliases"]}
            mapping = {**mapping, "outcome": {**(mapping.get("outcome") or {}), **placed}}

        def category_of(dimension: str, measure: dict[str, Any]) -> str:
            if asked := asked_for(measure, dimension):
                return asked
            label = measure["labels"].get(dimension)
            if label in (None, ""):
                return NOT_REPORTED
            return (mapping.get(dimension) or {}).get(str(label)) or str(label)

        # What the synthesis is about, and the results it sets apart with the reason.
        names = {o["name"] for o in outcomes.declared(strategy)}
        kept, additional = _set_apart(measures, silent, category_of, names,
                                      {x["label"]: x["reason"] for x in selection.get("set_aside") or []})
        buckets = comparability_groups(kept, group_by, category_of, outcomes.OutcomeRules.of(strategy),
                                       harmonisation.get("same"), harmonisation.get("also"))
        dependent = set(data.get("dependent_reports") or [])
        risk, unadjudicated, outcome_risk = judgements(data.get(Phase.RISK_OF_BIAS.collection) or {})
        authorised = bool(data.get("allow_meta_analysis", False))
        options = _options(strategy, bool(data.get("random_effects", True)))
        groups = []
        for index, (key, items) in enumerate(sorted(buckets.items(), key=lambda kv: (-len(kv[1]), kv[0])), 1):
            analysis = analyse(items, metric_key=key[1], authorised=authorised, options=options,
                               subgroup_dimensions=subgroups, category_of=category_of, risk=for_outcome(risk, outcome_risk, key[0]),
                               dependent=dependent, min_studies=max(2, int(strategy.get("min_studies") or 2)),
                               pool_prevalence_dependent=bool(strategy.get("pool_prevalence_dependent", False)),
                               unadjudicated=unadjudicated)
            pooled = analysis["status"] == "pooled"
            groups.append({
                "group_id": f"group-{index}", "report_ids": sorted({m["report_id"] for m in items}),
                "study_ids": sorted({m["study_id"] for m in items}), "measure_ids": [m["measure_id"] for m in items],
                "dimensions": {"outcome": key[0], "metric": key[1], **dict(zip(group_by, key[2:-1])),
                               **({"scale": key[-1]} if key[-1] else {})},
                "outcome_labels": sorted({str(m["labels"].get("outcome")) for m in items if m["labels"].get("outcome")}),
                "comparable": pooled, "rationale": analysis["reason"] or (
                    f"{analysis['k_poolable']} independent studies report {analysis['metric_label']} for this outcome"),
                "analysis": analysis})
        groups.extend(_narrative_groups(silent, category_of, len(groups)))
        issues = _faults(measures)
        if dependent:
            issues.append("possible dependent reports/cohorts require adjudication")
        for study_id, report_ids in sorted(shared_study_reports(links, [m["report_id"] for m in measures]).items()):
            issues.append(f"reports {', '.join(sorted(report_ids))} describe the same study ({study_id}); "
                          "it contributes one estimate per group, never one per report")
        pooled_groups = [g for g in groups if g["comparable"]]
        method = "meta-analysis" if pooled_groups else "descriptive_quantitative" if kept else "narrative"
        result: dict[str, Any] = {"method": method, "n": len(kept), "set_aside": len(additional), "values": measures,
                                  "source_reports": sorted({r for g in (pooled_groups or groups) for r in g["report_ids"]})}
        if pooled_groups:
            head = pooled_groups[0]["analysis"]["pooled"]
            result.update({
                "method": head["method"], "headline_group": pooled_groups[0]["group_id"],
                "pooled_groups": len(pooled_groups), "pooled_estimate": head["estimate"],
                "standard_error": head["se"], "confidence_interval": head["ci"],
                "estimate_natural": head.get("estimate_natural"), "ci_natural": head.get("ci_natural"),
                "heterogeneity": {"q": head["q"], "df": head["df"], "i2_percent": head["i2_percent"], "tau2": head["tau2"]},
                "prediction_interval": head.get("prediction_interval")})
        payload = {
            "method": method, "groups": groups, "validation_issues": issues, "result": result,
            # Listed apart, each with why; never silently dropped.
            "additional_findings": additional,
            # Each study's sensitivity beside its specificity, by outcome.
            "paired_accuracy": paired_accuracy(kept, category_of),
            "declared_outcomes": outcomes.coverage(groups, strategy),
            # Who chose those outcomes, and why each was kept or set aside.
            "outcome_selection": selection,
            Phase.RISK_OF_BIAS.collection: data.get(Phase.RISK_OF_BIAS.collection, {}), "harmonisation": harmonisation,
            "notes": list(data.get("notes") or []) + list(harmonisation.get("notes") or []),
            "analysis_settings": {**options, "group_by": ["outcome", "metric", *group_by], "subgroups": subgroups,
                                  "outcomes": sorted(names),
                                  "min_studies": max(2, int(strategy.get("min_studies") or 2)),
                                  "pool_prevalence_dependent": bool(strategy.get("pool_prevalence_dependent", False)),
                                  "authorised": authorised},
            "decision_rationale": (
                ("The synthesis is about the declared outcomes; results on any other outcome are listed apart as "
                 "additional findings. " if names else
                 "No synthesis outcomes were declared, so every outcome the studies reported forms groups. ")
                + "Each group is one outcome measured with one metric, after harmonising how studies named them. "
                "Results measured on training data, or with a metric the synthesis does not recognise, are listed "
                "apart. A group is pooled when meta-analysis is authorised, the metric does not depend on prevalence, "
                "and at least two independent studies give an estimate with a standard error and a verified quote; "
                "otherwise it is described."),
        }
        # The flat list other phases read (the evidence table): which group each report is in.
        group_index = [{k: g[k] for k in ("group_id", "report_ids", "study_ids", "dimensions", "comparable", "rationale")}
                       for g in groups]
        return Observation(True, result={"state_update": {"synthesis": payload, "synthesis_groups": group_index},
                                         "synthesis": payload, "needs_human": bool(issues)},
                           uncertainty="; ".join(issues) if issues else None,
                           source_references=[m.get("evidence_span") or "" for m in measures])
