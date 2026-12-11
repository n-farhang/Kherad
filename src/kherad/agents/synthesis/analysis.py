"""One comparability group, analysed: pooled where that is defensible, described always.

A group is one outcome measured with one metric. Inside it:

1. **One estimate per study.** A study reporting three models, or reported in
   two papers, is one observation; letting it in three times is a
   unit-of-analysis error that narrows the interval around a result resting on
   less evidence than it appears to. The estimate kept is the study's longest
   follow-up where the outcome's window says so, else one placed in the group
   over one carried there from a category it also meets, else the one the report
   marks primary, else the whole-sample one, else the one that can be pooled,
   else the largest; every other is listed with the reason it was set aside.
2. **What may be pooled.** An estimate needs a standard error on its pooling
   scale, a quote the document contains, a quote that prints its value, and
   an independent study. A metric whose value moves with prevalence (accuracy,
   PPV, NPV, F1, AUPRC) is described and not pooled unless the protocol says
   otherwise.
3. **Pooling**, with the reviewer's authorisation and two or more studies:
   REML with the Hartung-Knapp-Sidik-Jonkman interval by default where more
   than two studies and tau² > 0 (else Wald), a prediction
   interval from three studies, heterogeneity reported as a result. Then
   pre-specified **subgroup** analyses with a test for subgroup differences,
   and **sensitivity** analyses: each study left out in turn, studies at high
   risk of bias left out, and estimates whose standard error rests on an
   assumption left out.
4. **Description**, always: the median, IQR and range of the estimates on the
   metric's own scale, and how many lie on each side of no effect (SWiM).
"""
from __future__ import annotations

from typing import Any

from kherad.domain.evidence.meta_analysis import describe, leave_one_out, pool, subgroup_difference
from kherad.domain.evidence.metrics import from_pooling_scale, metric_of_key
from kherad.domain.risk_judgement import HIGH, UNCLEAR

HIGH_RISK = HIGH
#: SE sources that rest on an assumption about what the paper did not say.
ASSUMED_SE = frozenset({"count", "p value", "event counts"})


def i2_reading(i2: float) -> str:
    """Cochrane Handbook §10.10.2's overlapping bands, as words."""
    if i2 < 30:
        return "might not be important"
    if i2 < 50:
        return "may represent moderate heterogeneity"
    if i2 < 75:
        return "may represent substantial heterogeneity"
    return "considerable heterogeneity"


def _rank(measure: dict[str, Any]) -> tuple[float, int, int, int, int, int, float]:
    labels = measure.get("labels") or {}
    # A declared "longest follow-up" and a declared order of instruments outrank what the
    # paper called primary: they are the protocol's rules. Then a study's own result for
    # the group outranks one carried there from another category it also meets.
    return (measure.get("follow_up_rank") or 0.0,
            measure.get("instrument_rank") or 0,
            1 if measure.get("carried") else 0,
            0 if labels.get("primary") is True else 1,
            0 if not labels.get("subgroup") else 1,
            0 if not measure.get("blocking") else 1,
            -(measure.get("n") or 0))


def blocking_reasons(measure: dict[str, Any], dependent: set[str]) -> list[str]:
    reasons = list(measure.get("exclusions") or [])
    if measure.get("verified") is False:
        reasons.append("its quote was not found in the document")
    if measure.get("quote_carries_value") is False:
        reasons.append("its quote does not print the value")
    if measure.get("report_id") in dependent:
        reasons.append("its report may share participants with another (dependent reports)")
    return reasons


def select_per_study(measures: list[dict[str, Any]], dependent: set[str]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    by_study: dict[str, list[dict[str, Any]]] = {}
    for measure in measures:
        measure["blocking"] = blocking_reasons(measure, dependent)
        by_study.setdefault(measure["study_id"], []).append(measure)
    chosen, set_aside = [], []
    for study, items in sorted(by_study.items()):
        ordered = sorted(items, key=_rank)
        chosen.append(ordered[0])
        kept = ordered[0]
        for other in ordered[1:]:
            why = (f"; the review prefers {kept['instrument']} to {other.get('instrument') or 'an instrument it does not list'}"
                   if kept.get("instrument") and (other.get("instrument_rank") or 0) > (kept.get("instrument_rank") or 0)
                   else "")
            set_aside.append({"measure_id": other["measure_id"], "report_id": other["report_id"], "study_id": study,
                              "value": other.get("normalized_value"), "labels": other.get("labels"),
                              "reason": f"study {study} contributes one estimate to this group; "
                                        f"{kept['measure_id']} was kept{why}"})
    return chosen, set_aside


def _pairs(measures: list[dict[str, Any]]) -> list[tuple[float, float]]:
    return [(m["pooled_value"], m["standard_error"]) for m in measures]


def _pooled(measures: list[dict[str, Any]], metric: Any, options: dict[str, Any]) -> dict[str, Any]:
    result = pool(_pairs(measures), **options)
    out = result.natural(metric) if metric is not None else {**result.__dict__, "pooling_scale": "as supplied"}
    out["studies"] = [m["study_id"] for m in measures]
    out["i2_reading"] = i2_reading(result.i2_percent)
    return out


def _subgroups(measures: list[dict[str, Any]], dimensions: list[str], category_of, metric: Any,
               options: dict[str, Any]) -> list[dict[str, Any]]:
    analyses = []
    for dimension in dimensions:
        buckets: dict[str, list[dict[str, Any]]] = {}
        for m in measures:
            buckets.setdefault(category_of(dimension, m), []).append(m)
        if len(buckets) < 2:
            continue
        pooled, single = {}, []
        for label, items in sorted(buckets.items()):
            if len(items) >= 2:
                pooled[label] = _pooled(items, metric, options)
            else:
                single.append({"subgroup": label, "study": items[0]["study_id"]})
        test = subgroup_difference({label: (p["estimate"], p["se"]) for label, p in pooled.items()})
        analyses.append({"dimension": dimension, "subgroups": pooled, "single_study_subgroups": single,
                         "test_for_subgroup_differences": test,
                         "caution": None if len(measures) >= 10 else
                         f"{len(measures)} studies: fewer than about ten per characteristic, so a subgroup "
                         "difference is weak evidence either way (Cochrane Handbook §10.11.5)"})
    return analyses


def _sensitivity(measures: list[dict[str, Any]], metric: Any, options: dict[str, Any],
                 risk: dict[str, dict[str, str]], unadjudicated: dict[str, set[str]] | None = None) -> dict[str, Any]:
    """Leave-one-out, and the pool without what it is least sure of.

    ``excluding_high_risk_of_bias`` is one analysis per risk-of-bias
    instrument, keyed by its name: a study at high risk under one instrument
    and low under another is left out of the first analysis only, and a study
    an instrument does not fit is not left out of that instrument's. Each
    names the studies it ``left_out``, in ``unadjudicated`` those left out on
    an assessor's judgement no reviewer has adjudicated, and in
    ``unclear_kept`` those it kept although judged at unclear risk.
    """
    out: dict[str, Any] = {}
    loo = leave_one_out(_pairs(measures), [m["study_id"] for m in measures], **options)
    if loo:
        out["leave_one_out"] = [{**row, "estimate_natural": from_pooling_scale(metric, row["estimate"]) if metric else row["estimate"]}
                                for row in loo]

    def without(keep) -> dict[str, Any] | None:
        kept = [m for m in measures if keep(m)]
        if len(kept) == len(measures):
            return None
        return _pooled(kept, metric, options) if len(kept) >= 2 else {"k": len(kept), "note": "fewer than two studies remain"}
    by_instrument = {}
    for instrument, judged in sorted(risk.items()):
        result = without(lambda m, judged=judged: judged.get(m["report_id"]) not in HIGH_RISK)
        if result is not None:
            left = [m for m in measures if judged.get(m["report_id"]) in HIGH_RISK]
            waiting = (unadjudicated or {}).get(instrument, set())
            # Kept in, and said to be: a study the assessor could not settle is not
            # one shown to be at low risk, so the estimate is not "robust to bias" for it.
            by_instrument[instrument] = {**result, "left_out": sorted(m["study_id"] for m in left),
                                         "unadjudicated": sorted(m["study_id"] for m in left
                                                                 if m["report_id"] in waiting),
                                         "unclear_kept": sorted(m["study_id"] for m in measures
                                                                if judged.get(m["report_id"]) in UNCLEAR)}
    if by_instrument:
        out["excluding_high_risk_of_bias"] = by_instrument
    assumed = without(lambda m: m.get("se_source") not in ASSUMED_SE
                      and not any("taken to be" in a for a in m.get("assumptions") or []))
    if assumed is not None:
        out["excluding_assumed_standard_errors"] = assumed
    return out


def _forest(measures: list[dict[str, Any]], weights: list[float] | None, metric: Any) -> list[dict[str, Any]]:
    from kherad.domain.evidence.conversions import z_for
    rows = []
    for index, m in enumerate(measures):
        interval = None
        if m.get("pooled_value") is not None and m.get("standard_error"):
            z = z_for(95.0)
            low, high = m["pooled_value"] - z * m["standard_error"], m["pooled_value"] + z * m["standard_error"]
            interval = [from_pooling_scale(metric, low), from_pooling_scale(metric, high)] if metric else [low, high]
        rows.append({"study_id": m["study_id"], "report_id": m["report_id"], "measure_id": m["measure_id"],
                     "value": m.get("normalized_value"), "interval": interval,
                     "reported_interval": m.get("reported_interval"), "se_source": m.get("se_source"),
                     "weight_percent": weights[index] if weights else None, "labels": m.get("labels")})
    return rows


#: Test-accuracy statistics reported as a pair (Cochrane DTA Handbook ch.11 §11.4).
PAIRED = frozenset({"sensitivity", "specificity"})


def analyse(measures: list[dict[str, Any]], *, metric_key: str, authorised: bool, options: dict[str, Any],
            subgroup_dimensions: list[str], category_of, risk: dict[str, dict[str, str]], dependent: set[str],
            min_studies: int = 2, pool_prevalence_dependent: bool = False,
            unadjudicated: dict[str, set[str]] | None = None) -> dict[str, Any]:
    metric = metric_of_key(metric_key)
    chosen, set_aside = select_per_study(measures, dependent)
    poolable = [m for m in chosen if not m["blocking"]]
    excluded = [{"measure_id": m["measure_id"], "report_id": m["report_id"], "study_id": m["study_id"],
                 "reasons": m["blocking"]} for m in chosen if m["blocking"]]
    notes: list[str] = []
    if metric is not None and metric.note:
        notes.append(f"{metric.label}: {metric.note}")
    reason = None
    if metric is None:
        reason = "the metric is not one this system recognises, so it is compared with nothing"
    elif metric_key in PAIRED:
        # Pooling either alone ignores the threshold that trades one against the
        # other; the standard for test accuracy is a bivariate or HSROC model
        # (Reitsma et al., J Clin Epidemiol 2005; Cochrane DTA Handbook ch.10),
        # which is not fitted here. They are shown as pairs instead.
        reason = ("sensitivity and specificity are a pair: pooled only jointly, by a bivariate or HSROC model, "
                  "which this synthesis does not fit; each study's pair is shown together instead")
    elif not authorised:
        reason = "meta-analysis is not authorised in the synthesis strategy"
    elif metric.prevalence_dependent and not pool_prevalence_dependent:
        reason = (f"{metric.label} depends on the prevalence in each sample, so it is described rather than pooled; "
                  "set pool_prevalence_dependent to pool it anyway")
    elif len(poolable) < min_studies:
        reason = (f"{len(poolable)} of {len(chosen)} studies have a poolable estimate; at least {min_studies} "
                  "independent studies are needed")
    analysis: dict[str, Any] = {
        "metric": metric_key, "metric_label": metric.label if metric else metric_key,
        "pooling_scale": metric.scale if metric else None, "k_studies": len(chosen), "k_poolable": len(poolable),
        "descriptive": describe([m.get("normalized_value") for m in chosen], null=metric.null if metric else None),
        "excluded": excluded, "set_aside": set_aside, "notes": notes,
    }
    if reason:
        analysis.update(status="described", reason=reason, pooled=None,
                        forest=_forest(chosen, None, metric))
        return analysis
    pooled = _pooled(poolable, metric, options)
    if pooled["k"] < 5 and pooled.get("prediction_interval"):
        notes.append("fewer than five studies: the prediction interval is very imprecise (Cochrane Handbook §10.10.4.3)")
    analysis.update(status="pooled", reason=None, pooled=pooled,
                    forest=_forest(poolable, pooled["weights_percent"], metric),
                    subgroup_analyses=_subgroups(poolable, subgroup_dimensions, category_of, metric, options),
                    sensitivity=_sensitivity(poolable, metric, options, risk, unadjudicated))
    return analysis
