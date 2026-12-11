"""Measures from the relational form: arms, outcomes and results.

The extractor copies numbers and never computes one. This module does the
computing, deterministically and visibly, from whatever the paper printed:

* an **effect** with its interval, standard error or p value (an OR, an
  AUROC, a balanced accuracy) becomes a measure as it stands;
* a **2x2 table** (TP, FP, FN, TN) becomes every accuracy measure it
  determines -- sensitivity, specificity, PPV, NPV, accuracy and the
  diagnostic odds ratio -- each with its exact binomial standard error;
* **two arms** with events and totals become an odds ratio, a risk ratio
  and a risk difference; with means and SDs (or medians with quartiles or
  ranges, converted by Luo/Wan) a mean difference and Hedges' g. Only when
  the arms' roles say which is the intervention and which the comparator:
  a contrast whose sign is a guess is not a measure. Several doses or
  schedules of one intervention against one control are first combined into
  one group, as the Cochrane Handbook advises (23.3.4); different
  interventions against one control are each compared with an equal share
  of it, never merged into one arm. An arm that printed only its
  percentage gets the count that percentage stands for when exactly one
  whole count prints it back. Arms are never contrasted at baseline;
* **one group** with events and a total becomes a proportion.

A number computed here is marked ``origin: computed``; its quote is the
arms' quotes, and "does the quote print this value" is not asked of it.
"""
from __future__ import annotations

import math
import re
from typing import Any

from kherad.agents.synthesis.measures import _number, measure_record
from kherad.domain.evidence.conversions import (
    Table2x2,
    diagnostic_measures,
    hedges_g,
    log_odds_ratio,
    log_risk_ratio,
    mean_difference,
    mean_sd_from_quantiles,
    risk_difference,
    sd_from_se,
)
from kherad.domain.evidence.metrics import REGISTRY, Metric, canonical_metric, outcome_without_metric
from kherad.domain.grounding import CITES_ANOTHER_STUDY

TREATED = frozenset({"intervention", "experimental", "treatment", "exposed", "index", "case", "cases", "active"})
CONTROL = frozenset({"control", "comparator", "reference", "unexposed", "placebo", "usual_care", "controls",
                     "usual care", "standard_care", "sham"})


def _role(arm: dict[str, Any]) -> str | None:
    role = str(arm.get("role") or "").strip().lower().replace("-", "_")
    if role in TREATED:
        return "treated"
    if role in CONTROL or role.replace("_", " ") in CONTROL:
        return "control"
    return None


#: How much of an arm's description travels beside its comparison.
ARM_DETAIL_MAX = 200


def arm_detail(arm: dict[str, Any] | None) -> str | None:
    """What a report says of an arm beyond its label, after the label: "Placebo: 12 weeks placebo".

    A comparison is named by its arms' labels, and a report that calls them "Intervention
    group" and "Control group" names nothing by them. What was given is in the arm's
    description, which travels beside the comparison (``comparison_detail``) and never in
    it: the label stays the value a grouping is keyed on.
    """
    label = " ".join(str((arm or {}).get("label") or (arm or {}).get("arm_id") or "").split())
    said = " ".join(str((arm or {}).get("description") or "").split())[:ARM_DETAIL_MAX]
    if not said or said.lower() == label.lower():
        return None
    return f"{label}: {said}"


def two_arm_comparison(arms: dict[str, dict[str, Any]]) -> dict[str, str]:
    """The one comparison a report of two arms can make, named as a contrast computed from them is; else nothing.

    A trial's printed risk ratio was extracted on its intervention arm's row, and its
    comparison became that arm's label alone: "NCPAP", "BiPAP". A grouping keyed on it set
    the estimate apart as naming no comparison, while the contrast computed from the same
    two arms was "NIPPV vs NCPAP". With one intervention arm and one comparator there is
    one comparison an effect between arms can be, so it is named the same way.
    """
    by_role = {_role(arm): arm for arm in arms.values()}
    treated, control = by_role.get("treated"), by_role.get("control")
    if len(arms) != 2 or treated is None or control is None:
        return {}
    said = "; ".join(detail for detail in (arm_detail(treated), arm_detail(control)) if detail)
    return {"comparison": f"{treated.get('label') or treated.get('arm_id')} vs {control.get('label') or control.get('arm_id')}",
            **({"comparison_detail": said} if said else {})}


def _compares_arms(result: dict[str, Any], outcome: dict[str, Any], arm: dict[str, Any] | None) -> bool:
    """Whether a row's effect is a known contrast of two arms that the row names by one arm, or by nothing."""
    effect = result.get("effect") or {}
    metric = canonical_metric(str(effect.get("metric") or outcome.get("measure") or ""))
    named = bool(result.get("comparison")) and not (arm or {}).get("label")
    return _number(effect.get("value")) is not None and metric is not None and metric.family in BETWEEN_ARMS and not named


def _labels(result: dict[str, Any], outcome: dict[str, Any], arm: dict[str, Any] | None,
            base: dict[str, Any]) -> dict[str, Any]:
    labels = {k: v for k, v in base.items() if k != "comparison_detail"}
    # An outcome named for its metric ("Sensitivity") names no outcome: the
    # study's own outcome stands in, and the name as extracted is kept beside it.
    reported = outcome.get("name")
    named = outcome_without_metric(reported)
    if reported and named != " ".join(str(reported).split()):
        labels["outcome_reported"] = reported
    labels.update({k: v for k, v in {
        "outcome": named or base.get("outcome") or outcome_without_metric(outcome.get("definition")) or reported,
        "outcome_kind": outcome.get("kind"),
        "outcome_definition": outcome.get("definition"),
        # The instrument's range and units: a mean difference is comparable only on one scale.
        "scale": outcome.get("units"),
        # Which way the scale runs, as the report states it: a difference is turned to the review's.
        "direction": outcome.get("direction"),
        "time_horizon": result.get("timepoint") or outcome.get("timepoint") or base.get("time_horizon"),
        "subgroup": result.get("subgroup"),
        "analysis": result.get("analysis"),
        "comparison": (arm or {}).get("label") or result.get("comparison"),
        "comparison_detail": arm_detail(arm) if (arm or {}).get("label") else None,
        "adjusted": result.get("adjusted"),
        # The analysis group a targeted extraction asked for (extraction/by_group.py): where it is placed.
        "placed_outcome": outcome.get("asked_outcome"),
        "placed_comparison": outcome.get("asked_comparison"),
    }.items() if v not in (None, "")})
    if result.get("is_primary") is not None:
        labels["primary"] = bool(result.get("is_primary"))
    return labels


def _mean_sd(result: dict[str, Any], n: float | None) -> tuple[float, float, list[str]] | None:
    """An arm's mean and SD, from a mean with SD or SE, or from a median."""
    mean, sd = _number(result.get("mean")), _number(result.get("sd"))
    if mean is not None and sd is not None:
        return mean, sd, []
    se = _number(result.get("se"))
    if mean is not None and se is not None and n:
        converted = sd_from_se(se, n)
        if converted is not None:
            return mean, converted, [f"SD derived from the reported SE of the mean and n = {n:g}"]
    median = _number(result.get("median"))
    if median is not None and n:
        derived = mean_sd_from_quantiles(n, median, q1=_number(result.get("q1")), q3=_number(result.get("q3")),
                                         minimum=_number(result.get("min")), maximum=_number(result.get("max")))
        if derived is not None and derived.se is not None:
            return derived.value, derived.se, [derived.how, *derived.assumptions]
    return None


def _contrasts(pair: tuple[dict[str, Any], dict[str, Any]], arms: dict[str, dict[str, Any]], report_id: str,
               start: int, labels: dict[str, Any], verified: bool | None, design: str = "") -> list[dict[str, Any]]:
    treated, control = pair
    arm_t, arm_c = arms[str(treated.get("arm_id"))], arms[str(control.get("arm_id"))]
    n_t = _number(treated.get("n")) or _number(arm_t.get("n_analysed"))
    n_c = _number(control.get("n")) or _number(arm_c.get("n_analysed"))
    quote = " … ".join(str(r.get("evidence_span") or "") for r in pair if r.get("evidence_span"))
    said = "; ".join(detail for detail in (arm_detail(arm_t), arm_detail(arm_c)) if detail)
    labels = {**labels, "comparison": f"{arm_t.get('label') or arm_t.get('arm_id')} vs "
                                      f"{arm_c.get('label') or arm_c.get('arm_id')}",
              **({"comparison_detail": said} if said else {})}
    candidates: list[tuple[str, Any, list[str]]] = []
    e_t, e_c = _number(treated.get("events")), _number(control.get("events"))
    if e_t is not None and e_c is not None and n_t and n_c:
        candidates.append(("odds_ratio", log_odds_ratio(e_t, n_t, e_c, n_c), []))
        # Sampled on the outcome, a case-control study fixes the proportion of
        # cases itself: its odds ratio is estimable and its risks are not.
        if design != "case_control":
            candidates += [("risk_ratio", log_risk_ratio(e_t, n_t, e_c, n_c), []),
                           ("risk_difference", risk_difference(e_t, n_t, e_c, n_c), [])]
    else:
        a, b = _mean_sd(treated, n_t), _mean_sd(control, n_c)
        if a and b and n_t and n_c:
            notes = a[2] + b[2]
            candidates += [("mean_difference", mean_difference(a[0], a[1], n_t, b[0], b[1], n_c), notes),
                           ("standardised_mean_difference", hedges_g(a[0], a[1], n_t, b[0], b[1], n_c), notes)]
    # How an arm's numbers were reached before they were compared: a count from a share,
    # or several intervention arms made one.
    derived_from = [note for row in pair for note in row.get("_assumptions") or []]
    if treated.get("_combined"):
        derived_from.append(f"{treated['_combined']} intervention arms combined into one group against the shared "
                            "control (Cochrane Handbook 23.3.4)")
    out: list[dict[str, Any]] = []
    for key, derived, notes in candidates:
        if derived is None:
            continue
        notes = [*derived_from, *notes]
        metric = REGISTRY[key]
        natural = math.exp(derived.value) if metric.scale == "log" else derived.value
        record = measure_record(
            report_id=report_id, index=start + len(out), metric=metric, reported_metric=metric.label,
            value=natural, se=derived.se, se_natural=False, n=(n_t or 0) + (n_c or 0), evidence_span=quote,
            location=treated.get("location"), verified=verified, origin="computed:arms", labels=labels,
            extra_assumptions=[derived.how, *derived.assumptions, *notes])
        record["quote_carries_value"] = None
        out.append(record)
    return out


#: A metric named only as a difference between the groups, with nothing saying of what.
_BARE_DIFFERENCE = re.compile(
    r"^(?:(?:adjusted|unadjusted|estimated|absolute|treatment|between[- ]groups?|group|net)\s+)*difference"
    r"(?:\s+(?:between|in)\s+(?:the\s+)?(?:two\s+)?(?:groups?|arms?|change|changes))?$", re.I)


def contrast_metric(name: str, outcome: dict[str, Any], arm: dict[str, Any] | None) -> tuple[Metric | None, list[str]]:
    """The metric a result's name denotes, with any reading the name alone did not give.

    A trial's table often heads its between-group column "Difference". Of a
    continuous outcome, a difference between two arms is a difference in means,
    whatever the column says; set aside as unrecognised, it took a trial's whole
    contrast out of its group. So a bare "difference", on a result that compares
    the arms (no arm of its own) of an outcome extracted as continuous, is read as
    a mean difference, and the measure says so. Of a binary outcome it stays
    unread: a risk difference may be printed as a fraction or in percentage points,
    and nothing in the name says which.
    """
    metric = canonical_metric(name)
    text = " ".join(re.sub(r"[_\-]+", " ", str(name or "")).split())
    if metric is not None or arm is not None or outcome.get("kind") != "continuous" or not _BARE_DIFFERENCE.match(text):
        return metric, []
    return REGISTRY["mean_difference"], [f"a between-arm {name!r} of a continuous outcome read as a mean difference"]


def _single(result: dict[str, Any], outcome: dict[str, Any], arm: dict[str, Any] | None, report_id: str,
            index: int, labels: dict[str, Any], verified: bool | None) -> list[dict[str, Any]]:
    """What one result row says by itself: a reported effect, a 2x2 table, or a proportion."""
    out: list[dict[str, Any]] = []
    effect = result.get("effect") or {}
    quote, location = str(result.get("evidence_span") or ""), result.get("location")
    n = _number(result.get("n")) or _number((arm or {}).get("n_analysed"))
    n_events, n_non = _number(result.get("n_events")), _number(result.get("n_non_events"))
    reported = set()
    value = _number(effect.get("value"))
    if value is not None:
        name = str(effect.get("metric") or outcome.get("measure") or "")
        metric, read_as = contrast_metric(name, outcome, arm)
        out.append(measure_record(
            report_id=report_id, index=index + len(out), metric=metric, reported_metric=name or "unnamed", value=value,
            units=effect.get("units") or outcome.get("units"), low=_number(effect.get("ci_low")),
            high=_number(effect.get("ci_high")), level=_number(effect.get("ci_level")) or 95.0,
            se=_number(effect.get("se")), p=_number(effect.get("p")), n=n, evidence_span=quote, location=location,
            verified=verified, origin="reported", labels=labels, n_events=n_events, n_non_events=n_non,
            extra_assumptions=read_as))
        if metric is not None:
            reported.add(metric.key)
    found = [_number(result.get(k)) for k in ("tp", "fp", "fn", "tn")]
    cells = [c for c in found if c is not None]
    if len(cells) == 4:
        tp, fp, fn, tn = cells
        raw = {"sensitivity": (tp, tp + fn), "specificity": (tn, tn + fp), "ppv": (tp, tp + fp),
               "npv": (tn, tn + fn), "accuracy": (tp + tn, tp + fp + fn + tn)}
        for key, derived in diagnostic_measures(Table2x2(tp, fp, fn, tn)).items():
            if key in reported:
                continue
            metric = REGISTRY[key]
            natural = math.exp(derived.value) if key not in raw else raw[key][0] / raw[key][1]
            record = measure_record(
                report_id=report_id, index=index + len(out), metric=metric, reported_metric=metric.label,
                value=natural, se=derived.se, se_natural=False, n=sum(cells), evidence_span=quote,
                location=location, verified=verified, origin="computed:2x2", labels=labels,
                extra_assumptions=[derived.how, *derived.assumptions], pooled=derived.value)
            record["quote_carries_value"] = None
            out.append(record)
    events = _number(result.get("events"))
    if value is None and not out and arm is None and events is not None and n:
        record = measure_record(
            report_id=report_id, index=index + len(out), metric=REGISTRY["proportion"], reported_metric="proportion",
            value=events / n, n=n, evidence_span=quote, location=location, verified=verified,
            origin="computed:events", labels=labels)
        record["quote_carries_value"] = None
        out.append(record)
    return out


#: Metric families that compare two groups. A per-arm result carrying one is already the
#: contrast; one carrying anything else -- the arm's own proportion or mean -- still has
#: its arm paired with the other.
BETWEEN_ARMS = frozenset({"ratio", "difference"})


def _between_arms(effect: dict[str, Any], outcome: dict[str, Any]) -> bool:
    """Whether an arm's result reports an effect that compares it with another arm.

    A model often writes an arm's own share beside its counts, "4 (10%)" read as a
    proportion of 0.10. Taking that as the arm's effect kept its counts out of every
    contrast, and two arms with 4/41 and 0/38 became two proportions and no risk
    ratio. An effect of no known metric still counts as one, as before.
    """
    if _number(effect.get("value")) is None:
        return False
    metric = canonical_metric(str(effect.get("metric") or outcome.get("measure") or ""))
    return metric is None or metric.family in BETWEEN_ARMS


#: A time point before anyone was treated. Two arms' values there describe how randomisation
#: fell, not what the intervention did: a contrast of them is never an effect.
BASELINE = re.compile(r"^\s*(baseline|pre[- ]?(intervention|treatment|operative|injection|randomi[sz]ation)?|"
                      r"at (entry|randomi[sz]ation|enrol?ment)|before (treatment|intervention|injection)|"
                      r"(day|week|month) 0)\s*$", re.I)


def is_baseline(timepoint: Any) -> bool:
    return bool(BASELINE.match(str(timepoint or "")))


#: Words that name an arm's own share of its participants, not a comparison with another arm.
_SHARE_WORDS = ("%", "percent", "proportion", "rate", "incidence", "prevalence", "risk")
_COMPARING_WORDS = ("ratio", "difference", "versus", " vs", "relative", "odds", "hazard", "reduction")


def _decimals(value: Any) -> int:
    text = str(value).strip()
    return len(text.split(".", 1)[1]) if "." in text else 0


def events_from_share(result: dict[str, Any], outcome: dict[str, Any], n: float | None) -> tuple[float, str] | None:
    """An arm's event count from the share of the arm it printed instead, with how; ``None`` when it is not one.

    "15%" of 140 is 21 events, and is kept only when exactly one reading -- a
    percentage or a fraction -- gives a whole count that prints the share back
    at the precision the paper printed it. A share that fits no count, or fits
    as either, is left as it was: a guessed count is not a count.
    """
    effect = result.get("effect") or {}
    value = _number(effect.get("value"))
    name = str(effect.get("metric") or outcome.get("measure") or "").lower()
    if value is None or not n or _number(result.get("events")) is not None or value < 0:
        return None
    if not any(w in name for w in _SHARE_WORDS) or any(w in name for w in _COMPARING_WORDS):
        return None
    places = _decimals(effect.get("value"))
    fits = []
    # A metric that says which it is is read only that way; "rate" or "risk" could be either.
    scales = (100.0,) if "%" in name or "percent" in name else (1.0,) if "proportion" in name else (100.0, 1.0)
    for scale in scales:
        events = round(value / scale * n)
        if 0 <= events <= n and round(events / n * scale, places) == round(value, places):
            fits.append((float(events), f"{events:g} events derived from the reported {value:g}"
                                        f"{'%' if scale == 100 else ' (a fraction)'} of n = {n:g}"))
    return fits[0] if len(fits) == 1 else None


#: Words that say how much, how often or which group, never what was given.
_DOSE_WORDS = re.compile(r"\b(?:mg|g|mcg|ug|ng|ml|l|iu|units?|cells?|doses?|dosage|daily|once|twice|weekly|monthly|"
                         r"bid|tid|qid|qd|per|kg|every|weeks?|days?|hours?|h|times|x|low|high|medium|moderate|"
                         r"standard|regimen|group|arm)\b")


def intervention_name(label: Any) -> str:
    """An arm's label without its dose, schedule or group word: "Varenicline 0.5 mg twice daily" is "varenicline"."""
    text = re.sub(r"\S*\d\S*", " ", str(label or "").lower())
    return " ".join(re.sub(r"[^a-z]+", " ", _DOSE_WORDS.sub(" ", text)).split())


def variants_of_one(rows: list[dict[str, Any]], arms: dict[str, dict[str, Any]]) -> bool:
    """Whether intervention arms are one intervention at several doses or schedules, by their labels.

    Only those are combined against a shared control (Cochrane Handbook 23.3.4:
    "all relevant experimental intervention groups"). Two different drugs
    against one placebo merged into one arm average a benefit with a harm.
    """
    names = {intervention_name(arms[str(r["arm_id"])].get("label")) for r in rows}
    # Labels that are nothing but doses ("low dose", "high dose") name the same intervention.
    return len(names) == 1


def split_control(row: dict[str, Any], arm: dict[str, Any], parts: int) -> dict[str, Any] | None:
    """The shared control's row with its total and events divided among ``parts`` comparisons (Handbook 23.3.4).

    Each intervention arm is then compared with its share of the control, so the
    control's participants are counted once across the comparisons, not ``parts`` times.
    """
    n = _number(row.get("n")) or _number(arm.get("n_analysed"))
    if not n:
        return None
    events = _number(row.get("events"))
    return {**row, "n": n / parts, "events": events / parts if events is not None else None,
            "_assumptions": [*(row.get("_assumptions") or []),
                             f"the shared control (n = {n:g}) split into {parts} equal parts, one per intervention arm "
                             "(Cochrane Handbook 23.3.4)"]}


def _split_contrasts(treated: list[dict[str, Any]], control: dict[str, Any], arms: dict[str, dict[str, Any]],
                     report_id: str, start: int, design: str) -> list[dict[str, Any]]:
    """Each of several different intervention arms against its share of one control."""
    share = split_control(control, arms[str(control["arm_id"])], len(treated))
    out: list[dict[str, Any]] = []
    for row in treated if share is not None else []:
        verified = None if row["_verified"] is None or control["_verified"] is None else bool(
            row["_verified"] and control["_verified"])
        labels = {k: v for k, v in row["_labels"].items() if k not in {"comparison", "comparison_detail"}}
        out.extend(_contrasts((row, share), arms, report_id, start + len(out), labels, verified, design))
    return out


def combined_arm(rows: list[dict[str, Any]], arms: dict[str, dict[str, Any]]) -> tuple[dict[str, Any], dict[str, Any]] | None:
    """Several intervention arms as one group against a shared control, the Cochrane Handbook's way (23.3.4).

    Counts and totals add; means and SDs combine by the Handbook's formula
    (Table 6.5.a). ``None`` when the arms do not all give the same kind of
    number with a total, so nothing is combined from part of them.
    """
    sizes = [_number(r.get("n")) or _number(arms[str(r["arm_id"])].get("n_analysed")) for r in rows]
    if not all(sizes):
        return None
    ids = [str(r["arm_id"]) for r in rows]
    arm = {"arm_id": "+".join(ids), "role": "intervention", "n_analysed": sum(sizes),
           "label": " + ".join(str(arms[i].get("label") or i) for i in ids),
           "description": " + ".join(str(arms[i]["description"]) for i in ids if arms[i].get("description")) or None}
    base = {**rows[0], "arm_id": arm["arm_id"], "n": sum(sizes), "_combined": len(rows),
            "evidence_span": " … ".join(str(r.get("evidence_span") or "") for r in rows if r.get("evidence_span"))}
    events = [_number(r.get("events")) for r in rows]
    if all(e is not None for e in events):
        return arm, {**base, "events": sum(events), "mean": None, "sd": None}
    spread = [_mean_sd(r, n) for r, n in zip(rows, sizes)]
    if not all(spread):
        return None
    total, mean, sd = sizes[0], spread[0][0], spread[0][1]
    for n2, (m2, sd2, _) in zip(sizes[1:], spread[1:]):
        pooled = total + n2
        sd = math.sqrt(((total - 1) * sd ** 2 + (n2 - 1) * sd2 ** 2 + total * n2 / pooled * (mean - m2) ** 2) / (pooled - 1))
        mean, total = (total * mean + n2 * m2) / pooled, pooled
    return arm, {**base, "mean": mean, "sd": sd, "se": None, "median": None, "events": None}


def relational_measures(structured: dict[str, Any], report_id: str, *, labels: dict[str, Any] | None = None,
                        outcome_name: str | None = None) -> tuple[list[dict[str, Any]], list[str]]:
    """``(measures, notes)`` from one report's relational extraction."""
    outcomes = {str(o.get("outcome_id")): o for o in structured.get("outcomes") or [] if isinstance(o, dict)}
    arms = {str(a.get("arm_id")): a for a in structured.get("arms") or [] if isinstance(a, dict)}
    verification = structured.get("verification") or {}
    ungrounded = set(verification.get("ungrounded") or [])
    # A result quoted from the paper's comparison with prior work: another
    # study's number. Kept, and shown, but never pooled as this study's.
    cited = set(verification.get("cites_other_study") or [])
    wanted = (outcome_name or "").strip().lower()
    base = dict(labels or {})
    measures: list[dict[str, Any]] = []
    notes: list[str] = []
    by_contrast: dict[tuple[Any, ...], list[dict[str, Any]]] = {}
    for position, result in enumerate(structured.get("results") or [], 1):
        if not isinstance(result, dict):
            continue
        outcome = outcomes.get(str(result.get("outcome_id") or ""), {})
        name = str(outcome.get("name") or result.get("outcome_id") or "")
        if wanted and wanted not in name.lower():
            continue
        verified = (f"result {position}" not in ungrounded) if verification else None
        arm = arms.get(str(result.get("arm_id"))) if result.get("arm_id") is not None else None
        row_labels = _labels(result, outcome, arm, base)
        if (whole := two_arm_comparison(arms)) and _compares_arms(result, outcome, arm):
            row_labels = {**{k: v for k, v in row_labels.items() if k != "comparison_detail"}, **whole}
        own = _single(result, outcome, arm, report_id, len(measures) + 1, row_labels, verified)
        if f"result {position}" in cited:
            for measure in own:
                measure["exclusions"] = [*(measure.get("exclusions") or []), CITES_ANOTHER_STUDY]
        measures.extend(own)
        share = None if arm is None else events_from_share(
            result, outcome, _number(result.get("n")) or _number(arm.get("n_analysed")))
        if share is not None:
            result = {**result, "events": share[0], "effect": {}, "_assumptions": [share[1]]}
        if arm is not None and is_baseline(result.get("timepoint")):
            continue   # described, never contrasted
        if arm is not None and not _between_arms(result.get("effect") or {}, outcome):
            key = (result.get("outcome_id"), result.get("timepoint"), result.get("subgroup"), result.get("analysis"))
            by_contrast.setdefault(key, []).append({**result, "_verified": verified, "_labels": row_labels})
    for key, rows in by_contrast.items():
        roles = {r["arm_id"]: _role(arms[str(r["arm_id"])]) for r in rows}
        treated = [r for r in rows if roles[r["arm_id"]] == "treated"]
        control = [r for r in rows if roles[r["arm_id"]] == "control"]
        pairing, paired = arms, len(rows) == 2
        if len(treated) > 1 and len(control) == 1 and len(rows) == len(treated) + 1 and not variants_of_one(treated, arms):
            measures.extend(_split_contrasts(treated, control[0], arms, report_id, len(measures) + 1,
                                             str(structured.get("design") or "")))
            continue
        if len(treated) > 1 and len(control) == 1 and len(rows) == len(treated) + 1:
            combined = combined_arm(treated, arms)
            if combined is not None:
                pairing, paired = {**arms, combined[0]["arm_id"]: combined[0]}, True
                treated = [{**combined[1], "_verified": None if any(r["_verified"] is None for r in treated)
                            else all(r["_verified"] for r in treated)}]
        if paired and len(treated) == 1 and len(control) == 1:
            verified = None if treated[0]["_verified"] is None else bool(treated[0]["_verified"] and control[0]["_verified"])
            labels_c = {k: v for k, v in treated[0]["_labels"].items() if k not in {"comparison", "comparison_detail"}}
            measures.extend(_contrasts((treated[0], control[0]), pairing, report_id, len(measures) + 1, labels_c, verified,
                                       str(structured.get("design") or "")))
        elif len(rows) >= 2:
            outcome_name = outcomes.get(str(key[0]), {}).get("name") or key[0]
            notes.append(f"{report_id}: arm-level results for {outcome_name!s} were not combined into a contrast, because "
                         "the arms' roles do not say which is the intervention and which the comparator"
                         + (" (more than two arms)" if len(rows) > 2 else ""))
    return measures, notes
