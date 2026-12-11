"""Synthesis: what was pooled, and whether it was allowed to be."""
from __future__ import annotations

from typing import Any

from kherad.domain import citation
from kherad.domain.derivations.context import StageContext, stage
from kherad.domain.evidence.metrics import REGISTRY
from kherad.domain.state.keys import StateKey

#: How many estimates the overview carries. It is polled every few seconds, so
#: a synthesis over thousands of reports must not put all of them on the wire;
#: the full set stays in the synthesis result.
MEASURE_LIMIT = 100


def build(context: StageContext) -> dict[str, Any]:
    validation_issues = (context.synthesis or {}).get("validation_issues", []) if isinstance(context.synthesis, dict) else []
    if context.state.get(StateKey.SYNTHESIS_APPROVED):
        synthesis_status = "completed_with_warnings" if validation_issues else "completed"
    elif "synthesis" in context.pending_stages:
        synthesis_status = "awaiting_human"
    elif context.failed_stage == "synthesis":
        synthesis_status = "blocked" if context.status == "blocked" else "retrying"
    elif context.synthesis and validation_issues:
        synthesis_status = "needs_verification"
    elif context.synthesis:
        synthesis_status = "active"
    else:
        synthesis_status = "pending"
    synthesis: dict[str, Any] = context.synthesis if isinstance(context.synthesis, dict) else {}
    groups = synthesis.get("groups") or []
    raw_result = synthesis.get("result")
    result: dict[str, Any] = raw_result if isinstance(raw_result, dict) else {}
    comparable = [g for g in groups if isinstance(g, dict) and g.get("comparable")]
    # A group of studies that gave no number carries an outcome of "not reported"
    # and no metric: that is not a dimension the synthesis grouped on.
    dimensioned = [g for g in groups if isinstance(g, dict)
                   and any(v not in (None, "", "not reported") for v in (g.get("dimensions") or {}).values())]
    synth = stage("synthesis", "Synthesis", synthesis_status, metrics={
        "method": synthesis.get("method"),
        "groups": len(groups),
        "validation_issues": len(validation_issues),
        # Three numbers said a synthesis had happened without saying whether it
        # covered anything. These say what it stood on, so an empty synthesis
        # reads as empty on the page rather than as a completed phase.
        "pooled": result.get("n"),
        "comparable_groups": len(comparable),
        "dimensioned_groups": len(dimensioned),
        "decision_rationale": synthesis.get("decision_rationale"),
        # What the last synthesis pooled with, so the page can say when the
        # saved meta-analysis settings have changed since and a re-run is due.
        "pooling_settings": _pooling_settings(synthesis.get("analysis_settings")),
        # The estimates themselves. The synthesis result held them and the page
        # showed a method and a count, so a review whose whole quantitative
        # output was four numbers displayed none of them.
        "measures_total": len(result.get("values") or []),
        "measures": [{"report_id": m.get("report_id"),
                      "value": m.get("normalized_value"), "metric": m.get("normalized_metric"),
                      "standard_error": m.get("standard_error"),
                      "interval": m.get("reported_interval") or (
                          [m.get("lower_ci"), m.get("upper_ci")] if m.get("lower_ci") is not None else None),
                      "derived": bool(m.get("assumptions")),
                      "assumptions": list(m.get("assumptions") or []),
                      "metric_label": m.get("metric_label"), "pooling_scale": m.get("pooling_scale"),
                      "outcome": (m.get("labels") or {}).get("outcome"),
                      "not_poolable": list(m.get("exclusions") or [])}
                     for m in (result.get("values") or [])[:MEASURE_LIMIT] if isinstance(m, dict)],
        "group_detail": [_group_detail(g, context.state.get(StateKey.RECORDS) or {}) for g in groups
                         if isinstance(g, dict)],
        # The page's results, one section per outcome: what to plot and what to tabulate.
        "outcome_sections": outcome_sections(synthesis, context.state.get(StateKey.RECORDS) or {}),
        # What the synthesis is about and what it set apart. Only where the synthesis
        # made them, so one made before either existed derives what it derived then.
        **({"declared_outcomes": synthesis["declared_outcomes"]} if synthesis.get("declared_outcomes") else {}),
        # Who chose them, with the agent's rationale and what it set aside.
        **({"outcome_selection": synthesis["outcome_selection"]} if synthesis.get("outcome_selection") else {}),
        **({"additional_findings": [_finding_row(f, context.state.get(StateKey.RECORDS) or {})
                                    for f in synthesis["additional_findings"] if isinstance(f, dict)]}
           if synthesis.get("additional_findings") else {}),
        # Only where the synthesis made one: a review synthesised before
        # harmonisation existed derives exactly what it derived then.
        **({"harmonisation": _harmonisation(synthesis["harmonisation"])} if synthesis.get("harmonisation") else {}),
    })
    for issue in validation_issues:
        synth["warnings"].append(str(issue))
    # A synthesis made before results were set apart still carries its unrecognised
    # metrics as groups; one made since lists them as additional findings.
    additional = [f for f in synthesis.get("additional_findings") or [] if isinstance(f, dict)]
    unrecognised = sorted({str(metric)[len("unrecognised:"):] for metric in
                           [(g.get("dimensions") or {}).get("metric") for g in groups if isinstance(g, dict)]
                           + [f.get("metric") for f in additional]
                           if str(metric or "").startswith("unrecognised:")})
    if unrecognised:
        synth["warnings"].append(
            f"{len(unrecognised)} reported metric(s) are not ones the synthesis recognises and are compared with "
            f"nothing: {', '.join(unrecognised[:10])}. Check the extraction; where one is a real measure of this "
            "review, declare it as a metric in the synthesis strategy, with its unit, and its results are grouped.")
    declared = [d for d in synthesis.get("declared_outcomes") or [] if isinstance(d, dict)]
    selection = synthesis.get("outcome_selection") if isinstance(synthesis.get("outcome_selection"), dict) else {}
    if synthesis and groups and not declared and not (synthesis.get("analysis_settings") or {}).get("outcomes"):
        why = selection.get("reason")
        synth["warnings"].append(
            ("Nothing chose the outcomes this synthesis is about" + (f": {why}" if why else "") + ". "
             if selection else "No synthesis outcomes are declared, so every outcome the included studies reported "
             "forms its own groups, including results the review did not ask about. ")
            + "Let the agent choose them, or declare them, on the Synthesis page, and re-run the synthesis.")
    harmonisation = synthesis.get("harmonisation") if isinstance(synthesis.get("harmonisation"), dict) else {}
    if harmonisation.get("unplaced"):
        synth["warnings"].append(
            f"The harmonising model placed none of the values of {', '.join(map(str, harmonisation['unplaced']))}, "
            "even asked again, so they were grouped by their words alone: differently worded descriptions of one "
            "outcome or comparison were kept apart, and studies that belong together may not have been pooled. "
            "Re-run the synthesis before approving it.")
    missing = [d["name"] for d in declared if not d.get("studies")]
    if missing:
        synth["warnings"].append(
            f"No included study reported {', '.join(missing)}: a gap in the evidence, not a fault in the synthesis.")
    synth["warnings"].extend(_kept_apart(declared))
    # Two different situations both end with nothing pooled, and only one of
    # them is a fault. A group carrying no dimension at all means the reports
    # were never extracted against the fields the synthesis groups on; groups
    # that each carry a full set and simply differ mean the evidence base is
    # heterogeneous, and a narrative synthesis is then the defensible result
    # rather than a problem to report. Warning about the second would train
    # reviewers to ignore the first.
    if synthesis and not comparable and groups and not dimensioned:
        covered = sum(len(g.get("report_ids") or []) for g in groups if isinstance(g, dict))
        synth["warnings"].append(
            f"Nothing was pooled and no group carries a single data item: the {covered} report(s) were "
            "extracted without the fields the synthesis groups on (an outcome, and a metric with its value). "
            "Add them to the protocol's extraction schema, or extract relationally, and re-run extraction; "
            "until then this synthesis says nothing about the evidence.")
    return synth


#: How each characteristic a group is keyed on is said, and what a reviewer who treats its values as one can do.
_APART = {"time_horizon": ("time point", "declare the outcome's time window"),
          "comparison": ("comparison", "name the comparison's categories"),
          "subgroup": ("subgroup", "leave subgroup out of the grouping"),
          "population": ("population", "name the population's categories")}
#: How many outcomes one warning names.
APART_LIMIT = 8


def _kept_apart(declared: list[dict[str, Any]]) -> list[str]:
    """One warning for the declared outcomes several studies reported and none was pooled for, by what differs.

    Differing evidence is a finding, and a synthesis that pools nothing for it is not at
    fault. This says only the narrower thing a reviewer can act on: the same outcome, the
    same metric, two or more studies, and a characteristic that put each in a group alone.
    """
    by_reason: dict[str, list[str]] = {}
    for outcome in declared:
        for split in outcome.get("kept_apart") or []:
            for dimension in split.get("by") or {}:
                by_reason.setdefault(dimension, []).append(str(outcome.get("name")))
    if not by_reason:
        return []
    parts = []
    for dimension, names in sorted(by_reason.items()):
        said, remedy = _APART.get(dimension, (dimension.replace("_", " "), "name its categories"))
        unique = list(dict.fromkeys(names))
        listed = ", ".join(unique[:APART_LIMIT]) + (f" and {len(unique) - APART_LIMIT} more" if len(unique) > APART_LIMIT else "")
        parts.append(f"by {said} ({listed}; to treat them as one, {remedy})")
    return ["Two or more studies reported the same declared outcome with the same metric and none was pooled, because "
            "each stands in a group of its own: " + "; ".join(parts) + ". This is right where the studies differ in "
            "what they measured, and a loss where they do not: check each on the Synthesis page, then re-run the "
            "synthesis."]


def _plotted(group: dict[str, Any]) -> bool:
    """Whether a group earns a figure: pooled, or a discrimination measure more than one study reported.

    Sensitivity and specificity are drawn as pairs instead, and a metric that
    moves with prevalence (accuracy, PPV, NPV, F1) is tabulated: a figure of
    numbers that cannot be compared across samples invites the comparison.
    """
    metric = REGISTRY.get(str(group.get("metric")))
    if group.get("status") == "pooled":
        return True
    return bool(metric and metric.family == "discrimination" and not metric.prevalence_dependent
                and (group.get("studies") or 0) > 1)


def outcome_sections(synthesis: dict[str, Any], records: dict[str, Any]) -> list[dict[str, Any]]:
    """The results, one section per outcome, in the order the review declared them.

    Each section holds its sensitivity/specificity pairs (for one coupled plot
    and one ROC-space plot), the groups that earn a figure of their own, and a
    table of every other metric reported for it. With no outcomes declared, every
    outcome the synthesis grouped gets a section, the best-reported first.
    """
    groups = [_group_detail(g, records) for g in synthesis.get("groups") or [] if isinstance(g, dict)]
    for group in groups:
        group["metric"] = (group.get("dimensions") or {}).get("metric")
    paired = synthesis.get("paired_accuracy") or {}
    # A synthesis made before pairs were kept has none; its sensitivity and
    # specificity are tabulated rather than left out of every section.
    drawn_as_pairs = {"sensitivity", "specificity"} if "paired_accuracy" in synthesis else set()
    declared = [d for d in synthesis.get("declared_outcomes") or [] if isinstance(d, dict)]
    names = [d["name"] for d in declared] or sorted(
        {str((g.get("dimensions") or {}).get("outcome")) for g in groups},
        # The best-reported first, and by name where two tie: a set's own order
        # changes with the hash seed, and a page must not reorder between runs.
        key=lambda o: (-sum(g.get("reports") or 0 for g in groups if (g.get("dimensions") or {}).get("outcome") == o), o))
    definitions = {d["name"]: d.get("definition") or "" for d in declared}
    sections = []
    for name in names:
        mine = [g for g in groups if (g.get("dimensions") or {}).get("outcome") == name]
        pairs = (paired.get(name) or {})
        quantitative = [g for g in mine if g.get("status") != "narrative"]
        sections.append({
            "outcome": name, "definition": definitions.get(name, ""), "declared": bool(declared),
            "studies": len({s for g in synthesis.get("groups") or [] if isinstance(g, dict)
                            and (g.get("dimensions") or {}).get("outcome") == name for s in g.get("study_ids") or []}),
            "pairs": [_pair_row(p, records) for p in (pairs.get("pairs") or [])[:PLOT_ROWS]],
            "pairs_total": len(pairs.get("pairs") or []), "unpaired": pairs.get("unpaired") or {},
            "duplicate_pairs": pairs.get("duplicates") or 0,
            "plotted": [g for g in quantitative if g.get("metric") not in {"sensitivity", "specificity"} and _plotted(g)],
            "tabulated": [{k: g.get(k) for k in ("group_id", "metric", "metric_label", "status", "studies", "reason",
                                                  "descriptive", "pooled")}
                          for g in quantitative if g.get("metric") not in drawn_as_pairs
                          and (g.get("metric") in {"sensitivity", "specificity"} or not _plotted(g))],
            "narrative": sum(g.get("reports") or 0 for g in mine if g.get("status") == "narrative"),
        })
    return sections


def _pair_row(pair: dict[str, Any], records: dict[str, Any]) -> dict[str, Any]:
    record = records.get(pair.get("report_id")) or {}
    return {**{k: pair.get(k) for k in ("study_id", "analysis", "sensitivity", "sensitivity_interval",
                                        "specificity", "specificity_interval")},
            "label": citation.short_label(record, str(pair.get("study_id"))), "url": citation.link(record)}


def _finding_row(finding: dict[str, Any], records: dict[str, Any]) -> dict[str, Any]:
    """A result set apart, named as the page names studies."""
    record = records.get(finding.get("report_id")) or {}
    return {**finding, "label": citation.short_label(record, str(finding.get("study_id") or finding.get("report_id"))),
            "url": citation.link(record)}


POOLING_SETTINGS = ("authorised", "min_studies", "pool_prevalence_dependent", "random_effects", "tau2_estimator", "hksj",
                    "subgroups")


def _pooling_settings(settings: Any) -> dict[str, Any] | None:
    return {key: settings.get(key) for key in POOLING_SETTINGS} if isinstance(settings, dict) else None


def _mapping(value: Any) -> dict[str, Any]:
    return value if isinstance(value, dict) else {}


#: Rows a group's plot carries. A plot of more studies than this is unreadable,
#: and the full set stays in the synthesis result.
PLOT_ROWS = 40


def _plot_rows(analysis: dict[str, Any], records: dict[str, Any]) -> list[dict[str, Any]]:
    """One row per study the group kept: named, placed, with its interval and weight."""
    rows = []
    for row in (analysis.get("forest") or [])[:PLOT_ROWS]:
        if not isinstance(row, dict) or not isinstance(row.get("value"), (int, float)):
            continue
        record = records.get(row.get("report_id")) or {}
        interval = row.get("interval") or row.get("reported_interval")
        rows.append({"study_id": row.get("study_id"), "label": citation.short_label(record, str(row.get("study_id"))),
                     "url": citation.link(record), "value": row["value"],
                     "interval": interval if isinstance(interval, list) and len(interval) == 2
                     and all(isinstance(v, (int, float)) for v in interval) else None,
                     "weight": row.get("weight_percent"), "se_source": row.get("se_source")})
    return rows


def _group_detail(group: dict[str, Any], records: dict[str, Any] | None = None) -> dict[str, Any]:
    analysis = _mapping(group.get("analysis"))
    pooled = _mapping(analysis.get("pooled"))
    detail = {"group_id": group.get("group_id"), "comparable": bool(group.get("comparable")),
              "reports": len(group.get("report_ids") or []), "rationale": group.get("rationale"),
              "dimensions": {k: v for k, v in (group.get("dimensions") or {}).items() if v}}
    if analysis:
        detail.update({"status": analysis.get("status"), "metric_label": analysis.get("metric_label"),
                       "studies": analysis.get("k_studies"), "poolable": analysis.get("k_poolable"),
                       "outcome_labels": list(group.get("outcome_labels") or []),
                       "excluded": len(analysis.get("excluded") or []),
                       "notes": list(analysis.get("notes") or []),
                       "reason": analysis.get("reason"), "pooling_scale": analysis.get("pooling_scale"),
                       "null": (REGISTRY.get(str(analysis.get("metric"))).null
                                if REGISTRY.get(str(analysis.get("metric"))) else None),
                       "descriptive": {k: v for k, v in _mapping(analysis.get("descriptive")).items()
                                       if k in {"k", "median", "min", "max", "iqr"}},
                       "rows": _plot_rows(analysis, records or {})})
    if pooled:
        detail["pooled"] = {k: pooled.get(k) for k in (
            "k", "estimate_natural", "ci_natural", "prediction_interval_natural", "i2_percent", "i2_reading",
            "tau2", "q_p_value", "method", "tau2_estimator", "interval_method")}
        detail["subgroup_tests"] = [{"dimension": item.get("dimension"), **(item.get("test_for_subgroup_differences") or {})}
                                    for item in analysis.get("subgroup_analyses") or []
                                    if item.get("test_for_subgroup_differences")]
        detail["sensitivity"] = _sensitivity(_mapping(analysis.get("sensitivity")))
    return detail


def _sensitivity(sensitivity: dict[str, Any]) -> dict[str, Any]:
    """Each sensitivity analysis as the page reads it: the estimate it gave, or why it could not be made."""
    def result(pooled: Any) -> dict[str, Any]:
        pooled = _mapping(pooled)
        return {k: pooled.get(k) for k in ("k", "estimate_natural", "ci_natural", "note")}
    out: dict[str, Any] = {}
    loo = [row for row in sensitivity.get("leave_one_out") or [] if isinstance(row, dict)]
    if loo:
        out["leave_one_out"] = [{"omitted": row.get("omitted"), "estimate_natural": row.get("estimate_natural")}
                                for row in loo]
    high = _mapping(sensitivity.get("excluding_high_risk_of_bias"))
    if high:
        # Which studies were left out, and which of those on a judgement no
        # reviewer adjudicated: a provisional exclusion is the page's to say.
        out["excluding_high_risk_of_bias"] = {
            name: {**result(pooled), "left_out": list(_mapping(pooled).get("left_out") or []),
                   "unadjudicated": list(_mapping(pooled).get("unadjudicated") or []),
                   "unclear_kept": list(_mapping(pooled).get("unclear_kept") or [])}
            for name, pooled in sorted(high.items())}
    if sensitivity.get("excluding_assumed_standard_errors"):
        out["excluding_assumed_standard_errors"] = result(sensitivity["excluding_assumed_standard_errors"])
    return out


def _harmonisation(harmonisation: Any) -> dict[str, Any] | None:
    """Which reported descriptions were read as one, for the reviewer approving the grouping."""
    if not isinstance(harmonisation, dict):
        return None
    merged = {dim: [c for c in groups if len(c.get("members") or []) > 1]
              for dim, groups in (harmonisation.get("categories") or {}).items()}
    return {"method": harmonisation.get("method"), "model_version": harmonisation.get("model_version"),
            "merged": {dim: groups for dim, groups in merged.items() if groups},
            # The reviewer's categories read as one thing: only where the harmoniser named some.
            **({"same": harmonisation["same"]} if harmonisation.get("same") else {}),
            "notes": list(harmonisation.get("notes") or [])}
