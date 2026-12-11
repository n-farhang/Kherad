"""Results of syntheses: what each group found, on the metric's natural scale."""
from __future__ import annotations

from typing import Any, Mapping

from kherad.domain.report_facts.ledger import Fact, fmt, interval


def group_studies(group: Mapping[str, Any], study_of: Mapping[str, str]) -> tuple[str, ...]:
    """The studies a group's numbers rest on: those in the pooled analysis, else those whose reports it holds."""
    analysis = group.get("analysis") or {}
    members = [study_of.get(r, r) for r in group.get("report_ids") or []]
    if analysis.get("status") == "pooled" and analysis.get("pooled"):
        return tuple([row.get("study_id") for row in analysis.get("forest") or []] or members)
    return tuple(members)


def _pooled_facts(key: str, where: str, analysis: Mapping[str, Any], studies: tuple[str, ...]) -> list[Fact]:
    pooled = analysis.get("pooled") or {}

    def fact(name: str, value: Any, path: str, text: str | None = None) -> Fact:
        return Fact(f"{key}.{name}", value, fmt(value) if text is None else text, studies, f"{where}.{path}")

    facts = [fact("k", int(pooled.get("k") or len(studies)), "pooled.k"),
             fact("pooled.estimate", pooled.get("estimate_natural"), "pooled.estimate_natural"),
             fact("pooled.ci", pooled.get("ci_natural"), "pooled.ci_natural", str(interval(pooled.get("ci_natural")))),
             fact("pooled.i2", round(pooled.get("i2_percent") or 0), "pooled.i2_percent"),
             fact("pooled.tau2", pooled.get("tau2") or 0, "pooled.tau2")]
    if pooled.get("prediction_interval_natural"):
        between = pooled["prediction_interval_natural"]
        facts.append(fact("pooled.prediction_interval", between, "pooled.prediction_interval_natural",
                          str(interval(between))))
    for sub in analysis.get("subgroup_analyses") or []:
        test = sub.get("test_for_subgroup_differences")
        if test:
            path = f"subgroup_analyses[{sub.get('dimension')}].test_for_subgroup_differences"
            facts += [fact(f"subgroup.{sub.get('dimension')}.p", test.get("p_value"), f"{path}.p_value"),
                      fact(f"subgroup.{sub.get('dimension')}.q", test.get("q_between"), f"{path}.q_between"),
                      fact(f"subgroup.{sub.get('dimension')}.df", test.get("df"), f"{path}.df", str(test.get("df")))]
    return facts + _sensitivity_facts(key, where, analysis.get("sensitivity") or {}, studies)


def _sensitivity_facts(key: str, where: str, sensitivity: Mapping[str, Any], studies: tuple[str, ...]) -> list[Fact]:
    def fact(name: str, value: Any, path: str, text: str | None = None) -> Fact:
        return Fact(f"{key}.{name}", value, fmt(value) if text is None else text, studies,
                    f"{where}.sensitivity.{path}")

    facts = []
    estimates = [row.get("estimate_natural") for row in sensitivity.get("leave_one_out") or []
                 if isinstance(row.get("estimate_natural"), (int, float))]
    if estimates:
        facts += [fact("leave_one_out.min", min(estimates), "leave_one_out[].estimate_natural"),
                  fact("leave_one_out.max", max(estimates), "leave_one_out[].estimate_natural")]
    for instrument, risk in sorted((sensitivity.get("excluding_high_risk_of_bias") or {}).items()):
        if not (isinstance(risk, dict) and risk.get("ci_natural")):
            continue
        name, path = f"excluding_high_risk.{instrument}", f"excluding_high_risk_of_bias.{instrument}"
        waiting = len(risk.get("unadjudicated") or [])
        facts += [fact(f"{name}.estimate", risk.get("estimate_natural"), f"{path}.estimate_natural"),
                  fact(f"{name}.ci", risk["ci_natural"], f"{path}.ci_natural", str(interval(risk["ci_natural"])))]
        if waiting:
            facts += [fact(f"{name}.unadjudicated", waiting, f"{path}.unadjudicated"),
                      fact(f"{name}.left_out", len(risk.get("left_out") or []) or waiting, f"{path}.left_out")]
        if risk.get("unclear_kept"):
            facts.append(fact(f"{name}.unclear_kept", len(risk["unclear_kept"]), f"{path}.unclear_kept"))
    assumed = sensitivity.get("excluding_assumed_standard_errors")
    if isinstance(assumed, dict) and assumed.get("ci_natural"):
        path = "excluding_assumed_standard_errors"
        facts += [fact("excluding_assumed_se.estimate", assumed.get("estimate_natural"), f"{path}.estimate_natural"),
                  fact("excluding_assumed_se.ci", assumed["ci_natural"], f"{path}.ci_natural",
                       str(interval(assumed["ci_natural"])))]
    return facts


def _described_facts(key: str, where: str, analysis: Mapping[str, Any], studies: tuple[str, ...]) -> list[Fact]:
    def fact(name: str, value: Any, path: str, text: str | None = None) -> Fact:
        return Fact(f"{key}.{name}", value, fmt(value) if text is None else text, studies, f"{where}.{path}")

    described = analysis.get("descriptive") or {}
    row = (analysis.get("forest") or [{}])[0]
    k = int(analysis.get("k_studies") or len(set(studies)))
    facts = [fact("k", k, "k_studies")]
    if k == 1 or (analysis.get("k_studies") or 0) <= 1:
        # What the one study reported: a group of several has no single value to state.
        facts.append(fact("single.value", row.get("value"), "forest[0].value"))
        if interval(row.get("reported_interval")):
            facts.append(fact("single.interval", row["reported_interval"], "forest[0].reported_interval",
                              str(interval(row["reported_interval"]))))
    facts += [fact("described.median", described.get("median"), "descriptive.median"),
              fact("described.min", described.get("min"), "descriptive.min"),
              fact("described.max", described.get("max"), "descriptive.max")]
    if described.get("iqr"):
        facts.append(fact("described.iqr", described["iqr"], "descriptive.iqr", str(interval(described["iqr"]))))
    direction = described.get("direction") or {}
    if direction and direction.get("null") is not None:
        facts += [fact("described.null", direction["null"], "descriptive.direction.null"),
                  fact("described.above_null", direction.get("above_null", 0), "descriptive.direction.above_null")]
    return facts


def group_key(group: Mapping[str, Any]) -> str:
    """The stem of a synthesis group's fact identifiers."""
    return f"group.{group.get('group_id')}"


def group_facts(group: Mapping[str, Any], study_of: Mapping[str, str]) -> list[Fact]:
    """What one synthesis group found: the pooled analysis and its sensitivity analyses, or the description.

    Each number is on the metric's natural scale, the one a sentence states.
    """
    analysis = group.get("analysis") or {}
    studies = group_studies(group, study_of)
    where = f"synthesis.groups[{group.get('group_id')}].analysis"
    if analysis.get("status") == "pooled" and analysis.get("pooled"):
        return _pooled_facts(group_key(group), where, analysis, studies)
    return _described_facts(group_key(group), where, analysis, studies)
