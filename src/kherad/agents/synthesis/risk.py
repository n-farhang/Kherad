"""Risk of bias as the synthesis reads it: each instrument's judgements, apart.

Used by the synthesis tool, for the sensitivity analysis that leaves out the
studies at high risk under each instrument, and by the synthesis table, for
the per-instrument count of such studies in each group.

A report's overall judgement is the reviewer's where one adjudicated it, else
the worst domain the assessor judged -- the same reading the risk-of-bias
table prints beside it. Reading adjudicated judgements only left out of the
"excluding high risk" analysis every high-risk study nobody had adjudicated,
which in a run without a risk-of-bias checkpoint was every study, while the
table beside it showed them at high risk. Which judgements no reviewer has
adjudicated is returned apart (:func:`unadjudicated_by_framework`), so what
the analysis rests on can be said.
"""
from __future__ import annotations

from typing import Any

from kherad.domain.risk_judgement import worst

#: The name an assessment is filed under when its entry names no instrument.
UNNAMED = "unnamed_instrument"


def worst_domain(items: list[dict[str, Any]]) -> str | None:
    """The assessor's overall judgement: the worst domain, which is how the instruments read."""
    return worst(i.get("judgment") for i in items if isinstance(i, dict))


def _judged(entry: dict[str, Any]) -> dict[str, tuple[str, bool]]:
    """``{instrument: (overall judgement, adjudicated by a person)}`` for one report's entry."""
    from kherad.domain.state.document import assessments_by_framework
    out: dict[str, tuple[str, bool]] = {}
    for name, assessed in (assessments_by_framework(entry) or {UNNAMED: entry}).items():
        final = assessed.get("final_adjudication") or {}
        adjudicated = str(final.get("overall_judgment") or assessed.get("overall_judgment") or "").lower()
        judgement = adjudicated or str(worst_domain(assessed.get("items") or []) or "").lower()
        if judgement:
            out[name] = (judgement, bool(adjudicated) and final.get("automated") is not True)
    return out


def _live(assessments: dict[str, Any]) -> dict[str, dict[str, Any]]:
    return {report: entry for report, entry in assessments.items()
            if isinstance(entry, dict) and not entry.get("withdrawn")}


def risk_by_framework(assessments: dict[str, Any]) -> dict[str, dict[str, str]]:
    """``{instrument: {report: overall judgement}}``: each instrument's judgements, apart.

    A report assessed under several instruments has a judgement under each, and
    a sensitivity analysis leaves out the studies at high risk under each one
    separately. A report an instrument does not fit has no judgement under it.
    An entry that names no instrument is read as one, :data:`UNNAMED`.
    """
    risk: dict[str, dict[str, str]] = {}
    for report, entry in _live(assessments).items():
        for name, (judgement, _) in _judged(entry).items():
            risk.setdefault(name, {})[report] = judgement
    return risk


def judgements(assessments: dict[str, Any]) -> tuple[dict[str, dict[str, str]], dict[str, set[str]],
                                                    dict[str, dict[str, dict[str, str]]]]:
    """Every reading at once: :func:`risk_by_framework`, :func:`unadjudicated_by_framework`, :func:`by_outcome`."""
    return risk_by_framework(assessments), unadjudicated_by_framework(assessments), by_outcome(assessments)


def by_outcome(assessments: dict[str, Any]) -> dict[str, dict[str, dict[str, str]]]:
    """``{instrument: {report: {declared outcome: judgement}}}``, where an instrument judged each outcome apart.

    RoB 2 judges a result, so a report assessed for each of the review's
    outcomes has a judgement for each: its worst domain for that outcome. A
    report a reviewer adjudicated has none here -- the adjudication is the
    report's, and it stands for every outcome.
    """
    from kherad.domain.state.document import assessments_by_framework
    out: dict[str, dict[str, dict[str, str]]] = {}
    for report, entry in _live(assessments).items():
        for name, assessed in (assessments_by_framework(entry) or {UNNAMED: entry}).items():
            if assessed.get("final_adjudication") or assessed.get("overall_judgment"):
                continue
            for one in assessed.get("outcomes") or []:
                judgement = worst_domain(one.get("items") or []) if one.get("reported") else None
                if judgement and one.get("review_outcome"):
                    out.setdefault(name, {}).setdefault(report, {})[str(one["review_outcome"])] = judgement.lower()
    return out


def for_outcome(risk: dict[str, dict[str, str]], outcomes: dict[str, dict[str, dict[str, str]]],
                outcome: str | None) -> dict[str, dict[str, str]]:
    """``risk`` as one outcome's synthesis reads it: each report's judgement for that outcome, where it has one."""
    if not outcome:
        return risk
    return {name: {report: outcomes.get(name, {}).get(report, {}).get(outcome, judgement)
                   for report, judgement in judged.items()} for name, judged in risk.items()}


def unadjudicated_by_framework(assessments: dict[str, Any]) -> dict[str, set[str]]:
    """``{instrument: reports}`` whose judgement under it no reviewer has adjudicated.

    An adjudication the unattended runner derived is not a reviewer's, so it
    is counted here too.
    """
    out: dict[str, set[str]] = {}
    for report, entry in _live(assessments).items():
        for name, (_, by_person) in _judged(entry).items():
            if not by_person:
                out.setdefault(name, set()).add(report)
    return out
