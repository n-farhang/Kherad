"""Sensitivity and specificity, kept together as the pair a study reported.

They are one result: a threshold moves them in opposite directions, so a
study's 0.39 sensitivity means something only beside its 0.74 specificity. The
synthesis used to put every sensitivity in one group and every specificity in
another, which is how the same four studies came to be plotted twice, each
half of every result on its own. Test-accuracy reviews present them as pairs,
in a coupled forest plot and in ROC space, and pool them only jointly
(Cochrane DTA Handbook ch.11 §11.4; ch.10; Reitsma et al. 2005).

A pair is a sensitivity and a specificity from the same study, on the same
outcome, from the same analysis (the model or configuration the paper named),
extracted next to each other -- the order an extraction reads a 2x2 table or a
results row in. Within one study and analysis, two pairs that agree to two
decimals are one result: extracted twice (from the flat fields and the
relational results, the one rounded and the other recomputed from the table),
or reported twice with each class taken as the positive in turn, which swaps
the two numbers. They are counted as duplicates, not shown twice.
"""
from __future__ import annotations

from typing import Any


def _index(measure: dict[str, Any]) -> int:
    """Where the measure sat in its report's extraction: the number after '#' in its id."""
    tail = str(measure.get("measure_id") or "").rsplit("#", 1)[-1]
    return int(tail) if tail.isdigit() else -1


def _interval(measure: dict[str, Any]) -> list[float] | None:
    interval = measure.get("reported_interval")
    return interval if isinstance(interval, list) and len(interval) == 2 else None


def paired_accuracy(measures: list[dict[str, Any]], category_of) -> dict[str, dict[str, Any]]:
    """Each outcome's sensitivity/specificity pairs, and how many of either had no partner.

    ``category_of`` is the synthesis's reading of a measure's dimension, so an
    outcome here is the same outcome its groups are.
    """
    by_key: dict[tuple[str, str, str, str], list[dict[str, Any]]] = {}
    for m in measures:
        if m.get("normalized_metric") not in {"sensitivity", "specificity"}:
            continue
        labels = m.get("labels") or {}
        key = (category_of("outcome", m), str(m.get("study_id")), str(m.get("report_id")), str(labels.get("analysis") or ""))
        by_key.setdefault(key, []).append(m)
    result: dict[str, dict[str, Any]] = {}
    for (outcome, study, report, analysis), items in sorted(by_key.items()):
        entry = result.setdefault(outcome, {"pairs": [], "unpaired": {"sensitivity": 0, "specificity": 0},
                                            "duplicates": 0})
        items = sorted(items, key=_index)
        used: set[int] = set()
        seen: set[tuple[float, ...]] = set()
        for i, first in enumerate(items):
            if i in used or i + 1 >= len(items):
                continue
            second = items[i + 1]
            if {first["normalized_metric"], second["normalized_metric"]} != {"sensitivity", "specificity"} \
                    or abs(_index(second) - _index(first)) != 1:
                continue
            used |= {i, i + 1}
            sens, spec = (first, second) if first["normalized_metric"] == "sensitivity" else (second, first)
            same = tuple(sorted((round(float(sens["normalized_value"]), 2), round(float(spec["normalized_value"]), 2))))
            if same in seen:
                entry["duplicates"] += 1
                continue
            seen.add(same)
            entry["pairs"].append({"study_id": study, "report_id": report, "analysis": analysis or None,
                                   "sensitivity": sens["normalized_value"], "sensitivity_interval": _interval(sens),
                                   "specificity": spec["normalized_value"], "specificity_interval": _interval(spec),
                                   "measure_ids": [sens["measure_id"], spec["measure_id"]]})
        for i, m in enumerate(items):
            if i not in used:
                entry["unpaired"][m["normalized_metric"]] += 1
    return result
