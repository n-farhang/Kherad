"""A mean difference carried onto the scale the review declared for its outcome.

A review that declares "Mean overall pain (0 to 10, 0 is no pain)" has said
what scale its pain differences are pooled on. A trial that scored pain on a
100 mm visual analogue scale reports a difference of -5 mm, which on the
review's scale is -0.5; left as it was, it is either pooled as -5 beside
differences of -0.5 or, since the scale is part of a group's key, kept apart
from the trials it belongs with. So where the review declared a range and a
measure's own range is known, the difference and its standard error are
multiplied by the ratio of the two ranges, and the measure says so.

Only a declared range is a target: with none, the review asked for no common
scale, and a difference stays on its own. Only a mean difference is carried:
a difference has no offset, so a linear change of scale is one factor; a mean
would also need the scales' starting points, and an SMD has no scale to carry.
A range unknown is never guessed, with two exceptions said each time: a visual
analogue scale recorded only in millimetres or centimetres is taken to be the
standard 100 mm line, and so is one recorded with no unit at all when its own
numbers lie beyond a 0-10 line (:func:`unitless_vas`). That the two scales run
the same way -- 0 is no pain on both -- is assumed, and recorded.
"""
from __future__ import annotations

import re
from typing import Any

from kherad.agents.synthesis.measures import INSTRUMENT_RANGE

#: The standard length of a visual analogue scale, by the unit it was recorded in.
VAS_LENGTH = {"mm": 100.0, "cm": 10.0}
_VAS = re.compile(r"\bvas\b|visual analog", re.I)
_LENGTH = re.compile(r"\b(mm|cm)\b", re.I)
#: The metrics carried: a difference, which a change of scale multiplies and never shifts.
CARRIED = frozenset({"mean_difference"})


_TIME_AFTER = re.compile(r"\s*(?:hours?|days?|weeks?|months?|years?)\b", re.I)


def declared_range(*texts: Any) -> tuple[float, float] | None:
    """The first instrument range printed in the review's own words for an outcome; never a span of time."""
    for text in texts:
        for match in INSTRUMENT_RANGE.finditer(str(text or "")):
            if not _TIME_AFTER.match(str(text)[match.end():]):
                return float(match[1]), float(match[2])
    return None


def source_range(measure: dict[str, Any], review_wording: frozenset[str]) -> tuple[float, float, str | None] | None:
    """``(low, high, assumption)`` of the scale a measure was reported on; ``None`` when unknown.

    The units the result or its outcome was recorded with, else a range in the
    outcome's own name or definition -- never in the review's wording.
    """
    labels = measure.get("labels") or {}
    names = [labels.get(k) for k in ("outcome_reported", "outcome", "outcome_definition")]
    for text in (measure.get("units"), labels.get("scale")):
        if not text or not str(text).strip():
            continue
        match = INSTRUMENT_RANGE.search(str(text))
        if match:
            return float(match[1]), float(match[2]), None
        length = _LENGTH.search(str(text))
        if length and any(_VAS.search(str(n or "")) for n in [text, *names]):
            unit = length[1].lower()
            return 0.0, VAS_LENGTH[unit], (f"a visual analogue scale recorded in {unit} with no range printed was taken "
                                           f"to be the standard {VAS_LENGTH[unit]:g} {unit} line")
        return None
    own = [text for text in names if " ".join(str(text or "").lower().split()) not in review_wording]
    for text in own:
        found = declared_range(text)
        if found:
            return found[0], found[1], None
    if any(_VAS.search(str(text or "")) for text in own):
        return unitless_vas(measure)
    return None


#: The most a difference on a 0-10 line can be, either way.
_TEN = 10.0


def unitless_vas(measure: dict[str, Any]) -> tuple[float, float, str | None] | None:
    """A visual analogue scale recorded with no unit or range: the 100 mm line, when its numbers rule out 0-10.

    A VAS is drawn 100 mm long and scored in millimetres, or in centimetres,
    or read as 0-10, and a report that prints none of these says nothing of
    which. Taken as 100 mm when it was 0-10, a difference is made ten times too
    small. So only a measure whose own numbers cannot lie on a 0-10 line -- the
    difference or a bound of its interval beyond 10 either way -- is taken to be
    the 100 mm line, and the measure says so; any other is left on its own scale.
    """
    numbers = [measure.get(k) for k in ("normalized_value", "lower_ci", "upper_ci")]
    numbers += list(measure.get("reported_interval") or [])
    if not any(isinstance(x, (int, float)) and abs(x) > _TEN for x in numbers):
        return None
    return 0.0, VAS_LENGTH["mm"], ("a visual analogue scale recorded with no unit or range was taken to be the standard "
                                   "100 mm line, its numbers lying beyond a 0-10 line")


def carry(measure: dict[str, Any], target: tuple[float, float], review_wording: frozenset[str] = frozenset()) -> bool:
    """Put a mean difference on the review's declared range, in place; whether it was moved."""
    if measure.get("normalized_metric") not in CARRIED:
        return False
    source = source_range(measure, review_wording)
    if source is None:
        if _VAS.search(" ".join(str((measure.get("labels") or {}).get(k) or "") for k in ("outcome_reported", "outcome"))) \
                and not measure.get("units") and not (measure.get("labels") or {}).get("scale"):
            measure["assumptions"] = [*(measure.get("assumptions") or []),
                                      "left on its own scale: a visual analogue scale with no unit or range, whose "
                                      "numbers fit a 0-10 line as well as a 100 mm one"]
        return False
    low, high, assumption = source
    if high <= low or (low, high) == target:
        return False
    factor = (target[1] - target[0]) / (high - low)
    before = measure.get("normalized_value")
    for key in ("normalized_value", "pooled_value", "standard_error", "lower_ci", "upper_ci"):
        if isinstance(measure.get(key), (int, float)):
            measure[key] = measure[key] * factor
    label = f"{target[0]:g}–{target[1]:g}"
    measure["rescaled_from"] = {"range": [low, high], "to": list(target), "factor": factor, "value": before}
    measure["units"] = label
    measure["labels"] = {**(measure.get("labels") or {}), "scale": label}
    note = (f"carried from its {low:g}–{high:g} scale to the review's declared {label} by a factor of {factor:g}"
            + ("" if measure.get("direction") else ", both scales taken to run the same way"))
    measure["assumptions"] = [*(measure.get("assumptions") or []), note, *([assumption] if assumption else [])]
    measure["transformation"] = "; ".join(t for t in (measure.get("transformation"), f"rescaled to {label}") if t)
    return True
