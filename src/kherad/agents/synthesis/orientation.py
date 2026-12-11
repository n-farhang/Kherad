"""Which way a scale runs, and a difference turned to run the review's way.

WOMAC scores pain higher when it is worse; KOOS scores it higher when it is
better. A trial reporting KOOS pain improving by 10 and one reporting WOMAC
pain improving by 10 report the same benefit with opposite signs, and pooled
as they stand they cancel. The Cochrane Handbook's remedy is to multiply the
results of one set of studies by -1 so that every scale runs the same way
before pooling (§6.5.1.2, from memory, unverified).

So a declared outcome may say which way its scale runs -- explicitly, or in
its own words: "0 is no pain", "100 is best quality of life", "higher scores
indicate worse function" -- and a mean difference or an SMD from a report
that says its scale runs the other way is negated, interval and all, and
says so. A report that does not say is never guessed at: it is taken to run
the review's way, and that is recorded on the measure. Only a report's own
words count, never the review's wording copied onto it.
"""
from __future__ import annotations

import re
from typing import Any

from kherad.agents.synthesis.measures import INSTRUMENT_RANGE

BETTER, WORSE = "higher_is_better", "higher_is_worse"
#: The differences a change of direction negates; a ratio of events or a mean has no such sign.
ORIENTED = frozenset({"mean_difference", "standardised_mean_difference"})

_GOOD = r"(?:better|improvement|improved|less severe|fewer symptoms|healthier)"
_BAD = r"(?:worse|more severe|greater severity|greater disability|more symptoms|poorer|deterioration)"
_HIGHER = re.compile(rf"\b(?:higher|greater|larger|increas\w*)\b[^.;]{{0,40}}?\b(?:{_GOOD}|{_BAD})", re.I)
_LOWER = re.compile(rf"\b(?:lower|smaller|decreas\w*)\b[^.;]{{0,40}}?\b(?:{_GOOD}|{_BAD})", re.I)
_ANCHOR = re.compile(r"(?<![\d.])(\d+(?:\.\d+)?)\s*(?:is|=|indicates|means|represents)\s+(?:the\s+)?"
                     r"(best|worst|no\s+\w+|none|normal|perfect\s+\w+|maximum\s+\w+|worst\s+\w+|best\s+\w+)", re.I)
_EXPLICIT = {"higher is better": BETTER, "higher_is_better": BETTER, "better": BETTER,
             "higher is worse": WORSE, "higher_is_worse": WORSE, "worse": WORSE}


def explicit_direction(value: Any) -> str | None:
    """A direction given as a setting or an extracted field; ``ValueError`` for anything else that is not empty."""
    text = " ".join(str(value or "").lower().replace("-", " ").split())
    if not text:
        return None
    if text not in _EXPLICIT:
        raise ValueError("a direction is 'higher is better' or 'higher is worse'")
    return _EXPLICIT[text]


def stated_direction(text: Any) -> str | None:
    """Which way a scale runs, from words that say it; ``None`` when they do not."""
    words = str(text or "")
    found = _HIGHER.search(words)
    if found:
        return BETTER if re.search(_GOOD, found.group(0), re.I) else WORSE
    found = _LOWER.search(words)
    if found:
        return WORSE if re.search(_GOOD, found.group(0), re.I) else BETTER
    anchor = _ANCHOR.search(words)
    if anchor:
        point, meaning = float(anchor[1]), anchor[2].lower()
        good = not meaning.startswith(("worst", "maximum"))
        scale = INSTRUMENT_RANGE.search(words)
        at_top = bool(scale) and point == float(scale[2]) and point > 0
        return (BETTER if good else WORSE) if at_top else (WORSE if good else BETTER)
    return None


def declared_direction(outcome: dict[str, Any]) -> str | None:
    """A declared outcome's direction: its explicit setting, else its own name and definition."""
    return (outcome.get("direction") or stated_direction(outcome.get("name"))
            or stated_direction(outcome.get("definition")))


def report_direction(measure: dict[str, Any], review_wording: frozenset[str]) -> str | None:
    """A measure's direction as its report states it: the extracted field, else its units, name or definition."""
    labels = measure.get("labels") or {}
    try:
        given = explicit_direction(labels.get("direction"))
    except ValueError:
        given = None
    if given:
        return given
    for text in (measure.get("units"), labels.get("scale"), labels.get("outcome_reported"), labels.get("outcome"),
                 labels.get("outcome_definition")):
        if text and " ".join(str(text).lower().split()) not in review_wording:
            found = stated_direction(text)
            if found:
                return found
    return None


def orient(measure: dict[str, Any], declared: str, review_wording: frozenset[str] = frozenset()) -> bool:
    """Turn a difference to run the review's way, in place; whether it was negated."""
    if measure.get("normalized_metric") not in ORIENTED:
        return False
    own = report_direction(measure, review_wording)
    readable = declared.replace("_", " ")
    if own is None:
        measure["assumptions"] = [*(measure.get("assumptions") or []),
                                  f"the report does not say which way its scale runs; taken to run as the review's ({readable})"]
        return False
    measure["direction"] = own
    if own == declared:
        return False
    for key in ("normalized_value", "pooled_value"):
        if isinstance(measure.get(key), (int, float)):
            measure[key] = -measure[key]
    low, high = measure.get("lower_ci"), measure.get("upper_ci")
    if isinstance(low, (int, float)) and isinstance(high, (int, float)):
        measure["lower_ci"], measure["upper_ci"] = -high, -low
    measure["direction_flipped"] = {"report": own, "review": declared}
    measure["assumptions"] = [*(measure.get("assumptions") or []),
                              f"multiplied by -1: the report's scale runs {own.replace('_', ' ')}, the review's {readable}"]
    measure["transformation"] = "; ".join(t for t in (measure.get("transformation"), "sign reversed to the review's direction") if t)
    return True
