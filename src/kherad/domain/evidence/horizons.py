"""Reading a time horizon, and a free-text label, into something comparable.

"24 h", "24 hours" and "1 day" are one horizon; "12 months" and "1 year" are
another. Compared as strings they were three and two. A duration is parsed
into days and written back in one form, so equal durations compare equal and
different ones never do. A horizon that is not a duration -- "cross-sectional",
"at discharge" -- keeps its words, folded.
"""
from __future__ import annotations

import re

_UNITS = {
    "second": 1 / 86400, "sec": 1 / 86400, "s": 1 / 86400,
    "minute": 1 / 1440, "min": 1 / 1440,
    "hour": 1 / 24, "hr": 1 / 24, "h": 1 / 24,
    "day": 1.0, "d": 1.0, "night": 1.0,
    "week": 7.0, "wk": 7.0, "w": 7.0,
    "month": 365.25 / 12, "mo": 365.25 / 12,
    "year": 365.25, "yr": 365.25, "y": 365.25,
}
_WORDS = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9,
          "ten": 10, "twelve": 12, "a": 1, "an": 1}
_DURATION = re.compile(
    r"(?P<n>\d+(?:\.\d+)?|" + "|".join(_WORDS) + r")\s*[- ]?\s*"
    r"(?P<unit>seconds?|secs?|minutes?|mins?|hours?|hrs?|h|days?|d|nights?|weeks?|wks?|w|months?|mo|years?|yrs?|y)\b")
_CROSS_SECTIONAL = re.compile(r"cross[- ]?sectional|concurrent|same[- ]time|at (?:the )?time of", re.I)


def duration_days(text: object) -> float | None:
    """The duration a horizon names, in days, or None if it names none or several."""
    raw = str(text or "").strip().lower()
    found = list(_DURATION.finditer(raw))
    if len(found) != 1:
        return None
    match = found[0]
    number = match.group("n")
    value = float(_WORDS[number]) if number in _WORDS else float(number)
    unit = match.group("unit")
    for key in sorted(_UNITS, key=len, reverse=True):
        if unit.startswith(key):
            return value * _UNITS[key]
    return None


def _format_days(days: float) -> str:
    for size, name in ((365.25, "year"), (365.25 / 12, "month"), (7.0, "week"), (1.0, "day"), (1 / 24, "hour")):
        count = days / size
        if count >= 1 and abs(count - round(count)) < 0.02:
            whole = round(count)
            return f"{whole} {name}{'s' if whole != 1 else ''}"
    return f"{days:.3g} days"


def fold(text: object) -> str:
    """A label with presentation folded away: case, punctuation, spacing, articles."""
    words = re.sub(r"[^\w%+./-]+", " ", str(text or "").casefold()).split()
    return " ".join(w for w in words if w not in {"the", "a", "an"}).strip(" .,-")


def horizon_label(text: object) -> str:
    """One spelling for one horizon."""
    if text is None or not str(text).strip():
        return ""
    if _CROSS_SECTIONAL.search(str(text)):
        return "cross-sectional"
    days = duration_days(text)
    return _format_days(days) if days is not None else fold(text)


#: A declared outcome's time window: one estimate per study, its longest follow-up.
LONGEST = "longest"
_WINDOW_UNITS = {"day": 1.0, "week": 7.0, "month": 365.25 / 12, "year": 365.25}
_WINDOW_TEXT = re.compile(r"^\s*(\d+(?:\.\d+)?)\s*(?:-|–|to)\s*<?\s*(\d+(?:\.\d+)?)\s*(days?|weeks?|months?|years?)\s*$", re.I)
_LONGEST_TEXT = re.compile(r"^\s*(?:longest|end of|last|final)(?:\s+(?:follow[- ]?up|time ?point|assessment))?\s*$", re.I)


def parse_time_window(value: object) -> dict[str, object] | None:
    """A declared outcome's time window, in one stored form; ``None`` for none; ``ValueError`` if unreadable.

    Two kinds, as a protocol states them. A range -- ``"3 to <5 years"``,
    ``{"from": 3, "to": 5, "unit": "years"}`` -- holds every time point whose
    duration is at least ``from`` and below ``to``: a review pooling IQ "at
    preschool age" pools 36 months and 4.5 years. ``"longest"`` (or "end of
    follow-up") takes each study's longest follow-up, whatever it is.
    """
    if value in (None, "", {}):
        return None
    if isinstance(value, str):
        if _LONGEST_TEXT.match(value):
            return {"select": LONGEST, "label": "longest follow-up"}
        match = _WINDOW_TEXT.match(value)
        if not match:
            raise ValueError(f"time window {value!r}: write it as '3 to <5 years', '6 to <12 months' or 'longest'")
        value = {"from": float(match[1]), "to": float(match[2]), "unit": match[3]}
    if not isinstance(value, dict):
        raise ValueError("a time window is a range such as '3 to <5 years', or 'longest'")
    if str(value.get("select") or "").lower() == LONGEST:
        return {"select": LONGEST, "label": "longest follow-up"}
    unit = str(value.get("unit") or "").lower().rstrip("s")
    low, high = value.get("from"), value.get("to")
    if unit not in _WINDOW_UNITS or not all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in (low, high)):
        raise ValueError("a time window range needs a number 'from', a number 'to' and a unit of days, weeks, months or years")
    if not 0 <= low < high:  # type: ignore[operator]
        raise ValueError("a time window's 'from' must be at least 0 and below its 'to'")
    return {"from": float(low), "to": float(high), "unit": f"{unit}s",  # type: ignore[arg-type]
            "label": f"{float(low):g} to <{float(high):g} {unit}s"}  # type: ignore[arg-type]


def in_window(text: object, window: dict[str, object]) -> bool:
    """Whether a time point's duration lies in a declared range: at least its start, below its end."""
    days = duration_days(text)
    if days is None or window.get("select") == LONGEST:
        return False
    size = _WINDOW_UNITS[str(window["unit"]).rstrip("s")]
    return float(window["from"]) * size <= days < float(window["to"]) * size  # type: ignore[arg-type]
