"""Whether a publication date falls inside a search's date limits.

Databases write dates their own way: PubMed ``2026 Jan 5`` or ``2026 Jan-Feb``
or ``2025 Winter``, Crossref and OpenAlex ``2026-01-05``, many only a year.
Comparing those as text put every PubMed record before ``2026-01-05``, since a
space sorts before a hyphen, and a date-limited search imported nothing of the
hundreds it found. So a date is read into ``YYYY[-MM[-DD]]`` first, and compared
with a limit at whichever precision is coarser: a record dated only to its year
is inside any window that includes part of that year, because excluding it
would be a guess about its month.
"""
from __future__ import annotations

import re

_MONTHS = {name: f"{number:02d}" for number, name in enumerate(
    ("jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"), start=1)}
#: The whole string, or up to a time: "2026" must not match the front of "2026 Jan 5".
_ISO = re.compile(r"^(\d{4})(?:[-/](\d{1,2})(?:[-/](\d{1,2}))?)?(?:T.*)?$")
_TEXT = re.compile(r"^(\d{4})(?:\s+([A-Za-z]{3})[A-Za-z]*\.?(?:\s+(\d{1,2}))?)?")


def normalise(date: object) -> str | None:
    """``YYYY``, ``YYYY-MM`` or ``YYYY-MM-DD``, or None when no year can be read."""
    text = str(date or "").strip()
    match = _ISO.match(text)
    if match and (match.group(2) is None or 1 <= int(match.group(2)) <= 12):
        year, month, day = match.groups()
    else:
        match = _TEXT.match(text)
        if not match:
            return None
        year, name, day = match.groups()
        month = _MONTHS.get((name or "").lower()) if name else None
        if month is None:
            day = None  # a season or an unreadable month says only the year
    parts = [year] + ([f"{int(month):02d}"] if month else []) + ([f"{int(day):02d}"] if month and day else [])
    return "-".join(parts)


def outside(date: object, low: object = None, high: object = None) -> bool:
    """Whether ``date`` is before ``low`` or after ``high``; an unreadable date is kept."""
    value = normalise(date)
    if value is None:
        return False
    for bound, before in ((normalise(low), True), (normalise(high), False)):
        if bound:
            n = min(len(value), len(bound))
            if (value[:n] < bound[:n]) if before else (value[:n] > bound[:n]):
                return True
    return False
