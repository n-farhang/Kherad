"""Which of a trial's instruments stands for a declared outcome, by the review's own preference.

A knee trial may measure pain three ways: a visual analogue scale, the WOMAC
pain subscale and the KOOS pain subscale. A review pools one estimate per trial,
and which one it takes is a protocol decision: the Cochrane Handbook asks the
review to say in advance how it chooses among a study's several measures of an
outcome, a hierarchy of instruments being the usual way (from memory,
unverified). Taking whichever one the trial called primary, or happened to be
listed first, picks a different instrument from the review's and a different
number.

So a declared outcome may give its instruments in order of preference --
explicitly, as ``instruments``, or in its own definition as a slash-separated
list after "preferentially", "in order of preference" or "hierarchy" ("pain,
preferentially extracted as global pain from VAS/NRS/WOMAC/KOOS") -- and of a
study's measures in one group, the one whose instrument comes first is kept,
with the reason. An instrument is recognised only in the report's own words
(its name, definition or scale), never in the review's wording copied onto a
measure, and a measure naming none comes after every one that does.
"""
from __future__ import annotations

import re
from typing import Any

#: Other names an instrument goes by in a report.
SPELLED_OUT = {"vas": r"visual analog(?:ue)?(?: scale)?", "nrs": r"numeric(?:al)? (?:pain )?rating scale"}
_PREFERENCE = re.compile(r"\b(?:preferential(?:ly)?|preferably|in (?:the |this )?order of preference|hierarchy)\b", re.I)
_SLASHED = re.compile(r"[A-Za-z][\w-]*(?:\s*/\s*[A-Za-z][\w-]*)+")
_SENTENCE_END = re.compile(r"[.;](?:\s|$)")


def stated_instruments(text: Any) -> tuple[str, ...]:
    """The instruments a definition lists in order of preference; empty when it states none."""
    words = str(text or "")
    found = _PREFERENCE.search(words)
    if not found:
        return ()
    clause = words[found.end():]
    end = _SENTENCE_END.search(clause)
    listed = _SLASHED.search(clause[:end.start()] if end else clause)
    return tuple(dict.fromkeys(part.strip() for part in listed.group(0).split("/"))) if listed else ()


def declared_instruments(outcome: dict[str, Any]) -> tuple[str, ...]:
    """A declared outcome's instruments in order of preference: its setting, else its definition."""
    given = outcome.get("instruments") or []
    if given:
        return tuple(dict.fromkeys(str(name).strip() for name in given if str(name).strip()))
    return stated_instruments(outcome.get("definition"))


def _pattern(instrument: str) -> re.Pattern[str]:
    spelled = SPELLED_OUT.get(instrument.lower())
    return re.compile(rf"(?<![\w-])(?:{re.escape(instrument)}{'|' + spelled if spelled else ''})(?![\w-])", re.I)


def instrument_of(measure: dict[str, Any], order: tuple[str, ...], review_wording: frozenset[str]) -> tuple[int, str | None]:
    """``(rank, instrument)`` of the preferred instrument a measure names; ``(len(order), None)`` for none."""
    labels = measure.get("labels") or {}
    texts = [labels.get(k) for k in ("outcome_reported", "outcome", "outcome_definition", "scale")] + [measure.get("units")]
    own = [str(t) for t in texts if t and " ".join(str(t).lower().split()) not in review_wording]
    for rank, instrument in enumerate(order):
        if any(_pattern(instrument).search(text) for text in own):
            return rank, instrument
    return len(order), None


def rank_instrument(measure: dict[str, Any], order: tuple[str, ...], review_wording: frozenset[str] = frozenset()) -> None:
    """Record, in place, where a measure's instrument stands in its outcome's declared order."""
    rank, instrument = instrument_of(measure, order, review_wording)
    measure["instrument_rank"] = rank
    if instrument:
        measure["instrument"] = instrument
