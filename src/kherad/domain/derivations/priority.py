"""How strongly a screened record's evidence points towards inclusion -- for ordering, never deciding.

A reviewer who meets the likely includes first finds screening errors sooner,
and a full-text run that is stopped part-way has retrieved the reports most
likely to matter. So the reviewer's screening queue and the order in which the
full-text phase takes up included records both follow this score.

It never decides anything. No decision, count or gate reads it, and nothing
is cut off by it: a threshold such as keeping the top 100 records by score
would exclude records without a reason that is true of them. Here a low score only means a later place in a
list that is still worked through to the end.

The score of one screener's vote, from its per-criterion judgements, counts
only what the checked evidence supports:

* an inclusion criterion shown to be met (its quote found in the record):
  +2 for a core criterion, +1 for any other;
* an inclusion criterion shown not to be met, or an exclusion shown to apply
  (quote found): -2;
* a core criterion the record never mentions: -1;
* anything unsettled, and every criterion left to the full text: 0.

A holistic vote, which has no judgements, scores +2 for include, 0 for
uncertain and -2 for exclude. A record's score is the mean over its
independent votes -- the deliberation round is not counted, for the same
reason it is never counted as independent agreement.
"""
from __future__ import annotations

from typing import Any, Iterable

from kherad.domain.eligibility import core_criteria, structure_criteria

SLOTS = ("agent_decision_a", "agent_decision_b", "agent_decision_c")
HOLISTIC = {"include": 2.0, "uncertain": 0.0, "exclude": -2.0}


def _core_ids(entry: dict[str, Any]) -> set[str]:
    """The core criteria's ids, from the criteria the record was screened against."""
    snapshot = entry.get("criteria_snapshot") or {}
    structured = structure_criteria(snapshot.get("inclusion") or [], snapshot.get("exclusion") or [])
    return set(core_criteria(structured, snapshot.get("core")))


def vote_priority(vote: dict[str, Any], core: set[str]) -> float | None:
    """One screener's vote as a score; None when it is not a vote."""
    judgements = vote.get("criterion_judgements")
    if judgements is None:
        return HOLISTIC.get(str(vote.get("decision")))
    score = 0.0
    for item in judgements:
        key = str(item.get("id") or "").upper()
        judgement, grounded = item.get("judgement"), item.get("grounded") is True
        if key.startswith("I") and judgement == "met" and grounded:
            score += 2.0 if key in core else 1.0
        elif grounded and ((key.startswith("I") and judgement == "not_met") or (key.startswith("E") and judgement == "met")):
            score -= 2.0
        elif key in core and judgement == "absent":
            score -= 1.0
    return score


def screening_priority(entry: dict[str, Any] | None) -> float | None:
    """The mean score of a screening entry's independent votes; None when it has none."""
    if not entry:
        return None
    core = _core_ids(entry)
    scores = [score for slot in SLOTS if isinstance(entry.get(slot), dict)
              for score in [vote_priority(entry[slot], core)] if score is not None]
    return round(sum(scores) / len(scores), 2) if scores else None


def by_priority(keys: Iterable[str], screening: dict[str, Any]) -> list[str]:
    """``keys`` from the highest screening priority to the lowest, unscored last, ties in the given order."""
    ordered = list(keys)
    scores = {key: screening_priority(screening.get(key)) for key in ordered}
    return sorted(ordered, key=lambda key: (scores[key] is None, -(scores[key] or 0.0)))
