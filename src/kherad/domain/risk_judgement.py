"""How serious a risk-of-bias judgement is: one order, read by everything that ranks them.

An overall judgement taken from domains, the order a narrative lists them in,
which studies a sensitivity analysis leaves out and which domain wins between
two assessors were each ranked by an order of their own, and three of them
disagreed: for a report with one domain at "some concerns" and one "unclear",
the runner's adjudication said unclear and the narrative and the table said
some concerns, for the same stored state.

The vocabulary is every instrument's: RoB 2's low, some concerns and high;
ROBINS-I's low, moderate, serious and critical; and "unclear" for a domain the
assessor could not settle. "Unclear" ranks above "some concerns": it says the
evidence was not there to judge, and an overall label must not hide that
behind a concern that was found. Levels from different instruments never meet
in one ranking, so moderate sharing a rank with some concerns, and serious with
high, decides nothing between them.
"""
from __future__ import annotations

from collections.abc import Iterable

SEVERITY: dict[str, int] = {"low": 1, "some_concerns": 2, "moderate": 2, "unclear": 3, "no_information": 3,
                            "high": 4, "serious": 4, "critical": 5}
#: The judgements a sensitivity analysis "excluding high risk of bias" leaves out.
HIGH = frozenset(level for level, rank in SEVERITY.items() if rank >= SEVERITY["high"])
#: The judgements that say the domain could not be settled.
UNCLEAR = frozenset(level for level, rank in SEVERITY.items() if rank == SEVERITY["unclear"])


def severity(judgement: object) -> int:
    """The judgement's rank; anything outside the vocabulary ranks below all of it."""
    return SEVERITY.get(str(judgement or "").lower(), 0)


def worst(judgements: Iterable[object]) -> str | None:
    """The most serious of ``judgements``, as given; ``None`` for none."""
    given = [str(j) for j in judgements if j]
    return max(given, key=severity) if given else None
