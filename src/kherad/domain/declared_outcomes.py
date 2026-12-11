"""The outcomes a reviewer declared a synthesis to be about.

Read by two phases: extraction looks for them in each paper, and the synthesis
forms its groups from them. A paper's headline is rarely the review's only
outcome, and an extractor not told what the review pools records the headline
and stops.
"""
from __future__ import annotations

from typing import Any

from kherad.domain.evidence.horizons import parse_time_window


def declared(strategy: dict[str, Any] | None) -> list[dict[str, Any]]:
    """The outcomes the reviewer declared, as stored (``application/policy.normalise_synthesis_outcomes``).

    A review created before its protocol's strategy was normalised at creation may
    store a time window as its text ("0 to <3 years"); it is read in the parsed form
    the synthesis uses, and text that does not parse raises, naming the window.
    """
    found = [o for o in (strategy or {}).get("outcomes") or [] if isinstance(o, dict) and o.get("name")]
    return [{**o, "time_window": parse_time_window(o["time_window"])} if isinstance(o.get("time_window"), str) else o
            for o in found]


def sought(strategy: dict[str, Any] | None) -> dict[str, str]:
    """Each declared outcome's name and what it means, for an extractor to look for."""
    return {str(o["name"]): str(o.get("definition") or "") for o in declared(strategy)}


#: What a declared outcome's numbers are, where the protocol says: a targeted extraction asks for
#: events and totals, or for means, SDs and totals, and cannot ask without knowing which.
DATA_TYPES = ("dichotomous", "continuous")


def asked_groups(strategy: dict[str, Any] | None) -> list[dict[str, str]]:
    """Each analysis group a targeted extraction asks of every included report.

    A group is one declared outcome under one declared comparison: the pairs the
    strategy plans (``analyses``), else every outcome under every comparison. The
    outcome's time window is asked as its time point. Which report belongs in which
    group is not said, since that is what the extraction finds; a report that does
    not give a group's numbers answers that it does not.

    ``ValueError`` names what is missing: an outcome without its data type, or no
    comparison to ask under.
    """
    outcomes = {str(o["name"]).lower(): o for o in declared(strategy)}
    comparisons = [str(c) for c in ((strategy or {}).get("categories") or {}).get("comparison") or []]
    meanings = ((strategy or {}).get("category_definitions") or {}).get("comparison") or {}
    if not outcomes or not comparisons:
        raise ValueError("a targeted extraction asks for declared outcomes under declared comparisons, and the "
                         "synthesis strategy declares " + ("no comparison" if outcomes else "no outcome"))
    planned = (strategy or {}).get("analyses")
    pairs = ([(str(a["outcome"]), str(a["comparison"])) for a in planned] if planned
             else [(o["name"], c) for o in outcomes.values() for c in comparisons])
    groups = []
    for name, comparison in pairs:
        outcome = outcomes[name.lower()]
        if outcome.get("data_type") not in DATA_TYPES:
            raise ValueError(f"a targeted extraction needs each outcome's data type ({' or '.join(DATA_TYPES)}), "
                             f"and {outcome['name']!r} has none")
        window = outcome.get("time_window") or {}
        groups.append({"outcome": str(outcome["name"]), "meaning": str(outcome.get("definition") or ""),
                       "subgroup": str(window.get("label") or ""), "comparison": comparison,
                       "comparison_meaning": str(meanings.get(comparison) or ""), "kind": str(outcome["data_type"])})
    return groups
