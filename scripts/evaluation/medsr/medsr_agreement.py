"""How far two sets of risk-of-bias judgements agree, said the way reliability studies say it.

Imported by scripts/evaluation/medsr/medsr_trials.py.

A share of identical judgements is not a fair reading on its own, for four reasons, and
each has its answer here:

* **Chance.** Where most judgements are "low", two raters who never read the paper agree
  often. Reported beside the share: Cohen's kappa with linear weights, as the studies of
  RoB 2 report it, and Gwet's AC2 with the same weights, because kappa falls towards zero
  when one category holds most judgements however well the raters agree.
* **Order.** Low against high is a larger disagreement than low against the middle.
  Linear weights count a neighbouring category as half an agreement.
* **Two tools.** The bench judges with RoB 1.0 (Low, Unclear, High) and the backend with
  RoB 2 (low, some concerns, high, and "unclear" where nothing is reported). Both become
  three levels (``LEVEL``): low, a middle that holds a concern short of high or too little
  information to say, and high. The middle and the top do not mean the same in the two
  tools, so the reading that does not depend on them is given too: low against not low.
* **Dependence.** A trial gives five judgements and they are not independent. Intervals
  are from a bootstrap that draws whole trials (``intervals``).

Nothing here is a significance test: 30 trials describe, they do not decide.
"""
from __future__ import annotations

import random
from collections.abc import Callable, Sequence
from typing import Any

#: The three levels both tools are read on, in order of severity.
LEVELS = ("low", "middle", "high")
#: A bench judgement as medsr_trials maps it, and a backend judgement, on those levels. The
#: backend's "unclear" is "nothing reported", which RoB 1.0 calls Unclear: the middle.
LEVEL = {"low": 0, "some_concerns": 1, "unclear": 1, "high": 2}
#: RoB 1.0 calls an unblinded trial high risk of performance bias; RoB 2 asks whether care
#: deviated because of it. The domain is reported, and the total is also given without it.
CONSTRUCT_CHANGED = ("deviations",)
DRAWS = 10_000
SEED = 20261109

Pair = tuple[int, int]  # (bench level, backend level)


def levels(pairs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """The pairs both sides judged, with ``pair``: (bench level, backend level)."""
    return [{**pair, "pair": (LEVEL[pair["bench"]], LEVEL[pair["said"]])}
            for pair in pairs if pair.get("bench") in LEVEL and pair.get("said") in LEVEL]


def _weight(a: int, b: int, categories: int) -> float:
    return 1 - abs(a - b) / (categories - 1)


def _shares(pairs: Sequence[Pair], categories: int) -> tuple[list[float], list[float]]:
    count = len(pairs)
    return ([sum(a == k for a, _ in pairs) / count for k in range(categories)],
            [sum(b == k for _, b in pairs) / count for k in range(categories)])


def observed(pairs: Sequence[Pair], categories: int = 3) -> float | None:
    """Weighted observed agreement; the plain share of identical judgements when ``categories`` is 2."""
    if not pairs:
        return None
    return sum(_weight(a, b, categories) for a, b in pairs) / len(pairs)


def exact(pairs: Sequence[Pair], categories: int = 3) -> float | None:
    return sum(a == b for a, b in pairs) / len(pairs) if pairs else None


def weighted_kappa(pairs: Sequence[Pair], categories: int = 3) -> float | None:
    """Cohen's kappa with linear weights. ``None`` where chance agreement is total: one category only."""
    if not pairs:
        return None
    rows, columns = _shares(pairs, categories)
    chance = sum(_weight(a, b, categories) * rows[a] * columns[b] for a in range(categories) for b in range(categories))
    if chance >= 1:
        return None
    return (observed(pairs, categories) - chance) / (1 - chance)  # type: ignore[operator]


def gwet_ac2(pairs: Sequence[Pair], categories: int = 3) -> float | None:
    """Gwet's AC2 with linear weights (AC1 for two categories): chance agreement from how spread the judgements are."""
    if not pairs:
        return None
    rows, columns = _shares(pairs, categories)
    mean = [(rows[k] + columns[k]) / 2 for k in range(categories)]
    total = sum(_weight(a, b, categories) for a in range(categories) for b in range(categories))
    chance = total / (categories * (categories - 1)) * sum(share * (1 - share) for share in mean)
    if chance >= 1:
        return None
    return (observed(pairs, categories) - chance) / (1 - chance)  # type: ignore[operator]


def shift(pairs: Sequence[Pair], categories: int = 3) -> float | None:
    """Mean of backend level minus bench level: below zero is milder than the bench."""
    return sum(b - a for a, b in pairs) / len(pairs) if pairs else None


def not_low(pairs: Sequence[Pair]) -> list[Pair]:
    return [(min(a, 1), min(b, 1)) for a, b in pairs]


def _binary(statistic: Callable[..., float | None]) -> Callable[[Sequence[Pair]], float | None]:
    return lambda pairs: statistic(not_low(pairs), 2)


def sensitivity(pairs: Sequence[Pair]) -> float | None:
    """Of the bench's judgements that are not low, the share the backend also does not call low."""
    flagged = [b for a, b in pairs if a > 0]
    return sum(b > 0 for b in flagged) / len(flagged) if flagged else None


def specificity(pairs: Sequence[Pair]) -> float | None:
    clear = [b for a, b in pairs if a == 0]
    return sum(b == 0 for b in clear) / len(clear) if clear else None


STATISTICS: dict[str, Callable[[Sequence[Pair]], float | None]] = {
    "exact": exact, "weighted_agreement": observed, "weighted_kappa": weighted_kappa, "ac2": gwet_ac2, "shift": shift,
    "low_agreement": _binary(exact), "low_kappa": _binary(weighted_kappa), "low_ac1": _binary(gwet_ac2),
    "sensitivity": sensitivity, "specificity": specificity,
}


def _percentile(values: list[float], share: float) -> float:
    position = share * (len(values) - 1)
    below = int(position)
    above = min(below + 1, len(values) - 1)
    return values[below] + (values[above] - values[below]) * (position - below)


def intervals(clusters: list[list[Pair]], draws: int = DRAWS, seed: int = SEED) -> dict[str, list[float] | None]:
    """A 95% percentile interval for each statistic, drawing whole trials with replacement.

    A draw in which a statistic has no value (one category only) is left out of that
    statistic's interval; ``None`` where fewer than half the draws gave one.
    """
    generator = random.Random(seed)
    found: dict[str, list[float]] = {name: [] for name in STATISTICS}
    for _ in range(draws if len(clusters) > 1 else 0):
        drawn = [pair for cluster in generator.choices(clusters, k=len(clusters)) for pair in cluster]
        for name, statistic in STATISTICS.items():
            value = statistic(drawn)
            if value is not None:
                found[name].append(value)
    return {name: [round(_percentile(sorted(values), 0.025), 3), round(_percentile(sorted(values), 0.975), 3)]
            if draws and len(values) >= draws / 2 else None for name, values in found.items()}


def table(pairs: Sequence[Pair]) -> list[list[int]]:
    """Bench level by backend level, as counts."""
    return [[sum(pair == (a, b) for pair in pairs) for b in range(3)] for a in range(3)]


def summary(rows: list[dict[str, Any]], draws: int = DRAWS, seed: int = SEED) -> dict[str, Any]:
    """Every statistic over these judgements, with intervals over their trials (``trial`` names one)."""
    pairs = [row["pair"] for row in rows]
    clusters: dict[Any, list[Pair]] = {}
    for row in rows:
        clusters.setdefault(row["trial"], []).append(row["pair"])
    values = {name: (None if value is None else round(value, 3))
              for name, value in ((name, statistic(pairs)) for name, statistic in STATISTICS.items())}
    return {"judgements": len(pairs), "trials": len(clusters), "table": table(pairs),
            "milder": sum(b < a for a, b in pairs), "same": sum(a == b for a, b in pairs),
            "stricter": sum(b > a for a, b in pairs),
            "two_levels_apart": sum(abs(a - b) == 2 for a, b in pairs),
            "values": values, "intervals": intervals(list(clusters.values()), draws, seed)}


def report(pairs: list[dict[str, Any]], domains: Sequence[str], draws: int = DRAWS, seed: int = SEED) -> dict[str, Any]:
    """All domains together, the total without the domain whose question changed, and each domain.

    A pair names its trial in ``trial`` when trials of several reviews are read together, and in ``pmid`` otherwise.
    """
    rows = [{**row, "trial": row.get("trial", row.get("pmid"))} for row in levels(pairs)]
    comparable = [row for row in rows if row["domain"] not in CONSTRUCT_CHANGED]
    return {"all": summary(rows, draws, seed), "without_changed_construct": summary(comparable, draws, seed),
            "domains": {domain: summary([row for row in rows if row["domain"] == domain], draws, seed)
                        for domain in domains},
            "backend_unclear": sum(row["said"] == "unclear" for row in rows)}
