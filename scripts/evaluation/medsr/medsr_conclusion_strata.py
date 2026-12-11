"""Conclusions by the review's label, pooled estimates against the review's, and review 32 apart.

    PYTHONPATH=src .venv/bin/python scripts/evaluation/medsr/medsr_conclusion_strata.py [--copies targeted] [--json FILE]

Reads the stored review runs (``data/reference/medsr-v1/<copies>/``), both conditions, with
no model call, over the scoreable analyses that ``medsr_score.score_conclusions`` scores.
For each it reports the conclusions right split by the review's own label; for each analysis
Kherad pooled, its DerSimonian-Laird estimate against one built by the same rule from the
review's per-trial estimates (over all the analysis's trials, and over the trials Kherad
pooled); and the paper's milestones for review 32 and for the other four.
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from medsr import medsr_dataset as dataset  # noqa: E402
from medsr import medsr_run as runner  # noqa: E402
from medsr import medsr_score as scorer  # noqa: E402

REVIEWS = (32, 36, 64, 78, 88)
CONDITIONS = ("gold", "ai")
#: The review whose analyses are most of the denominator and on which the grouping was developed.
LARGEST = 32


def pooled(points: list[tuple[float | None, list[Any]]], metric: str) -> float | None:
    """The DerSimonian-Laird estimate on the natural scale, from (estimate, 95% interval) pairs; None under two."""
    from kherad.domain.evidence.meta_analysis import pool
    from kherad.domain.evidence.metrics import REGISTRY, from_pooling_scale, to_pooling_scale
    if metric not in REGISTRY:
        return None
    scale = REGISTRY[metric]
    estimates = []
    for value, interval in points:
        if value is None or len(interval or []) != 2 or None in interval:
            continue
        mapped = [to_pooling_scale(scale, float(number)) for number in (value, *interval)]
        if None in mapped or mapped[2] <= mapped[1]:
            continue
        estimates.append((mapped[0], (mapped[2] - mapped[1]) / (2 * scorer.Z95)))
    if len(estimates) < 2:
        return None
    return from_pooling_scale(scale, pool(estimates, random_effects=True, tau2_estimator="DL", hksj=False).estimate)


def analyses(name: str) -> list[dict[str, Any]]:
    """Each scoreable analysis of one run: its label, Kherad's, the milestones, and the two pooled estimates."""
    _, review, _, state = scorer.load(name)
    produced, obtained, pmids = scorer.produced_groups(state), scorer.retrieved(state), scorer._pmid_by_report(state)
    # In the scorer's order: an analysis number repeats across subgroups, so it is not a key.
    rows = iter(scorer.score_conclusions(review, state))
    out = []
    for group in dataset.labelled_groups(review):
        metric = scorer.METRICS.get(group.get("Effect measure"), "")
        wanted = scorer.gold_rows(review, group)
        if not set(wanted) <= obtained:
            continue
        found = scorer.match(scorer.group_key(runner.group_names(group), metric), set(wanted), produced)
        forest: dict[str, dict[str, Any]] = {}
        for row in ((found or {}).get("group") or {}).get("analysis", {}).get("forest") or []:
            if pmids.get(row.get("report_id")) in wanted:
                forest.setdefault(pmids[row["report_id"]], row)
        bench = {pmid: (scorer._number(row.get("Mean")), [scorer._number(row.get("CI start")), scorer._number(row.get("CI end"))])
                 for pmid, row in wanted.items()}
        mine = {pmid: (scorer._number(row.get("value")), list(row.get("interval") or [])) for pmid, row in forest.items()}
        scored = next(rows)
        assert scored["group"] == group["group num"]
        out.append({"group": group["group num"], "metric": metric, "label": scored["label"], "said": scored["said"],
                    "right": scored["right"], "matched": scored["matched"], "pooled": scored["trials_read"] >= 2,
                    "trials_read": scored["trials_read"], "numbers_swapped": scored["numbers_swapped"],
                    "kherad": pooled(list(mine.values()), metric),
                    "reference_all": pooled(list(bench.values()), metric),
                    "reference_same": pooled([bench[pmid] for pmid in mine], metric)})
    return out


def relative(found: float | None, wanted: float | None) -> float | None:
    if found is None or wanted is None or wanted == 0:
        return None
    return abs(found - wanted) / abs(wanted)


def summary(items: list[dict[str, Any]]) -> dict[str, Any]:
    significant = [item for item in items if item["label"] != scorer.NOT_SIGNIFICANT]
    null = [item for item in items if item["label"] == scorer.NOT_SIGNIFICANT]
    out: dict[str, Any] = {
        "scoreable": len(items), "group": sum(i["matched"] for i in items), "pooled": sum(i["pooled"] for i in items),
        "right": sum(i["right"] for i in items),
        "label_not_significant": {"n": len(null), "right": sum(i["right"] for i in null)},
        "label_significant": {"n": len(significant), "right": sum(i["right"] for i in significant),
                              "said_not_significant": sum(i["said"] == scorer.NOT_SIGNIFICANT for i in significant)},
    }
    for key in ("reference_all", "reference_same"):
        differences = [d for d in (relative(i["kherad"], i[key]) for i in items if i["kherad"] is not None) if d is not None]
        out[f"pooled_vs_{key}"] = {
            "n": len(differences), "within_1pct": sum(d <= 0.01 for d in differences),
            "within_5pct": sum(d <= 0.05 for d in differences),
            "within_10pct": sum(d <= 0.10 for d in differences),
            "median_relative_difference": round(statistics.median(differences), 4) if differences else None}
    close_to = [relative(i["kherad"], i["reference_all"]) if i["right"] and i["kherad"] is not None else None for i in items]
    out["right_and_pooled_within"] = {f"{int(100 * limit)}pct": sum(d is not None and d <= limit for d in close_to)
                                      for limit in (0.05, 0.10)}
    out["estimates_in_group"] = sum(i["trials_read"] for i in items)
    out["estimates_swapped"] = sum(i["numbers_swapped"] for i in items)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--copies", default="targeted")
    parser.add_argument("--json")
    args = parser.parse_args()
    base = dataset.OUT / args.copies
    runner.REVIEWS, runner.RUNS = base / "reviews", base / "runs"
    scorer.SNAPSHOT = None
    report: dict[str, Any] = {}
    for condition in CONDITIONS:
        by_review = {number: analyses(f"r{number}-{condition}") for number in REVIEWS}
        every = [item for items in by_review.values() for item in items]
        rates = [sum(i["right"] for i in items) / len(items) for items in by_review.values() if items]
        averaged = {key: round(statistics.mean(sum(i[key] for i in items) / len(items) for items in by_review.values() if items), 4)
                    for key in ("matched", "pooled", "right")}
        report[condition] = {
            "all": summary(every),
            f"review_{LARGEST}": summary(by_review[LARGEST]),
            "other_four": summary([i for number, items in by_review.items() if number != LARGEST for i in items]),
            "by_review": {number: summary(items) for number, items in by_review.items()},
            "review_averaged_conclusion_rate": round(statistics.mean(rates), 4) if rates else None,
            "review_averaged_rates": averaged,
        }
    print(json.dumps(report, indent=1))
    if args.json:
        Path(args.json).write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
