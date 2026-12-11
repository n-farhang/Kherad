"""Score MedSR-Bench runs, or say whether a smoke run passed the gate.

    PYTHONPATH=src .venv/bin/python scripts/evaluation/medsr/medsr_score.py RUN --gate
    PYTHONPATH=src .venv/bin/python scripts/evaluation/medsr/medsr_score.py RUN [RUN ...] [--json FILE]

This reads
what scripts/evaluation/medsr/medsr_run.py left in each review's state, and writes nothing there.

Only the groups whose every trial the review retrieved are scored: the rest are
counted, as how much of the bench the review could reach. ``--trials`` scores
each retrieved trial's extraction and risk of bias alone, the smoke review
included, since neither compares a conclusion with its label. ``--gate`` reports
only whether the bench's groups and numbers can be found in what the review
produced. It never compares a conclusion with its label, so the
smoke review stays unscored.

A label states the direction of a significant pooled effect, whatever the outcome
is: above the null is "favor Intervention". It does not say the intervention
helped, and neither does anything printed here.
"""
from __future__ import annotations

import argparse
import json
import sqlite3
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from agentslr import lassa_score as lassa  # noqa: E402
from medsr import medsr_dataset as dataset  # noqa: E402
from medsr import medsr_run as runner  # noqa: E402
from medsr import medsr_trials as trials  # noqa: E402

ABOVE, BELOW, NOT_SIGNIFICANT = "favor Intervention", "favor comparison", "not significant"
CLASSES = (ABOVE, BELOW, NOT_SIGNIFICANT)
NO_CONCLUSION = "no conclusion"
#: The metric a bench group's effect measure is pooled on here. The backend has
#: no Peto estimator, so a Peto group is read on the odds ratio.
METRICS = {"Risk Ratio": "risk_ratio", "Odds Ratio": "odds_ratio", "Peto Odds Ratio": "odds_ratio",
           "Risk Difference": "risk_difference", "Mean Difference": "mean_difference",
           "Std. Mean Difference": "standardised_mean_difference"}
RATIOS = frozenset({"risk_ratio", "odds_ratio"})
#: What the synthesis did to a trial's number before it reached the group, and whether that was right.
ADJUSTMENTS = ("numbers_flipped", "flips_right", "flips_wrong", "numbers_rescaled", "rescales_right")
#: How near a number must be to the bench's to count.
TOLERANCE = 0.01
#: The 97.5th percentile of the normal distribution: a 95% interval's half-width in standard errors.
Z95 = 1.959963984540054
NOT_REPORTED_LABEL = "not reported"


def conclusion(interval: list[float] | None, estimate: float | None, null: float) -> str:
    """The rule behind the labels: an interval clear of the null, and the side it is on."""
    if not interval or estimate is None or None in interval:
        return NO_CONCLUSION
    if interval[0] <= null <= interval[1]:
        return NOT_SIGNIFICANT
    return ABOVE if estimate > null else BELOW


def close(found: float | None, wanted: float | None) -> bool:
    if found is None or wanted is None:
        return False
    return abs(found - wanted) <= TOLERANCE * max(abs(wanted), 1e-9)


def swapped(found: float | None, wanted: float | None, metric: str) -> bool:
    """Whether a number is the bench's with its arms the other way round."""
    if found is None or wanted is None:
        return False
    if metric in RATIOS:
        return found != 0 and close(1 / found, wanted)
    return close(-found, wanted)


def adjustments(number: dict[str, Any], metric: str) -> dict[str, int]:
    """Whether the synthesis turned or rescaled a trial's number, and whether that put it on the bench's.

    A number the synthesis multiplied by -1 because its report's scale ran the
    other way is a right flip when it now equals the bench's, and a wrong one
    when it equals the bench's with the sign reversed: the review entered it
    unturned. A swapped number the synthesis did not turn is the arms' roles.
    """
    flipped, rescaled = bool(number.get("flipped")), bool(number.get("rescaled"))
    right = close(number.get("found"), number.get("wanted"))
    reversed_ = swapped(number.get("found"), number.get("wanted"), metric)
    return {"numbers_flipped": int(flipped), "flips_right": int(flipped and right), "flips_wrong": int(flipped and reversed_),
            "numbers_rescaled": int(rescaled), "rescales_right": int(rescaled and right)}


def _text(value: Any) -> str:
    return " ".join(str(value or "").split()).lower()


def group_key(names: dict[str, str], metric: str) -> tuple[str, str, str]:
    """What a bench group and a produced group must share to be the same group.

    Not the subgroup. A bench subgroup belongs to one analysis -- a trial is
    "Radiation cystitis" in one and "No sham compression" in another -- and no
    review can be told it. Which subgroup's group a produced group is follows
    from its trials (``match``).
    """
    return (_text(names["outcome"]), _text(names["comparison"]), metric)


def produced_groups(state: dict[str, Any]) -> list[dict[str, Any]]:
    """The review's synthesis groups, each with its key and the PMIDs of its trials."""
    pmids = _pmid_by_report(state)
    found = []
    for group in (state.get("synthesis") or {}).get("groups") or []:
        dims = group.get("dimensions") or {}
        names = {"outcome": dims.get("outcome"), "comparison": dims.get("comparison")}
        names = {key: "" if _text(value) in {"", NOT_REPORTED_LABEL} else value for key, value in names.items()}
        trials = {pmids.get(report) for report in group.get("report_ids") or []} - {None, ""}
        found.append({"key": group_key(names, str(dims.get("metric"))), "trials": trials, "group": group})
    return found


def match(key: tuple[str, str, str], wanted: set[str], produced: list[dict[str, Any]]) -> dict[str, Any] | None:
    """The produced group of this key that holds the most of the bench group's trials, or ``None``."""
    best = max((item for item in produced if item["key"] == key), key=lambda item: len(item["trials"] & wanted),
               default=None)
    return best if best is not None and best["trials"] & wanted else None


def retrieved(state: dict[str, Any]) -> set[str]:
    """The PMIDs whose full text the review obtained."""
    pmids = _pmid_by_report(state)
    return {pmids.get(key) for key, entry in (state.get("retrieval") or {}).items() if entry.get("available")} - {None, ""}


_number = trials._number

#: Each trial's row for a bench group, by PMID: the numbers its label stands on.
gold_rows = dataset.group_rows


_pmid_by_report = trials.pmid_by_report


def gate(review: dict[str, Any], state: dict[str, Any]) -> dict[str, Any]:
    """Whether the bench's groups can be found, and whether their numbers can be read.

    Counted over the groups whose every trial the review retrieved: a group the
    review never had the papers for says nothing about what it did with them.
    """
    produced = produced_groups(state)
    obtained = retrieved(state)
    pmids = _pmid_by_report(state)
    groups = dataset.labelled_groups(review)
    fetchable = matched = pooled = trials_wanted = trials_read = 0
    unmatched = []
    used = set()
    for group in groups:
        key = group_key(runner.group_names(group), METRICS.get(group.get("Effect measure"), ""))
        wanted = set(gold_rows(review, group))
        if not wanted <= obtained:
            continue
        fetchable += 1
        trials_wanted += len(wanted)
        found = match(key, wanted, produced)
        if found is None:
            unmatched.append(" | ".join(key))
            continue
        used.add(id(found))
        matched += 1
        analysis = found["group"].get("analysis") or {}
        pooled += analysis.get("status") == "pooled"
        trials_read += len({pmids.get(row.get("report_id")) for row in analysis.get("forest") or []} & wanted)
    return {"labelled_groups": len(groups), "fetchable_groups": fetchable, "groups_produced": len(produced),
            "matched": matched, "pooled": pooled, "trials_wanted": trials_wanted, "trials_read": trials_read,
            "unmatched": unmatched,
            "produced_not_matched": [" | ".join(item["key"]) for item in produced if id(item) not in used]}


def bench_conclusion(forest: dict[str, dict[str, Any]], metric: str) -> str:
    """The conclusion the review's own per-trial estimates give over the bench group's trials.

    Pooled by the rule behind the labels: DerSimonian-Laird, a z interval. A
    group the review read fewer than two of the trials of has no conclusion.
    """
    from kherad.domain.evidence.meta_analysis import pool
    from kherad.domain.evidence.metrics import REGISTRY, from_pooling_scale, to_pooling_scale
    if metric not in REGISTRY:
        return NO_CONCLUSION
    scale = REGISTRY[metric]
    estimates = []
    for row in forest.values():
        value, interval = _number(row.get("value")), row.get("interval") or []
        if value is None or len(interval) != 2:
            continue
        points = [to_pooling_scale(scale, number) for number in (value, *interval)]
        if None in points or points[2] <= points[1]:
            continue
        estimates.append((points[0], (points[2] - points[1]) / (2 * Z95)))
    if len(estimates) < 2:
        return NO_CONCLUSION
    pooled = pool(estimates, random_effects=True, tau2_estimator="DL", hksj=False)
    natural = [from_pooling_scale(scale, bound) for bound in pooled.ci]
    null = scale.null if scale.null is not None else 0.0
    return conclusion(natural, from_pooling_scale(scale, pooled.estimate), null)


def score_conclusions(review: dict[str, Any], state: dict[str, Any], *, every: bool = False) -> list[dict[str, Any]]:
    """Each fetchable labelled group: what the review concluded, and how each number compares with the bench's.

    ``every`` scores the groups the review could not fetch too, as MedSR-Copilot's end-to-end
    accuracy does (scripts/evaluation/medsr/medsr_copilot.py): a group it never had the papers for is then wrong.
    """
    produced = produced_groups(state)
    obtained = retrieved(state)
    pmids = _pmid_by_report(state)
    measured = {m.get("measure_id"): m for m in ((state.get("synthesis") or {}).get("result") or {}).get("values") or []}
    rows = []
    for group in dataset.labelled_groups(review):
        metric = METRICS.get(group.get("Effect measure"), "")
        wanted = gold_rows(review, group)
        if not every and not set(wanted) <= obtained:
            continue
        found = match(group_key(runner.group_names(group), metric), set(wanted), produced)
        forest: dict[str, dict[str, Any]] = {}
        for row in ((found or {}).get("group") or {}).get("analysis", {}).get("forest") or []:
            pmid = pmids.get(row.get("report_id"))
            if pmid in wanted:
                forest.setdefault(pmid, row)
        said = bench_conclusion(forest, metric)
        numbers = {pmid: {"found": _number(forest[pmid].get("value")), "wanted": _number(row.get("Mean")),
                          "flipped": "direction_flipped" in measured.get(forest[pmid].get("measure_id"), {}),
                          "rescaled": "rescaled_from" in measured.get(forest[pmid].get("measure_id"), {})}
                   for pmid, row in wanted.items() if pmid in forest}
        adjusted = [adjustments(n, metric) for n in numbers.values()]
        rows.append({"group": group["group num"], "label": group["gt conclusion"], "said": said,
                     "right": said == group["gt conclusion"], "matched": found is not None, "trials": len(wanted),
                     "same_trials": found is not None and found["trials"] == set(wanted),
                     "trials_read": len(numbers),
                     "numbers_right": sum(close(n["found"], n["wanted"]) for n in numbers.values()),
                     "numbers_swapped": sum(swapped(n["found"], n["wanted"], metric) for n in numbers.values()),
                     **{key: sum(a[key] for a in adjusted) for key in ADJUSTMENTS}})
    return rows


def fate_of(row: dict[str, Any], extraction: dict[str, Any] | None, estimate: dict[str, Any] | None, *,
            shares: bool = False) -> str:
    """Where a wanted trial number ended: in its group right or not, extracted outside it, one arm, or absent.

    ``shares`` also counts an arm extracted as a percentage of its total (``trials.extracted_cells``).
    """
    if estimate is not None:
        return "right" if close(_number(estimate.get("value")), _number(row.get("Mean"))) else "differs"
    arms = trials.bench_arms(row)
    if arms is None or not extraction:
        return "absent"
    status = trials.compare_row(arms[0], arms[1], trials.extracted_cells(extraction, shares=shares))["status"]
    return {"found": "extracted", "arms_swapped": "extracted", "one_arm": "one_arm"}.get(status, "absent")


def wanted_numbers(review: dict[str, Any], state: dict[str, Any], *, shares: bool = False) -> list[dict[str, Any]]:
    """Every trial number a scoreable analysis needs, with its bench row, its report and where it ended."""
    produced, obtained, pmids = produced_groups(state), retrieved(state), _pmid_by_report(state)
    reports, extractions = trials.retrieved_reports(state), state.get("extraction") or {}
    numbers = []
    for group in dataset.labelled_groups(review):
        metric = METRICS.get(group.get("Effect measure"), "")
        wanted = gold_rows(review, group)
        if not set(wanted) <= obtained:
            continue
        found = match(group_key(runner.group_names(group), metric), set(wanted), produced)
        forest: dict[str, dict[str, Any]] = {}
        for row in ((found or {}).get("group") or {}).get("analysis", {}).get("forest") or []:
            if pmids.get(row.get("report_id")) in wanted:
                forest.setdefault(pmids[row["report_id"]], row)
        for pmid, row in wanted.items():
            numbers.append({"group": group["group num"], "pmid": pmid, "report_id": reports[pmid], "row": row,
                            "fate": fate_of(row, extractions.get(reports[pmid]), forest.get(pmid), shares=shares)})
    return numbers


def macro_f1(rows: list[dict[str, Any]], answer: Any = None) -> float:
    """Macro F1 over the three classes, a group with no conclusion being wrong in every class."""
    said = (lambda row: row["said"]) if answer is None else (lambda row: answer)
    scores = []
    for name in CLASSES:
        tp = sum(row["label"] == name and said(row) == name for row in rows)
        fp = sum(row["label"] != name and said(row) == name for row in rows)
        fn = sum(row["label"] == name and said(row) != name for row in rows)
        scores.append(2 * tp / (2 * tp + fp + fn) if tp else 0.0)
    return round(sum(scores) / len(CLASSES), 3)


def score_screening(pool: dict[str, Any], state: dict[str, Any]) -> dict[str, Any]:
    """Screening over the pool, the other records weighted back to what the search retrieved."""
    weight = pool["design"][dataset.OTHER]["weight"] or 0.0
    pmids = _pmid_by_report(state)
    answers = {pmids.get(key): lassa.agents_forward(entry) for key, entry in (state.get("screening") or {}).items()}
    positives = [record for record in pool["records"] if record["stratum"] == dataset.INCLUDED]
    others = [record for record in pool["records"] if record["stratum"] == dataset.OTHER]
    kept = sum(answers.get(record["pmid"]) is True for record in positives)
    sent = sum(answers.get(record["pmid"]) is True for record in others)
    weighted_sent = sent * weight
    recall = kept / len(positives) if positives else None
    precision = kept / (kept + weighted_sent) if kept + weighted_sent else None
    f1 = 2 * precision * recall / (precision + recall) if precision and recall else 0.0
    return {"included": len(positives), "kept": kept, "recall": round(recall, 3) if recall is not None else None,
            "others_sampled": len(others), "others_forwarded": sent, "precision_weighted": round(precision, 3) if precision else None,
            "f1_weighted": round(f1, 3), "unanswered": sum(answers.get(record["pmid"]) is None for record in pool["records"]),
            "missed": [record["pmid"] for record in positives if answers.get(record["pmid"]) is not True],
            "search_recall": round(pool["included_retrieved"] / pool["included"], 3) if pool["included"] else None,
            "search_retrieved": pool["retrieved_total"]}


def retrieval(pool: dict[str, Any], state: dict[str, Any]) -> dict[str, Any]:
    pmids = _pmid_by_report(state)
    entries = {pmids.get(key): entry for key, entry in (state.get("retrieval") or {}).items()}
    wanted = [record["pmid"] for record in pool["records"] if record["stratum"] == dataset.INCLUDED]
    sought = [pmid for pmid in wanted if pmid in entries]
    return {"included_sought": len(sought), "included_retrieved": sum(bool(entries[pmid].get("available")) for pmid in sought)}


#: Read each run's state from a backup, a directory of ``<run>.sqlite3``, and not from the run as it now stands:
#: a reading that stands is drawn again from the states it was scored on, after the runs have gone further.
SNAPSHOT: Path | None = None


def store(name: str) -> Path:
    return SNAPSHOT / f"{name}.sqlite3" if SNAPSHOT else runner.REVIEWS / name / "review.sqlite3"


def load(name: str) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any], dict[str, Any]]:
    """A run's description, its bench review, its pool and its state."""
    meta = json.loads((runner.RUNS / f"{name}.json").read_text(encoding="utf-8"))
    pool = json.loads((dataset.OUT / f"review-{meta['review']}" / "pool.json").read_text(encoding="utf-8"))
    connection = sqlite3.connect(f"file:{store(name)}?mode=ro", uri=True)
    try:
        state = json.loads(connection.execute("SELECT state_json FROM reviews").fetchone()[0])
    finally:
        connection.close()
    review = dataset.read_review(meta["review"])
    return meta, runner.by_measure(review) if runner.declared_by_measure(review, state) else review, pool, state


def group_metric_key(group: dict[str, Any]) -> tuple[str, str, str]:
    return group_key(runner.group_names(group), METRICS.get(group.get("Effect measure"), ""))


def score_trials(review: dict[str, Any], state: dict[str, Any]) -> dict[str, Any]:
    """Each retrieved trial's numbers and risk-of-bias judgements, against the bench's."""
    return {"extraction": trials.score_extraction(review, state, rows_of=gold_rows, key_of=group_metric_key,
                                                  produced=produced_groups(state)),
            "risk_of_bias": trials.score_risk_of_bias(review, state)}


def score_run(name: str) -> dict[str, Any]:
    meta, review, pool, state = load(name)
    rows = score_conclusions(review, state)
    right = sum(row["right"] for row in rows)
    wanted = sum(row["trials"] for row in rows)
    numbers = sum(row["trials_read"] for row in rows)
    return {"name": name, "review": meta["review"], "condition": meta["condition"], "status": state.get("status"),
            "screening": score_screening(pool, state), "retrieval": retrieval(pool, state),
            "labelled_groups": len(dataset.labelled_groups(review)), "groups": len(rows),
            "groups_matched": sum(row["matched"] for row in rows),
            "groups_same_trials": sum(row["same_trials"] for row in rows),
            "conclusion_accuracy": round(right / len(rows), 3) if rows else None,
            "macro_f1": macro_f1(rows), "always_not_significant": {
                "accuracy": round(sum(row["label"] == NOT_SIGNIFICANT for row in rows) / len(rows), 3) if rows else None,
                "macro_f1": macro_f1(rows, NOT_SIGNIFICANT)},
            "no_conclusion": sum(row["said"] == NO_CONCLUSION for row in rows),
            "group_recall": round(sum(row["trials_read"] >= 2 for row in rows) / len(rows), 3) if rows else None,
            "trials_wanted": wanted, "trials_read": numbers,
            "numbers_right": sum(row["numbers_right"] for row in rows),
            "numbers_swapped": sum(row["numbers_swapped"] for row in rows),
            **{key: sum(row[key] for row in rows) for key in ADJUSTMENTS},
            "number_accuracy": round(sum(row["numbers_right"] for row in rows) / numbers, 3) if numbers else None,
            "rows": rows, "per_trial": score_trials(review, state)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("runs", nargs="+")
    parser.add_argument("--gate", action="store_true", help="only whether the groups and numbers can be found")
    parser.add_argument("--trials", action="store_true", help="only each retrieved trial's extraction and risk of bias")
    parser.add_argument("--json", help="also write the scores here")
    args = parser.parse_args()
    if args.trials:
        report: Any = {}
        for name in args.runs:
            _, review, _, state = load(name)
            report[name] = score_trials(review, state)
    elif args.gate:
        report = {}
        for name in args.runs:
            _, review, _, state = load(name)
            report[name] = gate(review, state)
    else:
        report = {name: score_run(name) for name in args.runs}
    print(json.dumps(report, indent=1, ensure_ascii=False))
    if args.json:
        Path(args.json).write_text(json.dumps(report, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
