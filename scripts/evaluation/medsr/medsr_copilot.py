"""Read the MedSR-Bench runs on MedSR-Copilot's own measures, beside this evaluation's.

    PYTHONPATH=src .venv/bin/python scripts/evaluation/medsr/medsr_copilot.py [--json FILE]

The paper (medRxiv 10.64898/2026.07.30.26359375v2) scores three things this evaluation
also produces, each by another rule than scripts/evaluation/medsr/medsr_score.py and medsr_trials.py use.
This reads the same stored runs and judgements by the paper's rules, and writes nothing
there. The released code holds no scorer, so each rule below is the paper's sentence, and
where the sentence leaves a choice the choice is said.

**Conclusion, end to end.** "The proportion of analysis groups for which the predicted
conclusion category matches", over every labelled group, the review having searched and
screened for itself. So the runs in which the review chose its trials are read, over every
labelled group and not only those whose trials were all retrieved, and a group with no
estimate is wrong. The paper does not say how it counts such a group.

**Extraction, full texts given.** A sample is "an analysis-group-study pair". *Group
recall* is the share of pairs "for which the method successfully identifies corresponding
extractable data": here, the trial has an estimate in the review's group of the bench
group's names. *Data-item accuracy* is "the proportion of standardized numerical values
that match the ground-truth labels": here, of a pair's arm numbers (events and totals, or
means, SDs and totals), how many one extracted outcome of the trial gives, the outcome that
gives the most. The outcome's name is not compared, so this is the most that could be
right. Read on the runs given the bench's trials, over the trials retrieved: the paper's
methods are handed every full text.

**Risk of bias.** Cochrane RoB 1.0, five domains, each right or wrong; a trial's score is
the mean over its domains and the result the mean over trials. The backend judges with
RoB 2, so each of the five is answered by the RoB 2 domain that asks the nearest question
(``FIVE``), randomisation answering two of them, and "some concerns" or "unclear" reads as
Unclear. Two of the five are one question in both tools (``SHARED``) and are also read
alone. Where the bench judges a domain several times the most severe stands. Always
answering Low is scored on the same trials, because the paper gives no such floor.

None of these is the paper's sample: its 25 reviews and its 249 test trials are not
released, so the measure is the same and the trials are not.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from medsr import medsr_dataset as dataset  # noqa: E402
from medsr import medsr_rob_current as current  # noqa: E402
from medsr import medsr_score as scorer  # noqa: E402
from medsr import medsr_trials as trials  # noqa: E402

REVIEWS = (32, 36, 64, 78, 88)
#: What the paper reports, on its own reviews and trials.
PUBLISHED = {"conclusion_accuracy": 0.636, "group_recall": 0.905, "data_item_accuracy": 0.635, "rob_accuracy": 0.701}
#: The paper's five RoB 1.0 domains: the words that name each in the bench, and the RoB 2 domain that answers it.
FIVE: tuple[tuple[str, tuple[str, ...], str], ...] = (
    ("sequence_generation", ("sequence generation",), "randomization"),
    ("allocation_concealment", ("allocation concealment",), "randomization"),
    ("blinding_participants", ("participants and personnel", "performance bias"), "deviations"),
    ("blinding_assessment", ("outcome assessment", "detection bias", "outcome assessors"), "measurement"),
    ("incomplete_outcome", ("incomplete outcome", "attrition bias"), "missing_outcome"),
)
#: The two that ask one question in RoB 1.0 and in RoB 2.
SHARED = ("blinding_assessment", "incomplete_outcome")
LEVELS = {"low": "low", "unclear": "unclear", "high": "high"}
#: A RoB 2 level as RoB 1.0 would say it.
SAID = {"low": "low", "some_concerns": "unclear", "unclear": "unclear", "high": "high"}
RANK = {"low": 0, "unclear": 1, "high": 2}


def share(count: float, of: int) -> float | None:
    return round(count / of, 3) if of else None


# --- conclusions --------------------------------------------------------------------------

def conclusions(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Accuracy as the paper defines it over these groups, with the floor it does not report."""
    return {"groups": len(rows), "right": sum(row["right"] for row in rows),
            "accuracy": share(sum(row["right"] for row in rows), len(rows)),
            "macro_f1": scorer.macro_f1(rows) if rows else None,
            "no_conclusion": sum(row["said"] == scorer.NO_CONCLUSION for row in rows),
            "always_not_significant": share(sum(row["label"] == scorer.NOT_SIGNIFICANT for row in rows), len(rows))}


# --- extraction ---------------------------------------------------------------------------

def item_hits(kind: str, arms: dict[str, dict[str, float | None]], cells: list[dict[str, dict[str, Any]]]) -> tuple[int, int]:
    """How many of a pair's arm numbers one extracted outcome gives, at most, and how many there are."""
    wanted = [(arm, name, value) for arm, numbers in arms.items() for name, value in numbers.items() if value is not None]
    exact = {"events", "n"}
    best = 0
    for cell in cells:
        hits = sum((trials._equal if name in exact else trials._near)((cell.get(arm) or {}).get(name), value)
                   for arm, name, value in wanted)
        best = max(best, hits)
    return best, len(wanted)


def in_group(report_id: str, key: tuple[str, str, str], produced: list[dict[str, Any]]) -> bool:
    """Whether the trial has an estimate in a group the review made under the bench group's names."""
    return any(row.get("report_id") == report_id for item in produced if item["key"] == key
               for row in (item["group"].get("analysis") or {}).get("forest") or [])


def extraction_pairs(review: dict[str, Any], state: dict[str, Any]) -> list[dict[str, Any]]:
    """Every group-study pair of the trials the review retrieved, with what it identified and how many numbers match."""
    reports = trials.retrieved_reports(state)
    produced = scorer.produced_groups(state)
    extractions = state.get("extraction") or {}
    pairs = []
    for group in review.get("study group") or []:
        for pmid, row in scorer.gold_rows(review, group).items():
            arms = trials.bench_arms(row) if pmid in reports else None
            if arms is None:
                continue
            cells = trials.extracted_cells(extractions.get(reports[pmid]) or {})
            hits, items = item_hits(arms[0], arms[1], cells)
            pairs.append({"pmid": pmid, "group": group["group num"], "items": items, "items_right": hits,
                          "identified": in_group(reports[pmid], scorer.group_metric_key(group), produced)})
    return pairs


def extraction(pairs: list[dict[str, Any]]) -> dict[str, Any]:
    found = [pair for pair in pairs if pair["identified"]]
    return {"pairs": len(pairs), "identified": len(found), "group_recall": share(len(found), len(pairs)),
            "items": sum(pair["items"] for pair in pairs), "items_right": sum(pair["items_right"] for pair in pairs),
            "data_item_accuracy": share(sum(pair["items_right"] for pair in pairs), sum(pair["items"] for pair in pairs)),
            "data_item_accuracy_identified": share(sum(pair["items_right"] for pair in found),
                                                   sum(pair["items"] for pair in found))}


# --- risk of bias -------------------------------------------------------------------------

def bench_five(review: dict[str, Any], study: str) -> dict[str, str]:
    """One trial's bench judgements on the paper's five RoB 1.0 domains, the most severe of each.

    A judgement of blinding as a whole names both blinding domains, and stands for one only
    where the bench does not judge that one alone, as scripts/evaluation/medsr/medsr_trials.py reads it.
    """
    entry = next((row for row in review.get(study) or [] if isinstance(row, dict) and row.get("RoB")), None)
    alone: dict[str, str] = {}
    together: dict[str, str] = {}
    for name, value in (entry or {}).items():
        level = LEVELS.get(str(value).strip().lower().removesuffix(" risk"))
        if not name.startswith("Domain") or "Support for judgement" in name or level is None:
            continue
        named = [key for key, words, _ in FIVE if any(word in name.lower() for word in words)]
        for domain in named:
            found = alone if len(named) == 1 else together
            if RANK[level] >= RANK[found.get(domain, "low")]:
                found[domain] = level
    return {**together, **alone}


def rob_trial(bench: dict[str, str], said: dict[str, Any], domains: tuple[str, ...]) -> dict[str, float] | None:
    """One trial: the share of the bench's domains answered at its level, and what always-Low scores."""
    answer = {key: SAID.get(str(said.get(source))) for key, _, source in FIVE}
    judged = [key for key in domains if key in bench]
    if not judged:
        return None
    return {"accuracy": sum(answer[key] == bench[key] for key in judged) / len(judged),
            "always_low": sum(bench[key] == "low" for key in judged) / len(judged)}


def rob(trials_judged: list[tuple[dict[str, str], dict[str, Any]]]) -> dict[str, Any]:
    """The paper's accuracy over these trials, on its five domains and on the two both tools ask alike."""
    out: dict[str, Any] = {"trials": len(trials_judged)}
    for label, domains in (("five", tuple(key for key, _, _ in FIVE)), ("shared", SHARED)):
        scores = [score for bench, said in trials_judged if (score := rob_trial(bench, said, domains))]
        out[label] = {"trials": len(scores), "accuracy": share(sum(s["accuracy"] for s in scores), len(scores)),
                      "always_low": share(sum(s["always_low"] for s in scores), len(scores))}
    out["by_domain"] = {
        key: {"judged": sum(key in bench for bench, _ in trials_judged),
              "right": sum(SAID.get(str(said.get(source))) == bench[key] for bench, said in trials_judged if key in bench)}
        for key, _, source in FIVE}
    return out


def judged(rows: list[dict[str, Any]], keep: set[tuple[int, str]] | None = None) -> list[tuple[dict[str, str], dict[str, Any]]]:
    """Stored judgements (review, pmid, items) paired with the bench's five domains for the same trial."""
    reviews: dict[int, dict[str, Any]] = {}
    out = []
    for row in rows:
        if "error" in row or (keep is not None and (row["review"], row["pmid"]) not in keep):
            continue
        review = reviews.setdefault(row["review"], dataset.read_review(row["review"]))
        study = next((t.get("study name") for t in review.get("trials") or [] if str(t["pmid"]) == row["pmid"]), "")
        bench = bench_five(review, study or "")
        if bench:
            out.append((bench, {domain: (item or {}).get("judgment") for domain, item in (row.get("items") or {}).items()}))
    return out


# --- the reading --------------------------------------------------------------------------

def read_runs() -> dict[str, Any]:
    chosen: list[dict[str, Any]] = []
    reachable: list[dict[str, Any]] = []
    pairs: list[dict[str, Any]] = []
    for number in REVIEWS:
        _, review, _, state = scorer.load(f"r{number}-ai")
        chosen += scorer.score_conclusions(review, state, every=True)
        reachable += scorer.score_conclusions(review, state)
        _, review, _, state = scorer.load(f"r{number}-gold")
        pairs += extraction_pairs(review, state)
    return {"conclusion_every_group": conclusions(chosen), "conclusion_reachable_groups": conclusions(reachable),
            "extraction": extraction(pairs)}


def read_rob() -> dict[str, Any]:
    version = current.current_version().removeprefix("risk-of-bias-")
    out = {}
    for name in ("scored", "heldout"):
        path = current.FOLDER / f"{name}_{version}.jsonl"
        if path.is_file():
            out[name] = rob(judged(current.read(path)))
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--json", help="also write the reading here")
    args = parser.parse_args()
    report = {"published": PUBLISHED, **read_runs(), "risk_of_bias": read_rob()}
    print(json.dumps(report, indent=1, ensure_ascii=False))
    if args.json:
        Path(args.json).write_text(json.dumps(report, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
