"""Risk of bias judged with Cochrane RoB 1.0 itself, scored as MedSR-Copilot scores its own.

    PYTHONPATH=src .venv/bin/python scripts/evaluation/medsr/medsr_rob1.py run scored     # the 30 trials of the five scored reviews
    PYTHONPATH=src .venv/bin/python scripts/evaluation/medsr/medsr_rob1.py run heldout    # the 60 held-out trials
    PYTHONPATH=src .venv/bin/python scripts/evaluation/medsr/medsr_rob1.py run more       # every other retrieved trial
    PYTHONPATH=src .venv/bin/python scripts/evaluation/medsr/medsr_rob1.py score [--json FILE]

MedSR-Copilot (medRxiv 10.64898/2026.07.30.26359375v2) reports risk-of-bias accuracy:
over five Cochrane RoB 1.0 domains (sequence generation, allocation concealment, blinding of
participants and personnel, blinding of outcome assessment, incomplete outcome data), each
judgement right or wrong against the review authors', a trial's score the mean over its
domains and the result the mean over trials (70.1% on its 249 test trials).
``scripts/evaluation/medsr/medsr_copilot.py`` reads Kherad's RoB 2 judgements by that rule, each of the five
answered by the RoB 2 domain that asks the nearest question. That is a mapping of one tool
onto another. Here the assessor judges with RoB 1.0 itself (``randomized_trials_rob1``:
the Handbook's criteria, levels low, high and unclear), so the comparison is the paper's
measure on the paper's instrument, with no mapping.

Decided before anything was run:

* **Trials.** The same two sets as every other risk-of-bias reading: the 30 trials of the
  five scored reviews (``medsr_rob_current.scored_trials``) and the 60 held out
  (``medsr_rob_prompt.sample``), the same files and text, the same local model.
* **Reference.** The bench's RoB 1.0 judgements of the five domains.
* **Measure.** MedSR-Copilot's, as its paper defines it (Sections 2.2 and 4.3): "Accuracy
  measures whether the predicted risk level (high, unclear, or low) matches the
  human-annotated label"; "the Accuracy of each RCT sample is calculated as the average
  judgment accuracy across its five RoB domains"; "the final RoB accuracy is reported as the
  average across all RCT samples". The input is the trial's full text and the RoB 1 tool.
  The paper gives one label per domain and says nothing of a trial the bench judges on fewer
  than five domains or judges one domain several times (per outcome, as "Blinding of outcome
  assessment" often is), and no code is released. So the reading that takes no choice the
  paper does not make (``exact``) is over the trials the bench judges on all five domains,
  each once. Two readings over every trial stand beside it: the most severe judgement of a
  domain judged several times as the label (``most_severe``, as ``medsr_copilot.bench_five``
  reads the bench), and a prediction counted right when it matches any of them
  (``any_match``); a trial with fewer than five is averaged over those it has.
* **Also read.** Always answering Low on the same trials, which the paper does not report,
  and the RoB 2 judgements read through the mapping on the same trials.

MedSR-Copilot's own 249 test trials are scored by medsr_srrob.py; this script uses the
same measure and tool on other trials. One run, one model for every role.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from medsr import medsr_copilot as copilot  # noqa: E402
from medsr import medsr_rob_current as current  # noqa: E402
from medsr import medsr_rob_prompt as earlier  # noqa: E402

FRAMEWORK = "randomized_trials_rob1"
#: Each of the paper's five domains, by the key ``medsr_copilot`` gives it, and the RoB 1.0 domain that is it.
SAME = {"sequence_generation": "sequence_generation", "allocation_concealment": "allocation_concealment",
        "blinding_participants": "blinding_participants_personnel",
        "blinding_assessment": "blinding_outcome_assessment", "incomplete_outcome": "incomplete_outcome_data"}
#: Reviews whose trials are not judged for the comparison: the scored five and the smoke review, and the unseen three.
LEFT_OUT = earlier.SEEN | {76, 92, 79}
#: The comparison with MedSR-Copilot's published accuracy: resamples of whole
#: reviews, and how near the whole interval must be to count as the same level.
DRAWS, SEED, MARGIN = 10_000, 20261119, 0.05


def more() -> list[dict[str, Any]]:
    """Every retrieved trial the bench judges on all five domains, outside the reviews left out and the sets judged."""
    judged = {(trial["review"], trial["pmid"]) for name in ("scored", "heldout") for trial in SETS[name]()}
    found = []
    for folder in sorted((path for path in earlier.FETCHED.iterdir() if path.is_dir()), key=lambda path: int(path.name)):
        number = int(folder.name)
        if number in LEFT_OUT:
            continue
        review = copilot.dataset.read_review(number)
        for trial in review["trials"]:
            pmid = str(trial["pmid"])
            path = next((item for item in sorted(folder.glob(f"{pmid}.*")) if item.suffix != ".md"), None)
            if path is not None and (number, pmid) not in judged and len(copilot.bench_five(review, trial.get("study name") or "")) == 5:
                found.append({"review": number, "pmid": pmid, "path": str(path)})
    return found


SETS = {"scored": current.scored_trials, "heldout": earlier.sample, "more": more}


def version() -> str:
    from kherad.agents.risk_bias.evaluator import CRITERIA
    return CRITERIA["rob1"].version


def path(name: str) -> Path:
    return current.FOLDER / f"rob1_{name}_{version()}.jsonl"


def run(name: str) -> None:
    out = path(name)
    finished = {(row["review"], row["pmid"]) for row in current.read(out) if "error" not in row}
    out.parent.mkdir(parents=True, exist_ok=True)
    assess = current.tool()
    for trial in SETS[name]():
        if (trial["review"], trial["pmid"]) in finished:
            continue
        row: dict[str, Any] = {"review": trial["review"], "pmid": trial["pmid"], "prompt": version()}
        try:
            state = {"retrieval": {trial["pmid"]: {"artifact_path": trial["path"]}}}
            action = type("Action", (), {"input": {"report_id": trial["pmid"], "frameworks": [FRAMEWORK]}})()
            observation = assess.execute(state, action)
            if not observation.success:
                raise RuntimeError(observation.message)
            assessed = observation.result["assessment"]
            row["items"] = {item["domain"]: {key: item.get(key) for key in ("judgment", "rationale", "evidence_span")}
                            for item in assessed["items"]}
            row.update(model_version=assessed.get("model_version"),
                       digest=hashlib.sha256(Path(trial["path"]).read_bytes()).hexdigest())
        except Exception as exc:
            row["error"] = f"{type(exc).__name__}: {exc}"[:300]
        with out.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
        print(f"{name} review {trial['review']} {trial['pmid']}: "
              f"{row.get('error') or {d: i['judgment'] for d, i in row['items'].items()}}", flush=True)


def bench_levels(review: dict[str, Any], study: str) -> dict[str, list[str]]:
    """Every judgement the bench gives each of the five domains for one trial, in its order.

    A column naming two of the five (a combined blinding domain) is not one domain's label
    and is left out, as ``medsr_copilot.bench_five`` treats it as a fallback only.
    """
    entry = next((row for row in review.get(study) or [] if isinstance(row, dict) and row.get("RoB")), None)
    found: dict[str, list[str]] = {}
    for name, value in (entry or {}).items():
        level = copilot.LEVELS.get(str(value).strip().lower().removesuffix(" risk"))
        if not name.startswith("Domain") or "Support for judgement" in name or level is None:
            continue
        named = [key for key, words, _ in copilot.FIVE if any(word in name.lower() for word in words)]
        if len(named) == 1:
            found.setdefault(named[0], []).append(level)
    return found


def readings(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """MedSR-Copilot's accuracy over these judged trials, read three ways, with always-Low beside each."""
    from statistics import mean
    reviews: dict[int, dict[str, Any]] = {}
    trials_read = []
    for row in rows:
        review = reviews.setdefault(row["review"], copilot.dataset.read_review(row["review"]))
        study = next((t.get("study name") for t in review.get("trials") or [] if str(t["pmid"]) == row["pmid"]), "")
        said = {key: copilot.SAID.get(str((row["items"].get(SAME[key]) or {}).get("judgment")))
                for key in SAME} if "items" in row and any(d in row["items"] for d in SAME.values()) else \
            {key: copilot.SAID.get(str((row["items"].get(source) or {}).get("judgment")))
             for key, _, source in copilot.FIVE}
        trials_read.append((bench_levels(review, study or ""), copilot.bench_five(review, study or ""), said))
    out: dict[str, Any] = {}
    for reading in ("exact", "most_severe", "any_match"):
        accuracy, floor = [], []
        for levels, severe, said in trials_read:
            if reading == "exact":
                if len(levels) < 5 or any(len(found) != 1 for found in levels.values()):
                    continue
                truth = {key: [found[0]] for key, found in levels.items()}
            elif reading == "most_severe":
                truth = {key: [level] for key, level in severe.items()}
            else:
                truth = levels or {key: [level] for key, level in severe.items()}
            if not truth:
                continue
            accuracy.append(mean(said.get(key) in found for key, found in truth.items()))
            floor.append(mean("low" in found for found in truth.values()))
        out[reading] = {"trials": len(accuracy), "accuracy": round(mean(accuracy), 3) if accuracy else None,
                        "always_low": round(mean(floor), 3) if floor else None}
    return out


def per_trial(rows: list[dict[str, Any]], reading: str = "exact") -> list[dict[str, Any]]:
    """Each judged trial's accuracy over its domains and what always answering Low scores on it, with its review."""
    from statistics import mean
    reviews: dict[int, dict[str, Any]] = {}
    found = []
    for row in rows:
        review = reviews.setdefault(row["review"], copilot.dataset.read_review(row["review"]))
        study = next((t.get("study name") for t in review.get("trials") or [] if str(t["pmid"]) == row["pmid"]), "")
        said = {key: copilot.SAID.get(str((row["items"].get(SAME[key]) or {}).get("judgment"))) for key in SAME}
        levels = bench_levels(review, study or "")
        if reading == "exact":
            if len(levels) < 5 or any(len(given) != 1 for given in levels.values()):
                continue
            truth = {key: given[0] for key, given in levels.items()}
        else:
            truth = dict(copilot.bench_five(review, study or ""))
        if truth:
            found.append({"review": row["review"], "accuracy": mean(said.get(key) == level for key, level in truth.items()),
                          "always_low": mean(level == "low" for level in truth.values())})
    return found


def interval(trials: list[dict[str, Any]], value, draws: int = DRAWS, seed: int = SEED) -> tuple[float, float, float]:
    """The mean of ``value(trial)`` over trials, and its 95% interval from resamples of whole reviews."""
    import random
    from statistics import mean
    by_review: dict[int, list[float]] = {}
    for trial in trials:
        by_review.setdefault(trial["review"], []).append(value(trial))
    clusters, rng, means = list(by_review.values()), random.Random(seed), []
    for _ in range(draws):
        drawn = [x for cluster in rng.choices(clusters, k=len(clusters)) for x in cluster]
        means.append(mean(drawn))
    means.sort()
    return mean(value(trial) for trial in trials), means[int(0.025 * draws)], means[min(draws - 1, int(0.975 * draws))]


def level(low: float, high: float, published: float, margin: float = MARGIN) -> str:
    """What an interval says against a published figure, by the rule fixed before any trial was judged."""
    if low > published:
        return "above"
    if high < published:
        return "below"
    if low >= published - margin and high <= published + margin:
        return "at its level"
    return "not distinguishable"


def comparison(rows: list[dict[str, Any]], reading: str = "exact", draws: int = DRAWS) -> dict[str, Any]:
    """The accuracy of these judged trials against MedSR-Copilot's, and against always answering Low on them."""
    trials = per_trial(rows, reading)
    if not trials:
        return {"trials": 0}
    accuracy = interval(trials, lambda trial: trial["accuracy"], draws)
    over_low = interval(trials, lambda trial: trial["accuracy"] - trial["always_low"], draws)
    published = copilot.PUBLISHED["rob_accuracy"]
    return {"trials": len(trials), "reviews": len({trial["review"] for trial in trials}),
            "accuracy": round(accuracy[0], 3), "interval": [round(accuracy[1], 3), round(accuracy[2], 3)],
            "against_published": level(accuracy[1], accuracy[2], published),
            "always_low": round(sum(trial["always_low"] for trial in trials) / len(trials), 3),
            "over_always_low": round(over_low[0], 3), "over_always_low_interval": [round(over_low[1], 3), round(over_low[2], 3)]}


def as_five(said: dict[str, Any]) -> dict[str, Any]:
    """RoB 1.0 judgements under the names ``medsr_copilot.rob`` reads them by: its RoB 2 source domains."""
    return {source: said.get(SAME[key]) for key, _, source in copilot.FIVE if said.get(SAME[key]) is not None}


def score() -> dict[str, Any]:
    out: dict[str, Any] = {"published": copilot.PUBLISHED["rob_accuracy"], "rob1_prompt": version()}
    rob2 = current.current_version().removeprefix("risk-of-bias-")
    judged = {name: [row for row in current.read(path(name)) if "error" not in row] for name in SETS}
    outside = judged["heldout"] + judged["more"]
    out["comparison"] = {"rule": f"whole 95% interval above, below, or within {MARGIN:.2f} of the published accuracy",
                         **{f"{which}_{reading}": comparison(rows, reading)
                            for which, rows in (("outside_the_five", outside), ("new_trials", judged["more"]))
                            for reading in ("exact", "most_severe")}}
    for name in ("scored", "heldout"):
        rows = judged[name]
        keep = {(row["review"], row["pmid"]) for row in rows}
        rob1 = [(bench, as_five(said)) for bench, said in copilot.judged(rows)]
        mapped = copilot.judged(current.read(current.FOLDER / f"{name}_{rob2}.jsonl"), keep)
        mapped_rows = [row for row in current.read(current.FOLDER / f"{name}_{rob2}.jsonl")
                       if "error" not in row and (row["review"], row["pmid"]) in keep]
        out[name] = {"trials_judged": len(rows), "errors": sum("error" in row for row in current.read(path(name))),
                     "rob1": readings(rows), f"rob2_{rob2}_mapped": readings(mapped_rows),
                     "rob1_by_domain": copilot.rob(rob1)["by_domain"], "rob2_mapped_by_domain":
                     copilot.rob(mapped)["by_domain"]}
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("command", choices=("run", "score"))
    parser.add_argument("set", nargs="?", choices=tuple(SETS))
    parser.add_argument("--json", help="also write the score here")
    args = parser.parse_args()
    if args.command == "run":
        for name in [args.set] if args.set else list(SETS):
            run(name)
        return
    report = score()
    print(json.dumps(report, indent=1))
    if args.json:
        Path(args.json).write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
