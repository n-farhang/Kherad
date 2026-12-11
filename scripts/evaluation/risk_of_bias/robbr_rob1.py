"""RoB 1.0 on the 127 trials of RoBBR's Cochrane test set, scored as MedSR-Copilot scores risk of bias.

    PYTHONPATH=src .venv/bin/python scripts/evaluation/risk_of_bias/robbr_rob1.py extract
    PYTHONPATH=src .venv/bin/python scripts/evaluation/risk_of_bias/robbr_rob1.py run
    PYTHONPATH=src .venv/bin/python scripts/evaluation/risk_of_bias/robbr_rob1.py score [--json FILE]

RoBBR (Wang et al., EMNLP 2025; Hugging Face
dataset RoBBR-Benchmark/RoBBR, CC BY-NC 4.0) gives, for each trial of a Cochrane review, the article's
text and the review authors' judgement of each risk-of-bias item. MedSR-Copilot (medRxiv
10.64898/2026.07.30.26359375v2) reports 64.3% on "127 test samples from RoBBR", one sample a trial:
``Main_task_Cochrane_test.json`` holds 127 articles.

``extract`` downloads that file, checks it against the digest fixed in the plan, and writes each
article's text alone to ``texts/<row>.md`` and its labels to ``rows.json``. ``run`` gives each text to
the deployed RoB 1.0 tool as the report: nothing of the file's bias definitions, of the review's
description of the trial (``PICO``) or of its labels is given, and no judgement is printed. ``score``
is the paper's accuracy, with what the plan fixes beside it.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import urllib.request
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from medsr import medsr_srrob as srrob  # noqa: E402

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "data" / "reference" / "robbr-v1"
SOURCE = "https://huggingface.co/datasets/RoBBR-Benchmark/RoBBR/resolve/main/Main_task_Cochrane_test.json"
#: The file as it stood when the plan was written; another file is another benchmark.
SHA256 = "607484bd10f90723fa7eb3415745af819f22d37546b3ea2675f11dcc7a2663b4"
FRAMEWORK = "randomized_trials_rob1"
DOMAINS = srrob.DOMAINS
#: The words that name each of the five domains in RoBBR's item names.
WORDS = (("sequence_generation", ("sequence generation",)),
         ("allocation_concealment", ("allocation concealment",)),
         ("blinding_participants_personnel", ("participants and personnel", "performance")),
         ("blinding_outcome_assessment", ("outcome assessment", "detection")),
         ("incomplete_outcome_data", ("incomplete outcome", "attrition")))
RANK = {"low": 0, "unclear": 1, "high": 2}
PUBLISHED = 0.643
READINGS = ("most_severe", "any_match", "exact")


def named(item: str) -> list[str]:
    """The domains of the five that one of RoBBR's item names is about: none, one, or both blinding domains."""
    return [domain for domain, words in WORDS if any(word in item.lower() for word in words)]


def levels_of(items: list[tuple[str, str]]) -> tuple[dict[str, list[str]], dict[str, list[str]]]:
    """One trial's labels by domain: those of an item naming one domain, and those of an item naming two."""
    alone: dict[str, list[str]] = {}
    together: dict[str, list[str]] = {}
    for item, label in items:
        about = named(item)
        if label not in RANK:
            continue
        for domain in about:
            (alone if len(about) == 1 else together).setdefault(domain, []).append(label)
    return alone, together


def truth(items: list[tuple[str, str]], reading: str) -> dict[str, list[str]] | None:
    """The levels that count as right in each domain under one reading; ``None`` where the reading leaves the trial out.

    An item judging blinding as a whole stands for a blinding domain only where the review does not
    judge that domain alone. ``most_severe`` takes the most severe label of a domain judged several
    times (per outcome), ``any_match`` accepts any of them, and ``exact`` keeps only a trial judged on
    all five domains, each once and each by an item of its own.
    """
    alone, together = levels_of(items)
    if reading == "exact":
        if len(alone) < len(DOMAINS) or any(len(found) != 1 for found in alone.values()):
            return None
        return alone
    found = {domain: alone.get(domain) or together.get(domain) for domain in DOMAINS}
    found = {domain: given for domain, given in found.items() if given}
    if reading == "most_severe":
        found = {domain: [max(given, key=RANK.__getitem__)] for domain, given in found.items()}
    return found or None


def accuracy(right: dict[str, list[str]], said: dict[str, str | None] | None) -> float:
    """One trial's accuracy: the mean, over the domains it is labelled on, of a level that counts as right."""
    return sum(said is not None and said.get(domain) in given for domain, given in right.items()) / len(right)


def extract() -> None:
    (OUT / "texts").mkdir(parents=True, exist_ok=True)
    source = OUT / "Main_task_Cochrane_test.json"
    if not source.is_file():
        with urllib.request.urlopen(SOURCE, timeout=600) as response:
            source.write_bytes(response.read())
    digest = hashlib.sha256(source.read_bytes()).hexdigest()
    if digest != SHA256:
        raise SystemExit(f"{source.name} is not the file the plan was written on: {digest}")
    trials: dict[str, dict[str, Any]] = {}
    for entry in json.loads(source.read_text(encoding="utf-8")).values():
        trial = trials.setdefault(entry["paper_doi"], {"row": len(trials), "doi": entry["paper_doi"], "review": entry["objective"],
                                                       "text": entry["full_paper"], "items": []})
        if entry["full_paper"] != trial["text"]:
            raise SystemExit(f"{entry['paper_doi']} has two texts")
        trial["items"].append([entry["bias"], entry["label"]])
    reviews = {review: number for number, review in enumerate(dict.fromkeys(trial["review"] for trial in trials.values()))}
    rows = []
    for trial in trials.values():
        (OUT / "texts" / f"{trial['row']:03d}.md").write_text(trial["text"], encoding="utf-8")
        rows.append({"row": trial["row"], "doi": trial["doi"], "review": reviews[trial["review"]],
                     "characters": len(trial["text"]), "items": trial["items"]})
    (OUT / "rows.json").write_text(json.dumps({"sha256": digest, "rows": rows}, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"{len(rows)} trials of {len(reviews)} reviews, {sum(len(row['items']) for row in rows)} judgements")


def rows() -> list[dict[str, Any]]:
    return json.loads((OUT / "rows.json").read_text(encoding="utf-8"))["rows"]


def judged_path() -> Path:
    from medsr import medsr_rob1 as rob1
    return OUT / f"rob1_cochrane_test_{rob1.version()}.jsonl"


def run() -> None:
    from medsr import medsr_rob1 as rob1
    out = judged_path()
    finished = {row["row"] for row in rob1.current.read(out) if "error" not in row}
    assess = rob1.current.tool()
    for trial in rows():
        if trial["row"] in finished:
            continue
        path = OUT / "texts" / f"{trial['row']:03d}.md"
        row: dict[str, Any] = {"row": trial["row"], "doi": trial["doi"], "prompt": rob1.version()}
        try:
            state = {"retrieval": {trial["doi"]: {"artifact_path": str(path)}}}
            action = type("Action", (), {"input": {"report_id": trial["doi"], "frameworks": [FRAMEWORK]}})()
            observation = assess.execute(state, action)
            if not observation.success:
                raise RuntimeError(observation.message)
            assessed = observation.result["assessment"]
            if not assessed.get("items"):
                raise RuntimeError(str(assessed.get("not_assessable") or "no judgement was returned"))
            row["items"] = {item["domain"]: {key: item.get(key) for key in ("judgment", "rationale", "evidence_span")}
                            for item in assessed["items"]}
            row.update(model_version=assessed.get("model_version"), digest=hashlib.sha256(path.read_bytes()).hexdigest())
        except Exception as exc:  # noqa: BLE001  (a trial not assessed is a result: it counts as wrong)
            row["error"] = f"{type(exc).__name__}: {exc}"[:300]
        with out.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
        print(f"row {trial['row']:03d}: {'not assessed' if 'error' in row else 'assessed'}", flush=True)
    print("all rows done", flush=True)


def scored(trials: list[dict[str, Any]], judged: dict[int, dict[str, Any]], reading: str) -> list[dict[str, Any]]:
    """Each trial the reading keeps, with its accuracy and what always Low and the commonest level score on it."""
    kept = [(trial, right) for trial in trials if (right := truth([tuple(item) for item in trial["items"]], reading))]
    usual = {domain: max(srrob.LEVELS, key=[level for _, right in kept for level in right.get(domain, [])].count) for domain in DOMAINS}
    found = []
    for trial, right in kept:
        said = srrob.said_of(judged.get(trial["row"]))
        row = {**trial, "said": said, "labels": {domain: right[domain][0] if domain in right else None for domain in DOMAINS},
               "accuracy": accuracy(right, said), "low": accuracy(right, dict.fromkeys(DOMAINS, "low")), "usual": accuracy(right, usual)}
        found.append({**row, "over_low": row["accuracy"] - row["low"], "over_usual": row["accuracy"] - row["usual"]})
    return found


def measured(trials: list[dict[str, Any]], draws: int = srrob.DRAWS) -> dict[str, Any]:
    """What the plan reports for one reading: the accuracy with its interval, the rule against the published figure, the floors."""
    if not trials:
        return {"trials": 0}
    found = srrob.interval(trials, "accuracy", draws)
    return {"trials": len(trials), "reviews": len({trial["review"] for trial in trials}),
            "not_assessed": sum(trial["said"] is None for trial in trials), "accuracy": found,
            "against_published": srrob.against_published(found[1] / 100, found[2] / 100, PUBLISHED),
            "always_low": srrob.interval(trials, "low", draws), "over_always_low": srrob.interval(trials, "over_low", draws),
            "commonest_level": srrob.interval(trials, "usual", draws), "over_commonest_level": srrob.interval(trials, "over_usual", draws)}


def score() -> dict[str, Any]:
    from medsr import medsr_rob1 as rob1

    from kherad.domain.grounding import is_grounded
    judged = {row["row"]: row for row in rob1.current.read(judged_path())}
    trials = [trial for trial in rows() if trial["row"] in judged]
    quotes = found = 0
    for trial in trials:
        text = (OUT / "texts" / f"{trial['row']:03d}.md").read_text(encoding="utf-8")
        for item in (judged[trial["row"]].get("items") or {}).values():
            quote = item.get("evidence_span")
            quotes, found = quotes + bool(quote), found + bool(quote and is_grounded(quote, text))
    primary = scored(trials, judged, READINGS[0])
    return {"published": PUBLISHED, "rob1_prompt": rob1.version(), "trials_in_the_file": len(rows()), "trials_judged": len(judged),
            **{reading: measured(scored(trials, judged, reading)) for reading in READINGS},
            "within_the_text_limit": measured([trial for trial in primary if trial["characters"] <= 60_000]),
            "by_domain": srrob.by_domain(primary), "quotes": {"given": quotes, "in_the_text": found}}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("command", choices=("extract", "run", "score"))
    parser.add_argument("--json", type=Path, help="also write the score here")
    args = parser.parse_args()
    if args.command == "extract":
        extract()
    elif args.command == "run":
        run()
    else:
        report = score()
        print(json.dumps(report, indent=1))
        if args.json:
            args.json.write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
