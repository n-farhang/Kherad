"""RoB 1.0 on MedSR-Copilot's own 249 test trials, with the text its file gives.

    uv run --no-project --with pyarrow python -I scripts/evaluation/medsr/medsr_srrob.py extract
    PYTHONPATH=src .venv/bin/python scripts/evaluation/medsr/medsr_srrob.py run
    PYTHONPATH=src .venv/bin/python scripts/evaluation/medsr/medsr_srrob.py score
    PYTHONPATH=src:scripts/evaluation .venv/bin/python scripts/evaluation/medsr/medsr_srrob.py run-own
    PYTHONPATH=src:scripts/evaluation .venv/bin/python scripts/evaluation/medsr/medsr_srrob.py score-own
    PYTHONPATH=src .venv/bin/python scripts/evaluation/medsr/medsr_srrob.py missing

MedSR-Copilot
publishes the 955 trials its risk-of-bias model SR-RoB-7B was trained on and the 249 it was tested
on (Hugging Face dataset halfmorepiece/MedSR-Bench, SR-RoB-7B-dataset/). Each test row is one
prompt: the trial's text, then the criteria, a worked example and the output format.

``extract`` keeps test.parquet under data/reference/medsr-v1/srrob-test/ and writes, for each row,
the trial's text alone to ``texts/<row>.md`` and its labels to ``rows.json``. It is the one step
that reads parquet, which the project's environment does not, so it runs on its own with pyarrow
and imports nothing of the project. ``run`` gives each text to the deployed RoB 1.0 tool as the
report, nothing changed and nothing of the file's instructions or labels given, and prints no
judgement. ``score`` is the paper's accuracy, with what the plan fixes beside it.

``run-own`` and ``score-own`` read the same rows as Kherad reads
a report in a review, from the article it retrieved (XML or PDF) through the document reader.
``run-own`` assesses the rows with a retrieved report and no judgement yet; ``score-own`` scores
every row with a retrieved report against the file's labels. The rows of the reviews kept unseen
for the synthesis reading are included, and the rows outside them are reported beside. A trial no open route served
is read from a copy the reviewer supplied, ``<pmid>.pdf`` (or .xml) under ``supplied/`` here or
the bench's ``uploads/``, and the score is over all 249 rows; ``missing`` lists what is still to
supply.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
import urllib.request
from pathlib import Path
from statistics import mean
from typing import Any

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "data" / "reference" / "medsr-v1" / "srrob-test"
SOURCE = "https://huggingface.co/datasets/halfmorepiece/MedSR-Bench/resolve/main/SR-RoB-7B-dataset/test.parquet"
#: The trial's text sits between these two in every prompt of the file.
BEFORE, AFTER = "1. **Full text**: ", "**Risk of Bias Domains"
#: The file numbers the five domains; these are the tool's names for them, in that order.
DOMAINS = ("sequence_generation", "allocation_concealment", "blinding_participants_personnel",
           "blinding_outcome_assessment", "incomplete_outcome_data")
LEVELS = ("low", "unclear", "high")
#: Fixed in the plan from the lengths alone: under this many characters a row has too little text to read.
SHORT = 2000
PUBLISHED, MARGIN, DRAWS, SEED = 0.701, 0.05, 10_000, 20261119
#: Reviews kept unseen for the synthesis reading; the rows outside them are reported apart.
UNSEEN = frozenset({76, 79, 92})
#: Reviews the assessor was developed on; the rows outside them are reported apart.
DEVELOPED_ON = frozenset({20, 32, 36, 64, 78, 88})


def text_of(prompt: str) -> str:
    """The trial's text out of one prompt of the file: what stands between the two markers."""
    start = prompt.find(BEFORE)
    end = prompt.find(AFTER, start)
    if start < 0 or end < 0:
        raise ValueError("the prompt does not hold a trial's text where the file's prompts do")
    return prompt[start + len(BEFORE):end].strip()


def extract() -> None:
    import pyarrow.parquet as parquet  # not a dependency of the project: see the module's first lines

    (OUT / "texts").mkdir(parents=True, exist_ok=True)
    source = OUT / "test.parquet"
    if not source.is_file():
        with urllib.request.urlopen(SOURCE, timeout=300) as response:
            source.write_bytes(response.read())
    rows = []
    for number, row in enumerate(parquet.read_table(source).to_pylist()):
        text = text_of(row["prompt"][0]["content"])
        (OUT / "texts" / f"{number:03d}.md").write_text(text, encoding="utf-8")
        rows.append({"row": number, "pmid": row["pmid"], "study": row["study_name"], "characters": len(text),
                     "labels": {DOMAINS[int(key) - 1]: value for key, value in row["gt_domains"].items()}})
    (OUT / "rows.json").write_text(json.dumps({"sha256": hashlib.sha256(source.read_bytes()).hexdigest(), "rows": rows},
                                              indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"{len(rows)} rows, {sum(row['characters'] < SHORT for row in rows)} with under {SHORT} characters of text")


def rows() -> list[dict[str, Any]]:
    return json.loads((OUT / "rows.json").read_text(encoding="utf-8"))["rows"]


def judged_path() -> Path:
    sys.path.insert(0, str(ROOT / "scripts" / "evaluation"))
    from medsr import medsr_rob1 as rob1
    return rob1.current.FOLDER / f"rob1_srrob_test_{rob1.version()}.jsonl"


def run() -> None:
    sys.path.insert(0, str(ROOT / "scripts" / "evaluation"))
    from medsr import medsr_rob1 as rob1
    out = judged_path()
    finished = {row["row"] for row in rob1.current.read(out) if "error" not in row}
    assess = rob1.current.tool()
    for trial in rows():
        if trial["row"] in finished:
            continue
        path = OUT / "texts" / f"{trial['row']:03d}.md"
        row: dict[str, Any] = {"row": trial["row"], "pmid": trial["pmid"], "prompt": rob1.version()}
        try:
            state = {"retrieval": {trial["pmid"]: {"artifact_path": str(path)}}}
            action = type("Action", (), {"input": {"report_id": trial["pmid"], "frameworks": [rob1.FRAMEWORK]}})()
            observation = assess.execute(state, action)
            if not observation.success:
                raise RuntimeError(observation.message)
            assessed = observation.result["assessment"]
            if not assessed.get("items"):
                raise RuntimeError(str(assessed.get("not_assessable") or "no judgement was returned"))
            row["items"] = {item["domain"]: {key: item.get(key) for key in ("judgment", "rationale", "evidence_span")}
                            for item in assessed["items"]}
            row.update(model_version=assessed.get("model_version"), digest=hashlib.sha256(path.read_bytes()).hexdigest())
        except Exception as exc:  # noqa: BLE001  (a row not assessed is a result: it counts as wrong)
            row["error"] = f"{type(exc).__name__}: {exc}"[:300]
        with out.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
        print(f"row {trial['row']:03d}: {'not assessed' if 'error' in row else 'assessed'}", flush=True)
    print("all rows done", flush=True)


def trial_score(labels: dict[str, str | None], said: dict[str, str | None] | None) -> float | None:
    """One row's accuracy as the paper defines it: the mean, over the domains the file labels, of the same level.

    ``said`` is ``None`` for a row that was not assessed, which is wrong in every domain. A row the file
    labels in no domain has no score.
    """
    judged = [domain for domain in DOMAINS if labels.get(domain)]
    if not judged:
        return None
    return mean(float(said is not None and said.get(domain) == labels[domain]) for domain in judged)


def interval(trials: list[dict[str, Any]], key: str, draws: int = DRAWS, seed: int = SEED) -> list[float] | None:
    """The mean of ``trial[key]`` and its 95% interval from resamples of whole reviews, in percent."""
    if not trials:
        return None
    by_review: dict[Any, list[float]] = {}
    for trial in trials:
        by_review.setdefault(trial["review"], []).append(trial[key])
    clusters, rng, means = list(by_review.values()), random.Random(seed), []
    for _ in range(draws):
        means.append(mean(x for cluster in rng.choices(clusters, k=len(clusters)) for x in cluster))
    means.sort()
    return [round(100 * mean(trial[key] for trial in trials), 1), round(100 * means[int(0.025 * draws)], 1),
            round(100 * means[min(draws - 1, int(0.975 * draws))], 1)]


def against_published(low: float, high: float, published: float = PUBLISHED, margin: float = MARGIN) -> str:
    """What an interval says against the published accuracy, by the rule the protocol states (fractions, not percent)."""
    if low > published:
        return "above"
    if high < published:
        return "below"
    if low >= published - margin and high <= published + margin:
        return "at its level"
    return "not distinguishable"


def commonest(labelled: list[dict[str, str | None]]) -> dict[str, str]:
    """Each domain's commonest level over these rows; ``low`` where a domain has no label."""
    found = {}
    for domain in DOMAINS:
        given = [labels[domain] for labels in labelled if labels.get(domain)]
        found[domain] = max(LEVELS, key=given.count) if given else "low"
    return found


def measured(trials: list[dict[str, Any]], draws: int = DRAWS) -> dict[str, Any]:
    """Everything the plan reports for one set of rows."""
    if not trials:
        return {"rows": 0}
    usual = commonest([trial["labels"] for trial in trials])
    for trial in trials:
        trial["low"] = trial_score(trial["labels"], dict.fromkeys(DOMAINS, "low"))
        trial["usual"] = trial_score(trial["labels"], usual)
        trial["over_low"], trial["over_usual"] = trial["accuracy"] - trial["low"], trial["accuracy"] - trial["usual"]
    accuracy = interval(trials, "accuracy", draws)
    return {"rows": len(trials), "reviews": len({trial["review"] for trial in trials}),
            "not_assessed": sum(trial["said"] is None for trial in trials), "accuracy": accuracy,
            "against_published": against_published(accuracy[1] / 100, accuracy[2] / 100),
            "always_low": interval(trials, "low", draws), "over_always_low": interval(trials, "over_low", draws),
            "commonest_level": interval(trials, "usual", draws), "over_commonest_level": interval(trials, "over_usual", draws)}


def said_of(row: dict[str, Any] | None) -> dict[str, str | None] | None:
    if row is None or "error" in row:
        return None
    return {domain: (row["items"].get(domain) or {}).get("judgment") for domain in DOMAINS}


def by_domain(trials: list[dict[str, Any]]) -> dict[str, Any]:
    from medsr import medsr_agreement as agreement
    rank = {level: number for number, level in enumerate(LEVELS)}
    out: dict[str, Any] = {}
    everything: list[tuple[int, int]] = []
    for domain in DOMAINS:
        labelled = [trial for trial in trials if trial["labels"].get(domain)]
        pairs = [(rank[trial["labels"][domain]], rank[trial["said"][domain]]) for trial in labelled
                 if trial["said"] and trial["said"].get(domain) in rank]
        everything += pairs
        out[domain] = {"labelled": len(labelled), "same": sum(bool(trial["said"]) and trial["said"].get(domain) == trial["labels"][domain] for trial in labelled),
                       "low": sum(trial["labels"][domain] == "low" for trial in labelled),
                       "kappa": agreement.weighted_kappa(pairs), "ac2": agreement.gwet_ac2(pairs)}
    out["all"] = {"pairs": len(everything), "kappa": agreement.weighted_kappa(everything), "ac2": agreement.gwet_ac2(everything),
                  "authors_then_kherad": {f"{LEVELS[a]}->{LEVELS[b]}": everything.count((a, b)) for a in range(3) for b in range(3)}}
    return out


def score() -> dict[str, Any]:
    sys.path.insert(0, str(ROOT / "scripts" / "evaluation"))
    from medsr import medsr_rob1 as rob1

    from kherad.domain.grounding import is_grounded
    review_of = {str(trial["pmid"]): number for number in range(1, 101)
                 for trial in rob1.copilot.dataset.read_review(number).get("trials") or []}
    judged = {row["row"]: row for row in rob1.current.read(judged_path())}
    own = {}
    for name in ("heldout", "more"):
        for row in rob1.current.read(rob1.path(name)):
            if "error" not in row:
                own.setdefault(row["pmid"], row)
    trials, quotes, found = [], 0, 0
    for trial in rows():
        if trial["row"] not in judged or trial_score(trial["labels"], None) is None:
            continue
        said = said_of(judged[trial["row"]])
        text = (OUT / "texts" / f"{trial['row']:03d}.md").read_text(encoding="utf-8")
        for domain in DOMAINS if said else ():
            quote = (judged[trial["row"]]["items"].get(domain) or {}).get("evidence_span")
            quotes, found = quotes + bool(quote), found + bool(quote and is_grounded(quote, text))
        seen = own.get(trial["pmid"])
        own_said = {domain: rob1.copilot.SAID.get(str((seen["items"].get(domain) or {}).get("judgment"))) for domain in DOMAINS} if seen else None
        trials.append({**trial, "review": review_of.get(trial["pmid"], f"pmid {trial['pmid']}"), "said": said,
                       "accuracy": trial_score(trial["labels"], said), "seen_before": seen is not None,
                       "own_text": trial_score(trial["labels"], own_said) if seen else None})
    paired = [{**trial, "difference": trial["accuracy"] - trial["own_text"]} for trial in trials if trial["seen_before"]]
    return {"published": PUBLISHED, "rows_in_the_file": len(rows()), "rows_judged": len(judged),
            "all": measured(trials), "with_text": measured([t for t in trials if t["characters"] >= SHORT]),
            "with_little_text": measured([t for t in trials if t["characters"] < SHORT]),
            "not_scored_before": measured([t for t in trials if not t["seen_before"]]),
            "scored_before": {"rows": len(paired), "the_files_text": interval(paired, "accuracy"),
                              "kherads_own_text": interval(paired, "own_text"), "difference": interval(paired, "difference")},
            "by_domain": by_domain(trials), "quotes": {"given": quotes, "in_the_text": found}}


def retrieved() -> dict[str, tuple[int, Path]]:
    """Each trial's retrieved report (never its converted copy) and the review it was retrieved for."""
    sys.path.insert(0, str(ROOT / "scripts" / "evaluation"))
    from medsr import medsr_rob1 as rob1
    found: dict[str, tuple[int, Path]] = {}
    for folder in sorted((path for path in rob1.earlier.FETCHED.iterdir() if path.is_dir()), key=lambda path: int(path.name)):
        for item in sorted(folder.iterdir()):
            if item.suffix != ".md":
                found.setdefault(item.stem, (int(folder.name), item))
    return found


def supplied(folders: tuple[Path, ...] | None = None) -> dict[str, Path]:
    """The copies the reviewer supplied, by trial: a file named for the PubMed identifier."""
    found: dict[str, Path] = {}
    for folder in folders or (OUT / "supplied", OUT.parent / "uploads"):
        for item in sorted(folder.iterdir()) if folder.is_dir() else ():
            if item.is_file() and item.stem.isdigit() and item.suffix.lower() in (".pdf", ".xml"):
                found.setdefault(item.stem, item)
    return found


def review_of() -> dict[str, int]:
    from medsr import medsr_rob1 as rob1
    return {str(trial["pmid"]): number for number in range(100, 0, -1)
            for trial in rob1.copilot.dataset.read_review(number).get("trials") or []}


def reports() -> dict[str, tuple[int, Path, str]]:
    """Each trial's report, its review and where it came from: retrieved where a route served it, else supplied."""
    found = {pmid: (review, path, "retrieved") for pmid, (review, path) in retrieved().items()}
    reviews = review_of()
    for pmid, path in supplied().items():
        if pmid not in found and pmid in reviews:
            found[pmid] = (reviews[pmid], path, "supplied")
    return found


def missing() -> list[str]:
    have = reports()
    return sorted({trial["pmid"] for trial in rows() if trial["pmid"] not in have})


def own_path() -> Path:
    from medsr import medsr_rob1 as rob1
    return rob1.current.FOLDER / f"rob1_srrob_own_{rob1.version()}.jsonl"


def own_judgements() -> dict[str, dict[str, Any]]:
    """The judgement made from each trial's retrieved report, whichever run made it."""
    from medsr import medsr_rob1 as rob1
    made: dict[str, dict[str, Any]] = {}
    for path in (rob1.path("heldout"), rob1.path("more"), rob1.path("scored"), own_path()):
        for row in rob1.current.read(path) if path.is_file() else ():
            if "error" not in row:
                made.setdefault(str(row["pmid"]), row)
    return made


def to_assess(pmids: list[str], reports: dict[str, tuple[Any, ...]], made: set[str]) -> list[tuple[str, int, Path]]:
    """The trials with a report and no judgement, each once."""
    return [(pmid, *reports[pmid][:2]) for pmid in dict.fromkeys(pmids) if pmid in reports and pmid not in made]


def run_own() -> None:
    from medsr import medsr_rob1 as rob1
    assess = rob1.current.tool()
    for pmid, review, path in to_assess([trial["pmid"] for trial in rows()], reports(), set(own_judgements())):
        row: dict[str, Any] = {"review": review, "pmid": pmid, "prompt": rob1.version()}
        try:
            state = {"retrieval": {pmid: {"artifact_path": str(path)}}}
            action = type("Action", (), {"input": {"report_id": pmid, "frameworks": [rob1.FRAMEWORK]}})()
            observation = assess.execute(state, action)
            if not observation.success:
                raise RuntimeError(observation.message)
            assessed = observation.result["assessment"]
            if not assessed.get("items"):
                raise RuntimeError(str(assessed.get("not_assessable") or "no judgement was returned"))
            row["items"] = {item["domain"]: {key: item.get(key) for key in ("judgment", "rationale", "evidence_span")}
                            for item in assessed["items"]}
            row.update(model_version=assessed.get("model_version"), digest=hashlib.sha256(path.read_bytes()).hexdigest())
        except Exception as exc:  # noqa: BLE001  (a trial not assessed is a result)
            row["error"] = f"{type(exc).__name__}: {exc}"[:300]
        with own_path().open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
        print(f"{pmid}: {'not assessed' if 'error' in row else 'assessed'}", flush=True)
    print("all trials done", flush=True)


def combined(trials: list[dict[str, Any]], file_text: dict[int, dict[str, Any]],
             from_report: tuple[str, ...] = ("retrieved",)) -> list[dict[str, Any]]:
    """Every row with one judgement: from its report where its source is in ``from_report``, else from the file's text."""
    rows = []
    for trial in trials:
        said = trial["said"] if trial["source"] in from_report else said_of(file_text.get(trial["row"]))
        rows.append({**trial, "said": said, "accuracy": trial_score(trial["labels"], said)})
    return rows


def mixed(trials: list[dict[str, Any]], file_text: dict[int, dict[str, Any]], name: str,
          from_report: tuple[str, ...] = ("retrieved",)) -> dict[str, Any]:
    """All rows, each judged from its report where there is one of these sources and from the file's text otherwise."""
    rows = combined(trials, file_text, from_report)
    without = [row for row in rows if row["source"] not in from_report]
    return {"the_files_text_read_by": name, **measured(rows), "rows_from_the_files_text": measured(without), "by_domain": by_domain(rows)}


def own_trials() -> tuple[list[dict[str, Any]], dict[int, dict[str, Any]]]:
    """Every labelled row with the judgement made from its report, and the judgements made from the file's text."""
    from medsr import medsr_rob1 as rob1
    have, made, reviews = reports(), own_judgements(), review_of()
    file_text = {row["row"]: row for row in rob1.current.read(judged_path())}
    trials = []
    for trial in rows():
        if trial_score(trial["labels"], None) is None:
            continue
        review, _, source = have.get(trial["pmid"], (reviews.get(trial["pmid"], f"pmid {trial['pmid']}"), None, "none"))
        said = said_of(made.get(trial["pmid"])) if source != "none" else None   # no report, no judgement: wrong in every domain
        with_file = trial_score(trial["labels"], said_of(file_text.get(trial["row"])))
        accuracy = trial_score(trial["labels"], said)
        trials.append({**trial, "review": review, "said": said, "source": source, "accuracy": accuracy,
                       "file_text": with_file, "over_file_text": accuracy - with_file})
    return trials, file_text


def score_own(two_step: Path | None = None) -> dict[str, Any]:
    from medsr import medsr_rob1 as rob1
    trials, file_text = own_trials()
    read = [t for t in trials if t["source"] != "none"]
    was_retrieved = [t for t in trials if t["source"] == "retrieved"]

    def with_file_text(part: list[dict[str, Any]]) -> dict[str, Any]:
        return {**measured(part), "the_files_text": interval(part, "file_text"), "over_the_files_text": interval(part, "over_file_text")} if part else {"rows": 0}
    return {"published": PUBLISHED, "rows_in_the_file": len(rows()), "rows_with_no_report": len(trials) - len(read),
            "all": with_file_text(trials), "with_a_report": with_file_text(read), "retrieved": with_file_text(was_retrieved),
            "supplied": with_file_text([t for t in trials if t["source"] == "supplied"]),
            "outside_the_reviews_kept_unseen": measured([t for t in was_retrieved if t["review"] not in UNSEEN]),
            "outside_the_reviews_developed_on": measured([t for t in read if t["review"] not in DEVELOPED_ON]),
            "by_domain": by_domain(read), "mixed": mixed(trials, file_text, "one step"),
            "article_or_the_files_text": mixed(trials, file_text, "one step", ("retrieved", "supplied")),
            **({"mixed_two_step": mixed(trials, {row["row"]: row for row in rob1.current.read(two_step)}, two_step.stem)}
               if two_step and two_step.is_file() else {})}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("command", choices=("extract", "run", "score", "run-own", "score-own", "missing"))
    args = parser.parse_args()
    if args.command == "extract":
        extract()
    elif args.command == "run":
        run()
    elif args.command == "run-own":
        run_own()
    elif args.command == "missing":
        print("\n".join(missing()))
    elif args.command == "score-own":
        from medsr import medsr_rob1 as rob1
        print(json.dumps(score_own(rob1.current.FOLDER / "rob1_srrob_test_two-step-v3.jsonl"), indent=1))
    else:
        print(json.dumps(score(), indent=1))


if __name__ == "__main__":
    main()
