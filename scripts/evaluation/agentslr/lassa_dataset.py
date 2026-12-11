"""Fetch the AgentSLR Lassa labels and draw the records one evaluation runs on.

    PYTHONPATH=src .venv/bin/python scripts/evaluation/agentslr/lassa_dataset.py fetch
    PYTHONPATH=src .venv/bin/python scripts/evaluation/agentslr/lassa_dataset.py draw pilot|small|full|rest|supplied
    PYTHONPATH=src .venv/bin/python scripts/evaluation/agentslr/lassa_dataset.py check-supplied

``fetch`` keeps the dataset's Lassa split (OxRML/AgentSLR, CC BY 4.0) under
data/reference/lassa-v1/: 667 records with the labels of the Pathogen
Epidemiology Review Group (PERG), and the extraction rows that belong to them.
Only 49 of the 193 Lassa articles PERG extracted from are in this open-access
split, so rows for the other 144 are dropped: nothing here could score them.

``draw`` picks records from three strata, by what PERG did with them. Every
stratum is weighted back to the split, so a small sample still estimates the
whole of it. A smaller sample is nested inside a larger one, under one seed.
The labels stay in the sample file and never reach the review.

``check-supplied`` reads the PDFs a person downloaded into
data/reference/lassa-v1/supplied/, for the papers no open route serves (Europe
PMC's free-to-read copies sit behind a browser check that a program must not get
past). Each is named by its record key, the DOI in lower case with every other
character an underscore, and each is read the way retrieval reads a copy: is it
a readable full text, and is it the record's own paper.
"""
from __future__ import annotations

import argparse
import json
import random
import re
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "data" / "reference" / "lassa-v1"
ROWS_URL = "https://datasets-server.huggingface.co/rows"
DATASET = "OxRML/AgentSLR"
SPLIT = "lassa"
SCREENING = "Harvest Metadata and Screening"
EXTRACTIONS = {"parameter": "Parameter Extraction - Lassa",
               "model": "Transmission Model Extraction - Lassa",
               "outbreak": "Outbreak Extraction - Lassa"}
SUPPLIED = OUT / "supplied"
PAGE = 100
SEED = 20261105

FULLTEXT_INCLUDED = "S1_fulltext_included"
ABSTRACT_ONLY = "S2_abstract_included_only"
EXCLUDED = "S3_abstract_excluded"
#: How many to draw from each stratum; None takes all of it.
SIZES: dict[str, dict[str, int | None]] = {
    "pilot": {FULLTEXT_INCLUDED: 5, ABSTRACT_ONLY: 5, EXCLUDED: 10},
    "small": {FULLTEXT_INCLUDED: None, ABSTRACT_ONLY: None, EXCLUDED: 100},
    "full": {FULLTEXT_INCLUDED: None, ABSTRACT_ONLY: None, EXCLUDED: None},
}
#: What ``full`` holds and ``small`` does not: screened on its own, it completes the 667.
REST = "rest"
#: The reports PERG sent on to full text that a person supplied a copy of: read on their own, beside a run
#: that could not retrieve them (the protocol's Samples).
WITH_COPY = "supplied"
#: The same, for copies supplied after ``supplied`` was drawn and read: only the records it does not hold
#: (the protocol's Samples).
WITH_LATER_COPY = "supplied-later"
#: The records of ``small`` PERG excluded at abstract that a person supplied a copy of: a ``direct`` run reads
#: every record's full text, so it seeks these too (the Nipah protocol).
WITH_COPY_OF_EXCLUDED = "supplied-excluded"
#: The records outside ``small`` that a screening run of every record sent on at abstract and no run has read at
#: full text: what the two-stage score needs, read in a ``direct`` run (the protocols' Samples).
FORWARDED = "forwarded"
#: The records the votes after the round of argument send on, that the first-round votes stopped and no run read.
FORWARDED_ARGUED = "forwarded-argued"
SAMPLES = (*SIZES, REST, WITH_COPY, WITH_LATER_COPY, WITH_COPY_OF_EXCLUDED, FORWARDED, FORWARDED_ARGUED)


def normalise_doi(value: Any) -> str:
    """A DOI as a key: lower case, no resolver in front."""
    text = str(value or "").strip().lower()
    return re.sub(r"^(https?://(dx\.)?doi\.org/|doi:)", "", text)


#: What ``normalise_doi`` gives for a record the AgentSLR table lists with no DOI.
NO_DOI = ""


def covidence_key(value: Any) -> str:
    """One form for an article's Covidence id: the screening table writes '#18', the extraction tables 18."""
    return str(value or "").strip().lstrip("#").split(".")[0]


def stratum(record: dict[str, Any]) -> str:
    """Which stratum PERG's decisions put a record in."""
    if record["perg_fulltext_result"] == "INCLUDE":
        return FULLTEXT_INCLUDED
    return ABSTRACT_ONLY if record["perg_abstract_result"] == "INCLUDE" else EXCLUDED


def draw(records: list[dict[str, Any]], sizes: dict[str, int | None],
         seed: int = SEED) -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]]]:
    """The sample in a seeded order, and each stratum's population, size and weight.

    Each stratum is shuffled once and cut, so a smaller sample is the first part
    of a larger one, and the same split always gives the same sample.
    """
    rng = random.Random(seed)
    chosen: list[dict[str, Any]] = []
    design: dict[str, dict[str, Any]] = {}
    for name, size in sizes.items():
        pool = sorted((r for r in records if stratum(r) == name), key=lambda r: normalise_doi(r["doi"]))
        rng.shuffle(pool)
        picked = pool if size is None else pool[:size]
        design[name] = {"population": len(pool), "sampled": len(picked),
                        "weight": round(len(pool) / len(picked), 4) if picked else None}
        chosen += [{**record, "stratum": name} for record in picked]
    rng.shuffle(chosen)
    return chosen, design


def rest_of(records: list[dict[str, Any]], seed: int = SEED) -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]]]:
    """The records ``full`` adds to ``small``, in ``full``'s order, each counting for itself."""
    seen = {normalise_doi(record["doi"]) for record in draw(records, SIZES["small"], seed)[0]}
    rest = [record for record in draw(records, SIZES["full"], seed)[0] if normalise_doi(record["doi"]) not in seen]
    design = {}
    for name in SIZES["full"]:
        count = sum(1 for record in rest if record["stratum"] == name)
        design[name] = {"population": count, "sampled": count, "weight": 1.0 if count else None}
    return rest, design


def with_copy_of(records: list[dict[str, Any]], seed: int = SEED, after: set[str] | None = None,
                 excluded: bool = False) -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]]]:
    """The records of ``small`` that PERG included at abstract and that ``supplied/`` holds a copy of, each for itself.

    ``after`` names the records an earlier sample of supplied copies already holds, which are left out.
    With ``excluded`` it is the records PERG excluded at abstract instead.
    """
    strata = (EXCLUDED,) if excluded else (FULLTEXT_INCLUDED, ABSTRACT_ONLY)
    held = [record for record in draw(records, SIZES["small"], seed)[0]
            if record["stratum"] in strata and (SUPPLIED / f"{supplied_name(record['doi'])}.pdf").is_file()
            and normalise_doi(record["doi"]) not in (after or set())]
    design = {}
    for name in strata:
        count = sum(1 for record in held if record["stratum"] == name)
        design[name] = {"population": count, "sampled": count, "weight": 1.0 if count else None}
    return held, design


def forwarded_of(records: list[dict[str, Any]], sent_on: set[str], read: set[str],
                 seed: int = SEED) -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]]]:
    """The records outside ``small`` whose DOI is in ``sent_on`` and not in ``read``, each counting for itself."""
    small = {normalise_doi(record["doi"]) for record in draw(records, SIZES["small"], seed)[0]}
    picked = [record for record in draw(records, SIZES["full"], seed)[0]
              if (doi := normalise_doi(record["doi"])) not in small and doi in sent_on and doi not in read]
    design = {}
    for name in SIZES["full"]:
        count = sum(1 for record in picked if record["stratum"] == name)
        design[name] = {"population": count, "sampled": count, "weight": 1.0 if count else None}
    return picked, design


def to_ris(records: list[dict[str, Any]]) -> str:
    """The records as the export a reviewer would import, and nothing PERG said about them."""
    def line(tag: str, value: Any) -> str:
        return f"{tag}  - {' '.join(str(value).split())}"
    blocks = []
    for record in records:
        lines = [line("TY", "JOUR"), line("TI", record["title"])]
        lines += [line("AU", name) for name in re.split(r"[;|]", str(record.get("authors") or "")) if name.strip()]
        for tag, key in (("JO", "journal"), ("PY", "year"), ("DO", "doi"), ("AB", "abstract")):
            value = record.get(key)
            if value not in (None, ""):
                lines.append(line(tag, int(value) if key == "year" else value))
        blocks.append("\n".join([*lines, "ER  - "]))
    return "\n\n".join(blocks) + "\n"


def _rows(config: str) -> list[dict[str, Any]]:
    """Every row of one configuration's Lassa split, a page at a time."""
    rows: list[dict[str, Any]] = []
    while True:
        query = urllib.parse.urlencode({"dataset": DATASET, "config": config, "split": SPLIT,
                                        "offset": len(rows), "length": PAGE})
        with urllib.request.urlopen(f"{ROWS_URL}?{query}", timeout=60) as response:
            page = json.load(response)
        rows += [entry["row"] for entry in page["rows"]]
        if len(rows) >= page["num_rows_total"] or not page["rows"]:
            return rows
        time.sleep(0.2)


def fetch() -> None:
    records = _rows(SCREENING)
    keep = ("article_id", "doi", "pmid", "pmcid", "title", "authors", "journal", "year", "abstract", "query",
            "covidence_id", "perg_abstract_result", "perg_fulltext_result", "download_source")
    records = [{key: record.get(key) for key in keep} for record in records]
    articles = {covidence_key(record["covidence_id"]): normalise_doi(record["doi"]) for record in records}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "corpus.json").write_text(json.dumps(records, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    extraction: dict[str, list[dict[str, Any]]] = {}
    for name, config in EXTRACTIONS.items():
        rows = _rows(config)
        extraction[name] = [{**row, "doi": articles[covidence_key(row["covidence_id"])]} for row in rows
                            if covidence_key(row["covidence_id"]) in articles]
        print(f"{name}: {len(extraction[name])} of {len(rows)} rows are on articles in this split")
    (OUT / "extraction_labels.json").write_text(json.dumps(extraction, indent=1, ensure_ascii=False) + "\n",
                                                encoding="utf-8")
    print(f"{len(records)} records: {OUT / 'corpus.json'}")


def draw_sample(name: str, screened: tuple[str, ...] = (), read: tuple[str, ...] = ()) -> dict[str, Any]:
    corpus = OUT / "corpus.json"
    if not corpus.is_file():
        sys.exit(f"no {corpus}; run this script's fetch first")
    records = json.loads(corpus.read_text(encoding="utf-8"))
    if name == WITH_COPY:
        chosen, design = with_copy_of(records)
    elif name == WITH_COPY_OF_EXCLUDED:
        chosen, design = with_copy_of(records, excluded=True)
    elif name == WITH_LATER_COPY:
        earlier = json.loads((OUT / f"sample-{WITH_COPY}.json").read_text(encoding="utf-8"))["records"]
        chosen, design = with_copy_of(records, after={normalise_doi(record["doi"]) for record in earlier})
    elif name in (FORWARDED, FORWARDED_ARGUED):
        if not screened or not read:
            sys.exit(f"{name} needs --screened RUN and --read RUN [RUN ...]")
        sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
        from agentslr import lassa_score as scorer  # it imports this module; only this sample needs it
        sends_on = scorer.agents_forward
        if name == FORWARDED_ARGUED:
            from agentslr import selection_ablation as rules  # the rule that counts the votes after the argument
            argued = rules.forward_rule("deliberated")
            sends_on = lambda entry: argued(entry) if rules._assessed(entry) else scorer.agents_forward(entry)  # noqa: E731
        sent_on = {doi for run in screened
                   for doi, entry in scorer.by_doi(scorer.state_of(run), "screening").items() if sends_on(entry)}
        seen = {doi for run in read for doi in scorer.by_doi(scorer.state_of(run), "fulltext_eligibility")}
        chosen, design = forwarded_of(records, sent_on, seen)
    else:
        chosen, design = rest_of(records) if name == REST else draw(records, SIZES[name])
    sample = {"sample": name, "seed": SEED, "design": design, "records": chosen}
    (OUT / f"sample-{name}.json").write_text(json.dumps(sample, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    return sample


def supplied_name(doi: Any) -> str:
    """The file stem a supplied copy is found under: the review's record key, as its artifacts are named."""
    return re.sub(r"[^A-Za-z0-9._-]", "_", normalise_doi(doi))


def check_supplied() -> None:
    """Say of every supplied PDF whether it is a readable copy of its record's paper."""
    from kherad.agents.fulltext.inspection import examine
    corpus = OUT / "corpus.json"
    if not corpus.is_file():
        sys.exit(f"no {corpus}; run this script's fetch first")
    records = {supplied_name(record["doi"]): record for record in json.loads(corpus.read_text(encoding="utf-8"))}
    files = sorted(SUPPLIED.glob("*.pdf")) if SUPPLIED.is_dir() else []
    good = 0
    for path in files:
        record = records.get(path.stem)
        if record is None:
            print(f"{path.name}: names no record in the split; check the file name")
            continue
        outcome, reason, _, _, match = examine(path.read_bytes(), "application/pdf", record)
        status = (match or {}).get("status")
        if outcome == "obtained" and status == "confirmed":
            good += 1
            continue
        print(f"{path.name}: {outcome}, {reason}")
    wanted = SUPPLIED / "to_download.csv"
    missing = []
    if wanted.is_file():
        import csv
        with wanted.open(encoding="utf-8") as handle:
            missing = [row["filename"] for row in csv.DictReader(handle) if not (SUPPLIED / row["filename"]).is_file()]
    print(f"{len(files)} supplied, {good} confirmed as their record's paper, {len(missing)} still to download")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("fetch", help="download the Lassa split and its labels")
    picked = commands.add_parser("draw", help="draw the records one evaluation runs on")
    picked.add_argument("sample", choices=sorted(SAMPLES))
    picked.add_argument("--screened", nargs="+", default=(), help="forwarded: the runs that screened every record")
    picked.add_argument("--read", nargs="+", default=(), help="forwarded: the runs whose full-text readings stand")
    commands.add_parser("check-supplied", help="check the PDFs downloaded by hand into supplied/")
    args = parser.parse_args()
    if args.command == "fetch":
        fetch()
        return
    if args.command == "check-supplied":
        check_supplied()
        return
    sample = draw_sample(args.sample, tuple(args.screened), tuple(args.read))
    print(f"{len(sample['records'])} records")
    for name, row in sample["design"].items():
        print(f"  {name:28} {row['sampled']:>3} of {row['population']:>3}  (weight {row['weight']})")


if __name__ == "__main__":
    main()
