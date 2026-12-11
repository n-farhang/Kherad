"""Fetch MedSR-Bench, draw the reviews, and build each review's frozen candidate pool.

    PYTHONPATH=src .venv/bin/python scripts/evaluation/medsr/medsr_dataset.py fetch
    PYTHONPATH=src .venv/bin/python scripts/evaluation/medsr/medsr_dataset.py draw
    PYTHONPATH=src .venv/bin/python scripts/evaluation/medsr/medsr_dataset.py redraw
    PYTHONPATH=src .venv/bin/python scripts/evaluation/medsr/medsr_dataset.py rank
    PYTHONPATH=src .venv/bin/python scripts/evaluation/medsr/medsr_dataset.py pool REVIEW

``fetch`` keeps the 100 review files (halfmorepiece/MedSR-Bench, Apache-2.0) under
data/reference/medsr-v1/bench/. ``draw`` picks five reviews and a smoke review
under one seed, by OpenAlex's open-access flag; ``redraw`` replaced that draw, in
the same order, by what the backend's own retriever obtains, and stopped with
two; ``rank`` takes the five with the most retrieved trials the bench judged for
risk of bias, the draw scored. ``pool`` writes the review's PubMed query once, from its PICOS,
and keeps what came back: the included trials and a random sample of the other
records, weighted back to what was retrieved. The MEDLINE export is what the
review imports. It holds nothing the bench says about a record: which trials are
included stays in pool.json.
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
OUT = ROOT / "data" / "reference" / "medsr-v1"
BENCH = OUT / "bench"
QUERY_PROMPT = Path(__file__).resolve().parent / "medsr_query.prompt.yaml"
FILE_URL = "https://huggingface.co/datasets/halfmorepiece/MedSR-Bench/resolve/main/MedSR-Bench-json/{}.json"
OPENALEX = "https://api.openalex.org/works"
ESEARCH = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi"
EFETCH = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi"
REVIEWS = 100
SEED = 20261107
SAMPLED_REVIEWS = 5
MIN_TRIALS, MAX_TRIALS, MIN_GROUPS = 5, 15, 3
#: What a review's search may return, and how many records a review screens.
SEARCH_CAP, POOL_SIZE = 5000, 200
QUERY_MODEL_TOKENS = 16000
INCLUDED, OTHER = "included", "retrieved_other"
_DETAILS = ". Details:"


def read_review(number: int) -> dict[str, Any]:
    return json.loads((BENCH / f"{number}.json").read_text(encoding="utf-8"))


def short(text: Any) -> str:
    """A bench label's name: what stands before its ``. Details:``."""
    return str(text or "").split(_DETAILS)[0].strip()


def details(text: Any) -> str:
    return str(text or "").split(_DETAILS, 1)[1].strip() if _DETAILS in str(text or "") else ""


def labelled_groups(review: dict[str, Any]) -> list[dict[str, Any]]:
    """The analysis groups with a conclusion: those of at least two trials."""
    return [group for group in review["study group"] if group.get("gt conclusion")]


def included_pmids(review: dict[str, Any]) -> list[str]:
    return [str(trial["pmid"]) for trial in review["trials"]]


def group_rows(review: dict[str, Any], group: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """Each trial's row for a bench group, by PMID: the numbers its label stands on."""
    pmid_of = {trial.get("study name"): str(trial["pmid"]) for trial in review["trials"]}
    rows = {}
    for name in (part.strip() for part in str(group.get("data_studies") or "").split(",") if part.strip()):
        same = [row for row in review.get(name) or [] if isinstance(row, dict) and row.get("group num") == group["group num"]]
        exact = [row for row in same if short(row.get("Subgroup")) == short(group.get("Subgroup"))]
        if (exact or same) and name in pmid_of:
            rows[pmid_of[name]] = (exact or same)[0]
    return rows


def reachable_groups(review: dict[str, Any], retrieved: set[str]) -> int:
    """How many labelled groups have every trial their label stands on retrieved."""
    return sum(bool(rows) and set(rows) <= retrieved
               for rows in (group_rows(review, group) for group in labelled_groups(review)))


def mostly_reachable(reachable: int, labelled: int) -> bool:
    """The redraw's rule: at least three labelled groups reachable, and more than half of them."""
    return reachable >= MIN_GROUPS and 2 * reachable > labelled


def is_eligible(review: dict[str, Any]) -> bool:
    return MIN_TRIALS <= len(review["trials"]) <= MAX_TRIALS and len(labelled_groups(review)) >= MIN_GROUPS


def draw_reviews(eligible: list[int], open_share: Any, seed: int = SEED) -> dict[str, Any]:
    """Five reviews and a smoke review, the first in a seeded order whose trials are mostly open.

    ``open_share`` is asked only about a review the order has reached, so a
    change to a later review's open-access status cannot change an earlier draw.
    """
    order = sorted(eligible)
    random.Random(seed).shuffle(order)
    chosen: list[int] = []
    checked: dict[int, float] = {}
    for number in order:
        if len(chosen) == SAMPLED_REVIEWS + 1:
            break
        checked[number] = open_share(number)
        if checked[number] > 0.5:
            chosen.append(number)
    if len(chosen) <= SAMPLED_REVIEWS:
        sys.exit(f"only {len(chosen)} eligible reviews are mostly open access")
    return {"seed": seed, "eligible_by_size": len(order), "open_share": checked,
            "sample": chosen[:SAMPLED_REVIEWS], "smoke": chosen[SAMPLED_REVIEWS]}


def redraw_reviews(eligible: list[int], reachable: Any, seed: int = SEED) -> dict[str, Any]:
    """The first five reviews, in the seeded order, whose labelled groups are mostly reachable.

    ``reachable(number)`` gives ``(reachable, labelled)`` and is asked only about a
    review the order has reached, as in ``draw_reviews``.
    """
    order = sorted(eligible)
    random.Random(seed).shuffle(order)
    chosen: list[int] = []
    checked: dict[int, list[int]] = {}
    for number in order:
        if len(chosen) == SAMPLED_REVIEWS:
            break
        checked[number] = list(reachable(number))
        if mostly_reachable(*checked[number]):
            chosen.append(number)
    if len(chosen) < SAMPLED_REVIEWS:
        sys.exit(f"only {len(chosen)} eligible reviews have most of their groups reachable")
    return {"seed": seed, "eligible_by_size": len(order), "reachable_of_labelled": checked, "sample": chosen}


def with_date_limit(query: str, date: str) -> str:
    """The query limited to records published by the review's date."""
    return f'({query}) AND ("1800/01/01"[dp] : "{date}"[dp])'


def medline_blocks(text: str) -> dict[str, str]:
    """A MEDLINE export's records by PMID: each block starts at its ``PMID-`` line."""
    blocks: dict[str, str] = {}
    for block in re.split(r"\n\s*\n(?=PMID-)", text.strip()):
        found = re.match(r"\s*PMID-\s*(\d+)", block)
        if found:
            blocks[found.group(1)] = block.strip()
    return blocks


def published_year(block: str) -> int | None:
    found = re.search(r"^DP\s*-\s*(\d{4})", block, re.M)
    return int(found.group(1)) if found else None


def build_pool(retrieved: list[str], total: int, included: list[str], seed: int) -> dict[str, Any]:
    """Every included trial, and a random sample of the rest up to the pool's size.

    The included trials the search missed are in the pool too, marked, so the
    screening is scored on all of them. What the search found is scored apart.
    """
    wanted = set(included)
    others = sorted(pmid for pmid in retrieved if pmid not in wanted)
    room = max(0, POOL_SIZE - len(wanted))
    rng = random.Random(seed)
    picked = rng.sample(others, min(room, len(others)))
    found = set(retrieved)
    records = [{"pmid": pmid, "stratum": INCLUDED, "retrieved": pmid in found} for pmid in sorted(wanted)]
    records += [{"pmid": pmid, "stratum": OTHER, "retrieved": True} for pmid in picked]
    rng.shuffle(records)
    design = {INCLUDED: {"population": len(wanted), "sampled": len(wanted), "weight": 1.0},
              OTHER: {"population": len(others), "sampled": len(picked),
                      "weight": round(len(others) / len(picked), 4) if picked else None}}
    return {"retrieved_total": total, "retrieved_kept": len(retrieved), "capped": total > len(retrieved),
            "included_retrieved": len(wanted & found), "included": len(wanted), "design": design, "records": records}


def _open(url: str, *, data: dict[str, Any] | None = None, attempts: int = 4) -> bytes:
    body = urllib.parse.urlencode(data).encode() if data else None
    for attempt in range(attempts):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, data=body), timeout=120) as response:
                return response.read()
        except OSError:
            if attempt == attempts - 1:
                raise
            time.sleep(2 ** attempt)
    raise AssertionError("unreachable")


def fetch() -> None:
    BENCH.mkdir(parents=True, exist_ok=True)
    for number in range(1, REVIEWS + 1):
        (BENCH / f"{number}.json").write_bytes(_open(FILE_URL.format(number)))
    print(f"{REVIEWS} reviews: {BENCH}")


def rank_reviews(eligible: list[int], measure: Any, seed: int = SEED) -> dict[str, Any]:
    """The five reviews with the most retrieved trials the bench judged for risk of bias.

    ``measure(number)`` gives ``(trials, rows)``: the review's retrieved trials with
    a bench risk-of-bias judgement, and the bench rows of its retrieved trials. Ties
    on trials go to more rows, then to the earlier review in the seeded order. Every
    eligible review is measured, since a ranking cannot stop early.
    """
    order = sorted(eligible)
    random.Random(seed).shuffle(order)
    measured = {number: list(measure(number)) for number in order}
    ranked = sorted(order, key=lambda number: (-measured[number][0], -measured[number][1], order.index(number)))
    sample = [number for number in ranked if measured[number][0]][:SAMPLED_REVIEWS]
    if len(sample) < SAMPLED_REVIEWS:
        sys.exit(f"only {len(sample)} eligible reviews have a retrieved trial with a risk-of-bias judgement")
    return {"seed": seed, "eligible_by_size": len(order), "trials_and_rows": measured, "sample": sample}


def judged_trials(review: dict[str, Any]) -> set[str]:
    """The PMIDs of the trials the bench gives a risk-of-bias judgement for."""
    return {str(trial["pmid"]) for trial in review["trials"]
            if any(isinstance(row, dict) and row.get("RoB") for row in review.get(trial.get("study name")) or [])}


def retrieved_rows(review: dict[str, Any], retrieved: set[str]) -> int:
    """How many bench rows, one trial in one group, belong to a retrieved trial."""
    return sum(pmid in retrieved for group in review["study group"] for pmid in group_rows(review, group))


def _open_share(number: int) -> float:
    """The share of a review's included trials OpenAlex knows an open copy of."""
    pmids = included_pmids(read_review(number))
    query = urllib.parse.urlencode({"filter": "pmid:" + "|".join(pmids), "per-page": 50, "select": "open_access"})
    results = json.loads(_open(f"{OPENALEX}?{query}"))["results"]
    time.sleep(0.2)
    return sum(1 for item in results if item["open_access"].get("is_oa")) / len(pmids)


def fetchability(number: int) -> dict[str, Any]:
    """What the backend's retriever obtains for each included trial, from its PubMed record. Kept once."""
    path = OUT / "fetchability" / f"{number}.json"
    if path.is_file():
        return json.loads(path.read_text(encoding="utf-8"))
    from dataclasses import asdict

    from kherad.agents.fulltext.retrieval import FullTextRetriever
    from kherad.agents.search.importers import parse_medline
    from kherad.domain.contracts import Action
    pmids = included_pmids(read_review(number))
    records = {record.pmid: record for record in parse_medline("\n\n".join(fetch_medline(pmids).values()), "pubmed")}
    tool = FullTextRetriever(None, OUT / "fetchability" / str(number))
    found: dict[str, Any] = {}
    for pmid in pmids:
        if pmid not in records:
            found[pmid] = {"available": False, "reason": "not in PubMed"}
            continue
        entry = tool.execute({"prisma": {}}, Action("retrieve_full_text", "fulltext_retriever", {
            "record_key": pmid, "record": asdict(records[pmid])})).result["state_update"]["retrieval"][pmid]
        found[pmid] = {"available": bool(entry["available"]), "source": entry.get("source"),
                       "reason": entry.get("failure_reason")}
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(found, indent=1) + "\n", encoding="utf-8")
    return found


def _reachable(number: int) -> tuple[int, int]:
    review = read_review(number)
    found = fetchability(number)
    retrieved = {pmid for pmid, entry in found.items() if entry["available"]}
    reached = reachable_groups(review, retrieved)
    print(f"review {number}: {len(retrieved)} of {len(found)} trials retrieved, "
          f"{reached} of {len(labelled_groups(review))} labelled groups reachable", flush=True)
    return reached, len(labelled_groups(review))


def redraw() -> dict[str, Any]:
    from kherad.infrastructure.config.settings import provide
    from kherad.infrastructure.env import load_env
    load_env(ROOT / ".env")
    provide("KHERAD_FULLTEXT_NETWORK", "1")
    eligible = [number for number in range(1, REVIEWS + 1) if is_eligible(read_review(number))]
    drawn = redraw_reviews(eligible, _reachable)
    (OUT / "redraw.json").write_text(json.dumps(drawn, indent=1) + "\n", encoding="utf-8")
    return drawn


def _trials_and_rows(number: int) -> tuple[int, int]:
    review = read_review(number)
    retrieved = {pmid for pmid, entry in fetchability(number).items() if entry["available"]}
    return len(retrieved & judged_trials(review)), retrieved_rows(review, retrieved)


def rank() -> dict[str, Any]:
    """The scored sample, from the retrieval kept by ``redraw``: nothing is retrieved again."""
    eligible = [number for number in range(1, REVIEWS + 1) if is_eligible(read_review(number))]
    missing = [number for number in eligible if not (OUT / "fetchability" / f"{number}.json").is_file()]
    if missing:
        sys.exit(f"no retrieval kept for reviews {missing}: run redraw first")
    drawn = rank_reviews(eligible, _trials_and_rows)
    (OUT / "sample.json").write_text(json.dumps(drawn, indent=1) + "\n", encoding="utf-8")
    return drawn


def draw() -> dict[str, Any]:
    eligible = [number for number in range(1, REVIEWS + 1) if is_eligible(read_review(number))]
    drawn = draw_reviews(eligible, _open_share)
    (OUT / "draw.json").write_text(json.dumps(drawn, indent=1) + "\n", encoding="utf-8")
    return drawn


def query_system() -> tuple[str, str]:
    """The fixed prompt, and the version recorded beside each query it writes."""
    import yaml
    prompt = yaml.safe_load(QUERY_PROMPT.read_text(encoding="utf-8"))
    return prompt["pieces"]["system"], prompt["version"]


def picos_text(review: dict[str, Any]) -> str:
    pico = review["PICO"]
    return "\n".join(f"{label}: {pico.get(key) or 'not stated'}" for key, label in (
        ("P", "Population"), ("I", "Intervention"), ("C", "Comparison"), ("O", "Outcomes"), ("S", "Study design")))


def write_query(review: dict[str, Any]) -> dict[str, Any]:
    """One model call, once. It is kept whatever recall it turns out to have."""
    from dataclasses import replace

    from kherad.application.composition import llm_settings_from
    from kherad.infrastructure.env import load_env
    from kherad.infrastructure.llm import OpenAICompatibleClient
    load_env(ROOT / ".env")
    settings = llm_settings_from({})
    if settings is None:
        sys.exit("no model is configured")
    system, version = query_system()
    client = OpenAICompatibleClient(replace(settings, max_output_tokens=QUERY_MODEL_TOKENS))
    answer = client.complete_json(system, picos_text(review))
    return {"query": str(answer["query"]).strip(), "prompt_version": version, "model": settings.model}


def search(query: str) -> tuple[list[str], int]:
    """PubMed's most relevant records for a query, up to the cap, and how many there are in all."""
    params = {"db": "pubmed", "term": query, "retmode": "json", "retmax": SEARCH_CAP, "sort": "relevance"}
    result = json.loads(_open(ESEARCH, data=params))["esearchresult"]
    return list(result.get("idlist") or []), int(result.get("count") or 0)


def fetch_medline(pmids: list[str]) -> dict[str, str]:
    blocks: dict[str, str] = {}
    for start in range(0, len(pmids), POOL_SIZE):
        part = {"db": "pubmed", "id": ",".join(pmids[start:start + POOL_SIZE]), "rettype": "medline", "retmode": "text"}
        blocks.update(medline_blocks(_open(EFETCH, data=part).decode("utf-8")))
        time.sleep(0.4)
    return blocks


def make_pool(number: int) -> dict[str, Any]:
    """Build a review's pool once. A pool that exists is frozen, and is returned as it stands."""
    folder = OUT / f"review-{number}"
    path = folder / "pool.json"
    if path.is_file():
        return json.loads(path.read_text(encoding="utf-8"))
    review = read_review(number)
    written = write_query(review)
    query = with_date_limit(written["query"], review["date"])
    time.sleep(0.4)
    retrieved, total = search(query)
    time.sleep(0.4)
    pool = build_pool(retrieved, total, included_pmids(review), SEED + number)
    blocks = fetch_medline([record["pmid"] for record in pool["records"]])
    limit = int(str(review["date"])[:4])
    pool.update({"review": number, "seed": SEED + number, "date": review["date"], **written, "query_with_date": query,
                 "missing_from_pubmed": [r["pmid"] for r in pool["records"] if r["pmid"] not in blocks],
                 "included_after_date": [r["pmid"] for r in pool["records"] if r["stratum"] == INCLUDED
                                         and r["pmid"] in blocks and (published_year(blocks[r["pmid"]]) or 0) > limit]})
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "pool.medline").write_text("\n\n".join(blocks[r["pmid"]] for r in pool["records"] if r["pmid"] in blocks) + "\n",
                                         encoding="utf-8")
    path.write_text(json.dumps(pool, indent=1) + "\n", encoding="utf-8")
    return pool


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("fetch", help="download the 100 review files")
    commands.add_parser("draw", help="draw the five reviews and the smoke review")
    commands.add_parser("redraw", help="draw the five reviews again, by what the backend retrieves")
    commands.add_parser("rank", help="the five reviews with the most retrieved trials judged for risk of bias")
    pooled = commands.add_parser("pool", help="write a review's query and build its frozen pool")
    pooled.add_argument("review", type=int)
    args = parser.parse_args()
    if args.command == "fetch":
        fetch()
    elif args.command == "draw":
        print(json.dumps(draw(), indent=1))
    elif args.command == "redraw":
        print(json.dumps(redraw(), indent=1))
    elif args.command == "rank":
        print(json.dumps(rank(), indent=1))
    else:
        pool = make_pool(args.review)
        print(json.dumps({key: value for key, value in pool.items() if key != "records"}, indent=1))


if __name__ == "__main__":
    main()
