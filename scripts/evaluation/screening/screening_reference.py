"""Build, and read back, a labelled reference set for measuring title/abstract screening.

Nothing in the workspace can say whether screening is right: every metric it
has compares the agents with the reviewer, and on the reviews under data/ no
reviewer has screened. This makes the reference that is missing. A stratified
sample of records that reviews on one question have already screened is put into a
review of its own, with no agent votes on it, and a person labels each one
include, exclude or uncertain ("the abstract cannot tell") in the ordinary
screening page. Those labels are what a screening prompt is then scored
against: sensitivity first, then how much it sends to full text.

    PYTHONPATH=src .venv/bin/python scripts/evaluation/screening/screening_reference.py build \
        --protocol-from REVIEW --sources REVIEW,REVIEW,...
    PYTHONPATH=src .venv/bin/python scripts/evaluation/screening/screening_reference.py export

``build`` is told which screened reviews under data/reviews to sample from, and
which of them holds the approved protocol the labels are given against.

Design, and why:

* **One protocol.** A label means something only against the criteria it was
  given for. The reference review copies the protocol of the review named by
  ``--protocol-from``; records from a source review with other criteria are on
  the same question and are labelled against that one protocol.
* **Blind.** The reference review holds no agent votes and no stratum: a
  labeller who sees three screeners' verdicts, or knows a record "passed
  screening", labels the agents, not the record. Records are shown in a seeded
  random order, not grouped.
* **Stratified, and weighted back.** Includes are rare, so a simple random
  sample of 150 would hold a handful. Every record a review went on to include at
  full text is taken; the rest are sampled from what screening did with them.
  Each stratum's population and sample size are written to the manifest, so a
  metric can be weighted back to the whole frame rather than read off a sample
  that over-represents the hard cases on purpose.
* **Two independent labellers.** The reference standard is what two people
  decide independently and then agree on, or settle where they disagree, as
  the Cochrane Handbook asks of screening (chapter 4). The protocol names the
  workspace's reviewer and a second; each vote is recorded apart and hidden
  from the other until both have voted, the decision of record is the
  reference label, and the two sets of votes give the labellers' agreement.
  One person's votes alone are an interim reference, and scored as one.
* **Abstracts only.** A record with no abstract is assessed on its title by a
  different rule, and belongs in a measurement of its own.

The source databases are opened read-only. Building refuses to overwrite an
existing reference review: its labels are the point.
"""
from __future__ import annotations

import argparse
import json
import random
import re
import sqlite3
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[3]
REVIEWS = ROOT / "data" / "reviews"
OUT = ROOT / "data" / "reference" / "screening-v1"
REFERENCE_ID = "review-screening-reference-v1"
#: The review whose approved protocol the reference set is labelled against,
#: and the screened reviews the sample is drawn from. Set from the command line
#: for ``build``; ``export`` and the scoring script read what ``build`` wrote to
#: the manifest.
PROTOCOL_FROM = ""
SOURCES: tuple[str, ...] = ()
SEED = 20260927
SECOND_REVIEWER = "reviewer-2"

#: How many to draw from each stratum; None takes all of it.
SIZES: dict[str, int | None] = {
    "S1_fulltext_included": None,
    "S2_passed_screening": 60,
    "S3_split_vote": 24,
    "S4_excluded_unanimously": 50,
}
SLOTS = ("agent_decision_a", "agent_decision_b", "agent_decision_c")


def _norm_title(text: Any) -> str:
    return re.sub(r"[^a-z0-9]+", " ", str(text or "").lower()).strip()


def identity(record: dict[str, Any]) -> str:
    """One key per paper across reviews: its DOI, else its title folded."""
    doi = str(record.get("doi") or "").strip().lower()
    return f"doi:{doi}" if doi else f"title:{_norm_title(record.get('title'))}"


def _decision(entry: dict[str, Any]) -> str | None:
    return ((entry.get("human_final_decision") or entry.get("automated_final_decision") or {}).get("decision"))


def frame(states: dict[str, dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """Every screened record with a title and an abstract, once per paper, with what each review did with it.

    ``states`` maps review id to its state document. The record kept is the
    first seen in review-id order; ``seen`` lists every review's votes, screening
    decision and full-text decision for it.
    """
    papers: dict[str, dict[str, Any]] = {}
    for review_id in sorted(states):
        state = states[review_id]
        records = state.get("records") or {}
        eligibility = state.get("fulltext_eligibility") or {}
        for key, entry in (state.get("screening") or {}).items():
            if not isinstance(entry, dict) or entry.get("withdrawn"):
                continue
            record = entry.get("record_snapshot") or records.get(key) or {}
            if not str(record.get("abstract") or "").strip() or not str(record.get("title") or "").strip():
                continue
            paper = papers.setdefault(identity(record), {"record_key": key, "record": record, "seen": []})
            paper["seen"].append({
                "review": review_id, "record_key": key,
                "votes": [(entry.get(slot) or {}).get("decision") for slot in SLOTS],
                "screening": _decision(entry), "fulltext": _decision(eligibility.get(key) or {})})
    return papers


def stratum(paper: dict[str, Any]) -> str:
    """What the reviews did with a paper, most informative first."""
    seen = paper["seen"]
    if any(item["fulltext"] == "include" for item in seen):
        return "S1_fulltext_included"
    if any(item["screening"] == "include" for item in seen):
        return "S2_passed_screening"
    if any("exclude" in item["votes"] and any(v != "exclude" for v in item["votes"]) for item in seen):
        return "S3_split_vote"
    return "S4_excluded_unanimously"


def draw(papers: dict[str, dict[str, Any]], sizes: dict[str, int | None] = SIZES,
         seed: int = SEED) -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]]]:
    """The sample, in the order it is shown, and each stratum's population, size and weight.

    Deterministic for a seed: papers are sorted by identity before drawing, so
    the same frame always gives the same sample.
    """
    rng = random.Random(seed)
    by_stratum: dict[str, list[str]] = {name: [] for name in sizes}
    for key in sorted(papers):
        by_stratum[stratum(papers[key])].append(key)
    chosen: list[dict[str, Any]] = []
    design: dict[str, dict[str, Any]] = {}
    for name, size in sizes.items():
        pool = by_stratum[name]
        picked = pool if size is None or size >= len(pool) else rng.sample(pool, size)
        design[name] = {"population": len(pool), "sampled": len(picked),
                        "weight": round(len(pool) / len(picked), 4) if picked else None}
        chosen += [{"identity": key, "stratum": name, **papers[key]} for key in sorted(picked)]
    rng.shuffle(chosen)
    return chosen, design


# ---------------------------------------------------------------- the review

def _read_state(review_id: str) -> dict[str, Any]:
    database = REVIEWS / review_id / "review.sqlite3"
    with sqlite3.connect(f"file:{database}?mode=ro", uri=True) as connection:
        return json.loads(connection.execute("SELECT state_json FROM reviews").fetchone()[0])


def reference_protocol(source: dict[str, Any], reviewer: str) -> dict[str, Any]:
    """The source review's question and criteria, screened by two named people and no agents."""
    config = source.get("review_config") or {}
    return {
        "title": "Screening reference set v1 -- labelling only, do not run the agents",
        "research_question": config.get("research_question") or "",
        "inclusion_criteria": list(source.get("inclusion_criteria") or config.get("inclusion_criteria") or []),
        "exclusion_criteria": list(source.get("exclusion_criteria") or config.get("exclusion_criteria") or []),
        "search_sources": list(config.get("search_sources") or ["pubmed"]),
        "reviewers": [reviewer, SECOND_REVIEWER],
        "human_approval_gates": ["criteria", "search", "screening", "final"],
    }


#: A person decides screening; nothing is automated. Set through the service,
#: as the registry sets its own default, since it is not a ReviewConfig field.
EXECUTION_POLICY = {"mode": "human_in_loop", "human_checkpoints": ["criteria", "screening", "final"]}


def _entry(item: dict[str, Any], criteria: dict[str, Any]) -> dict[str, Any]:
    """A screening entry with the record and nothing an agent said about it."""
    return {"record_key": item["record_key"], "record_snapshot": item["record"], "criteria_snapshot": criteria,
            "agent_decision_a": None, "agent_decision_b": None, "agent_decision_c": None,
            "automated_consensus": {"recommendation": "no consensus", "agreement": None,
                                    "note": "reference set: no agent assessed this record, so the labeller "
                                            "decides blind to the agents"},
            "evaluator_independence": None, "human_final_decision": None}


def build(reviewer: str) -> None:
    from kherad.application.registry import ReviewRegistry
    if (REVIEWS / REFERENCE_ID / "review.sqlite3").exists():
        sys.exit(f"{REFERENCE_ID} exists and holds labels; export it, or move it aside to build again")
    states = {review_id: _read_state(review_id) for review_id in SOURCES}
    sample, design = draw(frame(states), SIZES, SEED)
    keys = [item["record_key"] for item in sample]
    if len(set(keys)) != len(keys):
        sys.exit("two sampled papers share a record key; the reference review would hold one of them twice")
    registry = ReviewRegistry(data_dir=REVIEWS, reviewer=reviewer)
    registry.create(reference_protocol(states[PROTOCOL_FROM], reviewer), REFERENCE_ID)
    service = registry.service(REFERENCE_ID)
    service.update_configuration({"execution_policy": EXECUTION_POLICY})
    criteria = {"inclusion": service._state().get("inclusion_criteria") or [],
                "exclusion": service._state().get("exclusion_criteria") or []}
    # Insertion order is the order the queue shows, and the sample is shuffled.
    update = {"records": {item["record_key"]: item["record"] for item in sample},
              "screening": {item["record_key"]: _entry(item, criteria) for item in sample}}
    service.store.record_event(
        REFERENCE_ID, event_id="reference-set-seeded", action="reference_set_seeded", agent="human",
        input={"sources": list(SOURCES), "protocol_from": PROTOCOL_FROM, "seed": SEED,
               "sizes": SIZES, "records": len(sample)},
        output={"note": "records copied from the source reviews without agent votes, for blind labelling"},
        state_update=update)
    OUT.mkdir(parents=True, exist_ok=True)
    manifest = {"reference_review": REFERENCE_ID, "protocol_from": PROTOCOL_FROM, "sources": list(SOURCES),
                "seed": SEED, "design": design,
                "items": [{"record_key": item["record_key"], "identity": item["identity"], "stratum": item["stratum"],
                           "title": item["record"].get("title"), "doi": item["record"].get("doi"),
                           "seen": item["seen"]} for item in sample]}
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"{REFERENCE_ID}: {len(sample)} records to label")
    for name, row in design.items():
        print(f"  {name:26} {row['sampled']:>3} of {row['population']:>4}  (weight {row['weight']})")
    print(f"manifest: {OUT / 'manifest.json'}")


def export() -> None:
    """Every vote cast so far, the reference label where there is one, and the reference includes as a seed list."""
    from kherad.application.service.reviewers import VOTES
    manifest = json.loads((OUT / "manifest.json").read_text(encoding="utf-8"))
    state = _read_state(REFERENCE_ID)
    screening = state.get("screening") or {}
    rows = []
    for item in manifest["items"]:
        entry = screening.get(item["record_key"]) or {}
        votes = dict(entry.get(VOTES) or {})
        # The reference label: the decision of record, which exists once both
        # labellers agree or one of them resolves their disagreement. Each
        # labeller's own vote is kept apart, for their agreement.
        final = entry.get("human_final_decision") or {}
        rows.append({**{k: item[k] for k in ("record_key", "identity", "stratum", "title", "doi")},
                     "labels": {name: {"decision": vote.get("decision"), "reason": vote.get("standardized_reason"),
                                       "note": vote.get("note")} for name, vote in votes.items()},
                     "reference": {"decision": final["decision"], "how": final.get("how"),
                                   "reason": final.get("standardized_reason")} if final.get("decision") else None})
    labelled = [row for row in rows if row["labels"]]
    includes = [{"doi": row["doi"], "title": row["title"]} for row in rows
                if (row["reference"] or {}).get("decision") == "include"]
    (OUT / "labels.json").write_text(json.dumps({"reference_review": REFERENCE_ID, "design": manifest["design"],
                                                 "items": rows}, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    (OUT / "known_relevant.json").write_text(json.dumps(includes, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    settled = sum(1 for row in rows if row["reference"])
    print(f"{len(labelled)} of {len(rows)} labelled by at least one person; {settled} with a reference label "
          f"(both labellers, agreed or resolved); {len(includes)} of those include")
    print(f"labels: {OUT / 'labels.json'}; includes as a seed list: "
          f"{OUT / 'known_relevant.json'}")


def main() -> None:
    global PROTOCOL_FROM, SOURCES
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("command", choices=("build", "export"))
    parser.add_argument("--reviewer", default="local-reviewer", help="the labeller's reviewer name (run-workspace.sh's)")
    parser.add_argument("--protocol-from", default="",
                        help="the review whose approved protocol the labels are given against")
    parser.add_argument("--sources", default="",
                        help="comma-separated ids of the screened reviews to sample from")
    args = parser.parse_args()
    PROTOCOL_FROM = args.protocol_from
    SOURCES = tuple(name.strip() for name in args.sources.split(",") if name.strip())
    if args.command == "export":
        export()
        return
    if not SOURCES or PROTOCOL_FROM not in SOURCES:
        parser.error("build needs --sources, and --protocol-from naming one of them")
    build(args.reviewer)


if __name__ == "__main__":
    main()
