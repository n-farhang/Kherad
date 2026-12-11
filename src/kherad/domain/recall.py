"""Known-item validation: what the review missed, measured against records it should have found.

A systematic review's most consequential error is the one it cannot see. Every
other metric in this system compares the agents to the reviewer, and the
reviewer is the reference — so a record all three agents and the reviewer wrongly
excluded scores perfectly. Agreement is not accuracy, and nothing already here
can tell the difference.

The standard remedy is a seed set: a handful of records already known to belong
in the review — from a prior review, a key paper's reference list, or hand
searching — declared in the protocol *before* screening and then traced through
the pipeline afterwards. Where each one ends up says something different about
where the review is weak:

* **not retrieved** — the search did not find it. That is a search sensitivity
  problem: the queries or the databases, not the screening.
* **excluded at title/abstract** — the search found it and a reviewer threw it
  away. That is a false exclusion, and the most expensive kind, because nothing
  downstream can recover it.
* **excluded at full text** — arguably legitimate if the criteria genuinely rule
  it out, but on a record known to belong it is worth a second look.
* **included** — the pipeline worked for this record.

Seeds are evidence about the review, not a training signal: nothing here feeds
back into screening, and a record's presence in the set never changes how it is
screened. That would turn the measurement into the thing it measures.
"""
from __future__ import annotations

import re
from typing import Any

from kherad.domain.state.keys import Phase, StateKey

#: Where the protocol declares the seed set.
POLICY_KEY = "validation"
SEED_KEY = "known_relevant"

OUTCOME_LABELS = {
    "included": "included",
    "excluded_screening": "excluded at title/abstract",
    "excluded_fulltext": "excluded at full text",
    "not_retrieved": "never retrieved by the search",
    "pending": "retrieved, not yet decided",
}


def _normalise_doi(value: Any) -> str:
    text = str(value or "").strip().lower()
    text = re.sub(r"^(https?://(dx\.)?doi\.org/|doi:)", "", text)
    return text.strip()


def _identifiers(record: dict[str, Any]) -> set[str]:
    """Every identifier a record can be matched on, normalised."""
    found: set[str] = set()
    doi = _normalise_doi(record.get("doi"))
    if doi:
        found.add(f"doi:{doi}")
    pmid = str(record.get("pmid") or "").strip()
    if pmid:
        found.add(f"pmid:{pmid}")
    for key, value in (record.get("identifiers") or {}).items():
        if value:
            found.add(f"{str(key).strip().lower()}:{str(value).strip().lower()}")
    return found


def seed_records(state: dict[str, Any]) -> list[dict[str, Any]]:
    """The seed set as declared in the protocol, normalised to a list of dicts."""
    policy = ((state.get(StateKey.REVIEW_CONFIG) or {}).get(POLICY_KEY) or {})
    seeds = policy.get(SEED_KEY) or []
    normalised: list[dict[str, Any]] = []
    for seed in seeds:
        if isinstance(seed, str):
            # A bare string is a DOI or a PMID; digits alone are a PMID.
            seed = {"pmid": seed} if seed.strip().isdigit() else {"doi": seed}
        if not isinstance(seed, dict):
            continue
        normalised.append(seed)
    return normalised


def _match(seed: dict[str, Any], records: dict[str, dict[str, Any]]) -> str | None:
    """The record key this seed corresponds to, or ``None`` if it was never found."""
    wanted = _identifiers(seed)
    if not wanted:
        return None
    for key, record in records.items():
        if wanted & _identifiers(record):
            return key
        if key and (f"doi:{_normalise_doi(key)}" in wanted):
            return key
    return None


def _decision(collection: dict[str, Any], key: str) -> str | None:
    item = (collection or {}).get(key) or {}
    if item.get("withdrawn"):
        return None
    return ((item.get(StateKey.HUMAN_FINAL_DECISION) or {}).get("decision")) or None


def trace_seeds(state: dict[str, Any]) -> list[dict[str, Any]]:
    """Where each declared seed record ended up in this review."""
    records = state.get(StateKey.RECORDS) or {}
    screening = state.get(Phase.SCREENING.collection) or {}
    eligibility = state.get(Phase.ELIGIBILITY.collection) or {}
    traced: list[dict[str, Any]] = []
    for seed in seed_records(state):
        key = _match(seed, records)
        label = seed.get("title") or seed.get("doi") or seed.get("pmid") or "(unidentified seed)"
        if key is None:
            traced.append({"seed": seed, "label": label, "record_key": None, "outcome": "not_retrieved"})
            continue
        screened = _decision(screening, key)
        if screened == "exclude":
            outcome = "excluded_screening"
        elif screened is None:
            outcome = "pending"
        else:
            assessed = _decision(eligibility, key)
            outcome = ("excluded_fulltext" if assessed == "exclude"
                       else "included" if assessed == "include" else "pending")
        traced.append({"seed": seed, "label": records.get(key, {}).get("title") or label,
                       "record_key": key, "outcome": outcome})
    return traced


def validate_recall(state: dict[str, Any]) -> dict[str, Any]:
    """Measure the review against its seed set.

    ``measured`` is false when no seed set was declared: then this reports that
    recall is *unmeasured*, which is a different and more honest statement than
    reporting perfect recall over zero records.
    """
    traced = trace_seeds(state)
    if not traced:
        return {"measured": False, "seeds": 0,
                "note": "no known-relevant records were declared in the protocol, so this review "
                        "makes no claim about what its search and screening missed",
                "outcomes": {}, "misses": [], "seed_trace": []}

    outcomes: dict[str, int] = {}
    for item in traced:
        outcomes[item["outcome"]] = outcomes.get(item["outcome"], 0) + 1
    retrieved = [item for item in traced if item["outcome"] != "not_retrieved"]
    decided = [item for item in retrieved if item["outcome"] != "pending"]
    kept = [item for item in traced if item["outcome"] == "included"]
    false_exclusions = [item for item in traced
                        if item["outcome"] in {"excluded_screening", "excluded_fulltext"}]

    def ratio(numerator: int, denominator: int) -> float | None:
        return round(numerator / denominator, 4) if denominator else None

    return {
        "measured": True,
        "seeds": len(traced),
        # What the search found, which is a different failure from what screening kept.
        "search_coverage": ratio(len(retrieved), len(traced)),
        # Of the seeds that reached a reviewer, how many survived.
        "screening_recall": ratio(len(kept), len(decided)),
        "outcomes": outcomes,
        "misses": [
            {"label": item["label"], "record_key": item["record_key"],
             "outcome": item["outcome"], "reason": OUTCOME_LABELS[item["outcome"]]}
            for item in traced if item["outcome"] not in {"included", "pending"}
        ],
        "false_exclusions": len(false_exclusions),
        "pending": sum(1 for item in traced if item["outcome"] == "pending"),
        "seed_trace": traced,
    }


def recall_warnings(state: dict[str, Any]) -> list[str]:
    """Warnings for the workspace, phrased so the number is never bare."""
    result = validate_recall(state)
    if not result["measured"]:
        return []
    warnings: list[str] = []
    missed_search = [m for m in result["misses"] if m["outcome"] == "not_retrieved"]
    if missed_search:
        warnings.append(
            f"the search did not retrieve {len(missed_search)} of {result['seeds']} record(s) known to be "
            f"relevant ({', '.join(m['label'][:60] for m in missed_search[:3])}"
            f"{'…' if len(missed_search) > 3 else ''}); the search strategy, not screening, is what missed them")
    excluded = [m for m in result["misses"] if m["outcome"] != "not_retrieved"]
    if excluded:
        warnings.append(
            f"{len(excluded)} record(s) known to be relevant were excluded by a reviewer "
            f"({', '.join(m['label'][:60] for m in excluded[:3])}"
            f"{'…' if len(excluded) > 3 else ''}); each is a false exclusion worth re-reading")
    return warnings
