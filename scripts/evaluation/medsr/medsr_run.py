"""Run one MedSR-Bench review through the same backend a review uses.

    PYTHONPATH=src .venv/bin/python scripts/evaluation/medsr/medsr_run.py NAME --review N --condition gold|ai

Nothing is
reimplemented here: the script creates a real review from the bench's protocol,
imports the review's frozen pool as a reviewer imports a PubMed export, and
drives it with ``run_unattended``. A run that stops resumes from its own ledger
when started again under the same name.

* **gold** -- the agents assess every record, then the bench's included list is
  submitted at each approval point. Extraction and synthesis see the right trials.
* **ai** -- the system decides every record. What survives the whole pipeline.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from medsr import medsr_dataset as dataset  # noqa: E402

ROOT = dataset.ROOT
REVIEWS = dataset.OUT / "reviews"
RUNS = dataset.OUT / "runs"
SOURCE = "medsr-pool"
REVIEWER = "medsr-reference"
MODEL = "muse-glimmer-spec:latest"
GOLD_NOTE = "MedSR-Bench's included list, submitted by the evaluation; not a judgment made on this review"
GOLD_EXCLUSION_REASON = "other"
MAX_ROUNDS = 5000
#: Limits the review's configuration holds an outcome's name and definition to.
NAME_MAX, DEFINITION_MAX = 120, 1000
THE_COMPARISON = "The review's intervention against its control"
_STATES_A_COMPARISON = re.compile(r"\b(vs\.?|versus|compared|comparison)\b", re.I)
#: How a bench names one analysis split by subgroups: "pain by cell origin (0 to 10)" and
#: "NIPPV versus NCPAP (by device)" are the pain outcome and the NIPPV comparison, cut another way.
#: A "by" with a number in it ("mortality by day 28") is part of the outcome and stays.
_STRATIFIED_OUTCOME = re.compile(r"\s+by\s+[^()\d]+?(?=\s*\(|$)", re.I)
_STRATIFIED_COMPARISON = re.compile(r"\s*\([^()]*\)$")
GLOSSARY = ("screening an abstract: abstracts are concise summaries, so some interpretation is necessary. "
            "Screen inclusively, filtering out what is clearly irrelevant, and include where uncertainty persists.")
#: Reviews whose bench subgroup names what was measured -- a kind of adverse event, an instrument, a
#: symptom -- so that each is declared as an outcome of its own, as a protocol pooling them apart would
#: name them. A reviewer's declaration, review by review.
SUBGROUP_NAMES_THE_MEASURE = frozenset({36})
#: The mark on a group of such a review.
BY_MEASURE = "declared by measure"
EXTRACTION_FIELDS = ["Study design", "Comparison", "Outcome", "Subgroup", "Events and total in each arm",
                     "Mean, standard deviation and total in each arm", "Effect estimate and its interval"]


def policy_for(condition: str) -> dict[str, Any]:
    """Who decides records under a condition. The process checkpoints are the runner's in both."""
    if condition == "ai":
        return {"mode": "automated", "human_checkpoints": []}
    return {"mode": "human_in_loop", "human_checkpoints": ["screening", "eligibility"]}


def split_detail(text: Any) -> tuple[str, str]:
    """A PICO detail's two halves: what it includes and what it excludes."""
    value = str(text or "").strip()
    excluded = ""
    if "EXCLUSION:" in value:
        value, excluded = value.split("EXCLUSION:", 1)
    return re.sub(r"^INCLUSION:\s*", "", value.strip()).strip(" ;"), excluded.strip(" ;")


def criteria_of(pico: dict[str, Any]) -> tuple[list[str], list[str], list[str]]:
    """The review's criteria by one fixed rule: inclusion, exclusion, and those an abstract cannot settle.

    Whether a trial reports an outcome is rarely in its abstract and is not a
    reason to stop it there, so the outcome criteria wait for the full text.
    """
    found = pico.get("Details") or {}
    inclusion: list[str] = []
    exclusion: list[str] = []
    later: list[str] = []
    for key, label in (("P Details", "Population"), ("I Details", "Intervention and comparison"), ("O Details", "Outcomes")):
        included, excluded = split_detail(found.get(key))
        if included:
            inclusion.append(f"{label}: {included}")
        if excluded:
            exclusion.append(f"{label}: {excluded}")
        if key == "O Details":
            later += [f"{label}: {text}" for text in (included, excluded) if text]
    if pico.get("S"):
        inclusion.append(f"Study design: {pico['S']}")
    return inclusion, exclusion, later


def _unique(names: list[str]) -> list[str]:
    """Names kept once regardless of case, as the configuration requires, in the order they came."""
    seen: dict[str, str] = {}
    for name in names:
        seen.setdefault(name.lower(), name)
    return list(seen.values())


def comparison_name(arm: Any) -> str:
    """A group's comparison. In 5% of the bench's groups the arm's name is the outcome again: nothing tells those apart."""
    name = dataset.short(arm)
    return _STRATIFIED_COMPARISON.sub("", name) if _STATES_A_COMPARISON.search(name) else THE_COMPARISON


def outcome_name(outcome: Any) -> str:
    """A group's outcome, without the subgroup analysis its name may carry."""
    return _STRATIFIED_OUTCOME.sub("", dataset.short(outcome))[:NAME_MAX]


#: When a bench outcome is measured, in its own words, read by one fixed rule:
#: an age or follow-up range ("at 3 to <5 years"), else the longest or end of follow-up.
_WINDOW_RANGE = re.compile(r"\b(\d+(?:\.\d+)?)\s*(?:to|-|–)\s*<\s*(\d+(?:\.\d+)?)\s*(years|months|weeks)\b", re.I)
_WINDOW_LONGEST = re.compile(r"longest follow[- ]?up|end of (?:the )?follow[- ]?up|during (?:the )?(?:study period|follow[- ]?up)",
                             re.I)


#: What an outcome that states no time is declared with: one
#: analysis of it. Left undeclared, each report's wording of its time point made a group of
#: its own, and four trials of one outcome were four groups of one.
NO_WINDOW_STATED = "longest"


def time_window_of(outcome: Any) -> str | None:
    """A bench outcome's time window as a protocol would declare it, or ``None`` where its words state none."""
    text = f"{dataset.short(outcome)}. {dataset.details(outcome)}"
    match = _WINDOW_RANGE.search(text)
    if match:
        return f"{match[1]} to <{match[2]} {match[3].lower()}"
    return "longest" if _WINDOW_LONGEST.search(text) else None


def group_names(group: dict[str, Any]) -> dict[str, str]:
    """A bench group's three names, as declared to the synthesis.

    A bench analysis split by subgroups is declared as the analysis it splits:
    the trials report the outcome and the comparison, never the bench's cut of them.
    Except in a review marked ``by_measure``, where the subgroup is what was measured
    and is declared with the outcome: "Adverse effects: Headache".
    """
    outcome, subgroup = outcome_name(group.get("outcome")), dataset.short(group.get("Subgroup"))
    if group.get(BY_MEASURE) and subgroup:
        outcome = f"{outcome}: {subgroup}"[:NAME_MAX]
    return {"outcome": outcome, "comparison": comparison_name(group.get("study arm")), "subgroup": subgroup}


def by_measure(review: dict[str, Any]) -> dict[str, Any]:
    """The review, each of its groups marked as declared by what its subgroup measured."""
    return {**review, "study group": [{**group, BY_MEASURE: True} for group in review["study group"]]}


def declared_by_measure(review: dict[str, Any], state: dict[str, Any]) -> bool:
    """Whether a run's own configuration declares the review's outcomes by measure.

    Read from the run, never from the review's number: a run made before the
    declaration is scored by the names it was given.
    """
    strategy = (state.get("review_config") or {}).get("synthesis_strategy") or {}
    declared = {str(outcome.get("name") if isinstance(outcome, dict) else outcome).lower() for outcome in strategy.get("outcomes") or []}
    # Without case, as the strategy declares them: "Breast Pain/tension" and "Breast pain/tension" are one outcome.
    return declared == {group_names(group)["outcome"].lower() for group in dataset.labelled_groups(by_measure(review))}


def outcome_definition(group: dict[str, Any]) -> str:
    """What a group's declared outcome means: the bench's words, under the subgroup's name where that is the measure."""
    text, subgroup = dataset.details(group.get("outcome")), dataset.short(group.get("Subgroup"))
    return (f"Here: {subgroup}. {text}" if group.get(BY_MEASURE) and subgroup else text)[:DEFINITION_MAX]


def synthesis_strategy(review: dict[str, Any]) -> dict[str, Any]:
    """The labelled groups as a protocol would predefine them, pooled by the rule behind the labels.

    The backend's group is one outcome with one metric, and ``group_by`` makes it
    share a comparison as well: that is how a bench group's names reach it, and the
    gate is whether they survive. No model picks outcomes.

    Not the bench's subgroup. It is the review
    authors' cut of an analysis, which no trial reports: declared as a category
    to group by, each trial's own subgroup wording ("all infants") became a group
    of its own and kept apart trials the review pools. The scorer never compared
    it (``medsr_score.group_key``).
    """
    groups = dataset.labelled_groups(review)
    definitions: dict[str, str] = {}
    windows: dict[str, str | None] = {}
    for group in groups:
        definitions.setdefault(group_names(group)["outcome"].lower(), outcome_definition(group))
        windows.setdefault(group_names(group)["outcome"].lower(), time_window_of(group.get("outcome")))
    outcomes = [{"name": name, "definition": definitions[name.lower()],
                 "time_window": windows[name.lower()] or NO_WINDOW_STATED}
                for name in _unique([group_names(group)["outcome"] for group in groups])]
    # What the bench says each comparison is: a trial's "Drug vs placebo" cannot be told from the name
    # between "Drug 2 mg per day vs placebo" and "Drug vs placebo in specific patient groups".
    compared: dict[str, str] = {}
    for group in groups:
        text = dataset.details(group.get("study arm"))[:DEFINITION_MAX]
        if text and group_names(group)["comparison"] != THE_COMPARISON:
            compared.setdefault(group_names(group)["comparison"], text)
    return {"method": "meta_analysis", "allow_meta_analysis": True, "tau2_estimator": "DL", "hksj": False,
            "outcome_selection": "reviewer", "outcomes": outcomes,
            "group_by": ["comparison"], "subgroups": [],
            "categories": {"comparison": _unique([group_names(group)["comparison"] for group in groups])},
            **({"category_definitions": {"comparison": compared}} if compared else {})}


def targeted_strategy(review: dict[str, Any], strategy: dict[str, Any]) -> dict[str, Any]:
    """A stored strategy with what a targeted extraction asks by.

    Each declared outcome's data type, from the bench's groups of it (one type per
    outcome in every review run), and the analyses the review plans: each labelled
    group's outcome under its comparison, once each. Nothing says which trial is in
    which analysis. ``review`` is as the run declared it (``by_measure`` where it did).
    """
    groups = dataset.labelled_groups(review)
    kinds: dict[str, set[str]] = {}
    for group in groups:
        kinds.setdefault(group_names(group)["outcome"].lower(), set()).add(str(group.get("Data type") or "").strip().lower())
    mixed = sorted(name for name, found in kinds.items() if len(found) != 1)
    if mixed:
        raise ValueError(f"outcomes without one data type: {mixed}")
    names = {str(o["name"]).lower(): str(o["name"]) for o in strategy["outcomes"]}
    analyses = {(group_names(group)["outcome"].lower(), group_names(group)["comparison"]) for group in groups}
    return {**strategy, "outcomes": [{**o, "data_type": next(iter(kinds[str(o["name"]).lower()]))} for o in strategy["outcomes"]],
            "analyses": [{"outcome": names[outcome], "comparison": comparison} for outcome, comparison in sorted(analyses)]}


def protocol_for(review: dict[str, Any], condition: str, number: int) -> tuple[dict[str, Any], dict[str, Any]]:
    """What the review is created with, and what is saved on it afterwards."""
    pico = review["PICO"]
    inclusion, exclusion, later = criteria_of(pico)
    question = (f"In {pico.get('P')}, what is the effect of {pico.get('I')} compared with {pico.get('C')} "
                f"on {pico.get('O')}?")
    models = [MODEL, MODEL, MODEL]
    protocol = {"title": f"MedSR-Bench review {number} (evaluation only)", "version": 1, "research_question": question,
                "inclusion_criteria": inclusion, "exclusion_criteria": exclusion, "glossary": [GLOSSARY],
                "outcomes": _unique([group_names(group)["outcome"] for group in dataset.labelled_groups(review)]),
                "search_sources": [SOURCE], "search_strategy": {},
                "screening_policy": {"number_of_agents": 3, "automated_search": False, "deliberation": True,
                                     "human_required": condition == "gold", "models": models, "eligibility_models": models,
                                     "extraction_model": MODEL, "risk_bias_model": MODEL, "synthesis_model": MODEL},
                "extraction_schema": {"fields": EXTRACTION_FIELDS},
                "synthesis_strategy": synthesis_strategy(review),
                "human_approval_gates": ["final"], "completion_criteria": {"require_prisma": True}}
    if condition == "gold":
        protocol["reviewers"] = [REVIEWER]
    return protocol, {"fulltext_only_criteria": later, "risk_of_bias_policy": {"default": "randomized_trials"},
                      "execution_policy": policy_for(condition)}


def gold_decision(pmid: str, included: set[str], phase: str, *, retrieved: bool = True) -> tuple[str, str | None]:
    """The bench's decision on a record, in the form a reviewer's takes. Not retrieved is not an exclusion."""
    if phase != "screening" and not retrieved:
        return "not_retrieved", None
    return ("include", None) if pmid in included else ("exclude", GOLD_EXCLUSION_REASON)


def registry(data_dir: Path) -> Any:
    from kherad.application.composition import build_default_orchestrator, public_adapters
    from kherad.application.registry import ReviewRegistry
    return ReviewRegistry(data_dir=data_dir, reviewer=REVIEWER, adapters=public_adapters(),
                          orchestrator_builder=build_default_orchestrator)


def create(reviews: Any, name: str, number: int, review: dict[str, Any], condition: str,
           export: str, pool: dict[str, Any]) -> Any:
    """A new review holding the pool, with nothing the bench said about it."""
    protocol, later = protocol_for(review, condition, number)
    reviews.create(protocol, name)
    service = reviews.service(name)
    service.update_configuration(later)
    service.import_records({"source": SOURCE, "query": pool["query_with_date"], "content": export, "format": "medline",
                            "filename": f"medsr-{number}.nbib",
                            "note": f"MedSR-Bench review {number}, frozen pool, seed {pool['seed']}"})
    return service


def _submit_gold(service: Any, included: set[str], say: Any) -> bool:
    """Answer the open evidence decision with the bench's. False when there is nothing it can answer."""
    from kherad.application.automation import open_gate_input
    from kherad.domain.state.keys import Gate, StateKey
    state = service.store.get_state(service.review_id)
    if state.get(StateKey.PENDING_GATE) != Gate.EVIDENCE_HUMAN_REVIEW:
        return False
    target = open_gate_input(state, Gate.EVIDENCE_HUMAN_REVIEW)
    record_id = target.get("target_id")
    phase = "screening" if target.get("target") == "screening" else "eligibility"
    entry = (state.get(target.get("target")) or {}).get(record_id) or {}
    record = (state.get("records") or {}).get(record_id) or entry.get("record_snapshot") or {}
    pmid = str(record.get("pmid") or "")
    if not pmid:
        say(f"{record_id} has no PMID, so the bench says nothing about it; stopping")
        return False
    decision, reason = gold_decision(pmid, included, phase, retrieved=entry.get("full_text_available") is not False)
    service.submit(record_id, decision, reason, note=GOLD_NOTE)
    return True


def drive(service: Any, included: set[str], condition: str, say: Any = print) -> dict[str, Any]:
    """Run until the review ends or needs what this evaluation cannot give it."""
    from kherad.application.automation import run_unattended
    from kherad.domain.state.keys import Gate
    started = time.monotonic()
    answered = 0
    result = None
    for _ in range(MAX_ROUNDS):
        result = run_unattended(service, on_event=say)
        if condition == "gold" and result.stopped_at == Gate.EVIDENCE_HUMAN_REVIEW and _submit_gold(service, included, say):
            answered += 1
            continue
        break
    state = service.store.get_state(service.review_id)
    return {"status": state.get("status"), "stopped_at": result.stopped_at if result else None,
            "reason": result.reason if result else "", "gold_decisions_submitted": answered,
            "seconds_this_session": round(time.monotonic() - started)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("name", help="the run's name; running a name again resumes it")
    parser.add_argument("--review", type=int, required=True)
    parser.add_argument("--condition", choices=("gold", "ai"), required=True)
    parser.add_argument("--resume-blocked", metavar="NOTE", help="take a blocked review out of blocked, recording why that is sound")
    args = parser.parse_args()
    from kherad.infrastructure.config.settings import provide
    from kherad.infrastructure.env import load_env
    load_env(ROOT / ".env")
    # As the workspace does: record which weights a local model name meant.
    provide("KHERAD_RECORD_MODEL_DIGESTS", "1")
    folder = dataset.OUT / f"review-{args.review}"
    pool = json.loads((folder / "pool.json").read_text(encoding="utf-8"))
    review = dataset.read_review(args.review)
    if args.review in SUBGROUP_NAMES_THE_MEASURE:
        review = by_measure(review)
    REVIEWS.mkdir(parents=True, exist_ok=True)
    reviews = registry(REVIEWS)
    if (REVIEWS / args.name / "review.sqlite3").is_file():
        print(f"resuming {args.name}", flush=True)
        service = reviews.service(args.name)
        if args.resume_blocked:
            service.resume(args.resume_blocked)
    else:
        service = create(reviews, args.name, args.review, review, args.condition,
                         (folder / "pool.medline").read_text(encoding="utf-8"), pool)
    RUNS.mkdir(parents=True, exist_ok=True)
    meta = {"name": args.name, "review": args.review, "condition": args.condition}
    (RUNS / f"{args.name}.json").write_text(json.dumps(meta, indent=1) + "\n", encoding="utf-8")
    outcome = drive(service, set(dataset.included_pmids(review)), args.condition, say=lambda message: print(message, flush=True))
    print(json.dumps(outcome, indent=1), flush=True)
    if outcome["status"] == "blocked":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
