"""Run one Lassa evaluation through the same backend a review uses.

    PYTHONPATH=src .venv/bin/python scripts/evaluation/agentslr/lassa_run.py NAME --sample pilot|small|full|rest --condition ai|perg|direct
        [--models A,B,C] [--until-screened] [--continue-past-screening] [--decide-refusals]

Nothing is reimplemented here. The script creates a real review, imports the
sample as a reviewer would import a database export, and drives it with
``run_unattended``: the same service, orchestrator, agents, tools and ledger.
Reviews live under data/reference/lassa-v1/reviews/, so they are not listed in
the workspace, and a run that stops resumes from its own ledger when started
again under the same name.

Three conditions answer three questions:

* **ai** -- the system decides every record. How much survives the whole
  pipeline, as a review would run it unattended.
* **perg** -- the agents assess every record, then PERG's decision is submitted
  at each approval point, through the path a reviewer's decision takes. Later
  stages therefore see the papers they should, so full text and extraction are
  each measured without inheriting an earlier stage's errors. The agents' votes
  stay in their own fields, and the reviewer is named so that no reader can
  take these decisions for a person's on this review.
* **direct** -- every record goes to full text whatever was said of its abstract,
  which is AgentSLR's direct full-text strategy: how the agents judge a paper
  when no abstract screening stands in front of them. The agents assess every
  record at both stages as under ``perg``, and a rule answers each approval
  point in its own name: every abstract goes on, and no paper is included, so
  that nothing is extracted and a refusal at extraction cannot end the run
  before every paper is read. The review stops when full text is done, with the
  phase waiting for a sign-off nobody gives. Only the agents' full-text votes
  are scored.

A model may refuse a record, and a refused record waits for a person. With
``--decide-refusals`` an ``ai`` run settles it by a rule fixed in the protocol
instead: an abstract nobody judged goes on to full text, and a paper nobody judged
is not included. The rule is recorded under its own name, never a person's or
PERG's, and the scorer still counts each such record as unanswered.

Papers no open route serves may be downloaded by hand into
data/reference/lassa-v1/supplied/ (see ``lassa_dataset.py check-supplied``).
Every start copies them into the review's own ``artifacts/``, where retrieval
tries them first, as it would a reviewer's upload.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from agentslr import lassa_dataset as dataset  # noqa: E402

ROOT = dataset.ROOT
REVIEWS = dataset.OUT / "reviews"
PROTOCOL = ROOT / "examples" / "lassa_eval_protocol.json"
SOURCE = "agentslr"
REVIEWER = "perg-reference"
PERG_NOTE = "PERG's published decision, submitted by the evaluation; not a judgment made on this review"
#: The standardised reason a PERG exclusion is filed under: the dataset gives none.
PERG_EXCLUSION_REASON = "other"
#: Who records the rule for a record a model refused: neither a person nor PERG.
RULE_REVIEWER = "refusal-rule"
RULE_NOTES = {
    "screening": "The model refused this abstract. By the evaluation's rule an abstract nobody judged goes on to "
                 "full text; not a judgment made on this review.",
    "eligibility": "The model refused this paper. By the evaluation's rule a paper nobody judged is not included; "
                   "not a judgment of the paper made on this review.",
}
#: Who records the direct condition's rule: neither a person nor PERG, and not the refusal rule.
DIRECT_REVIEWER = "direct-fulltext"
DIRECT_NOTES = {
    "screening": "Direct full-text condition: every record goes on to full text, whatever the agents said of its "
                 "abstract; not a judgment made on this review.",
    "eligibility": "Direct full-text condition: only the agents' full-text votes are measured and nothing is "
                   "extracted, so no paper is recorded as included; not a judgment of the paper made on this review.",
}
#: The roles after full text, given the screening model when a review continues past screening.
LATER_ROLES = ("default_model", "extraction_model", "risk_bias_model", "synthesis_model")
#: More decisions than any sample has, so a loop that stops advancing still ends.
MAX_ROUNDS = 5000


def policy_for(condition: str, until_screened: bool = False) -> dict[str, Any]:
    """Who decides records under a condition. The process checkpoints are the runner's in both.

    A run that ends at screening keeps the sign-off that closes the phase for a
    person, and nobody gives it: the agents decide every record as in ``ai``, and
    the review stops there.
    """
    if until_screened:
        return {"mode": "human_in_loop", "human_checkpoints": ["screening_approval"]}
    if condition == "ai":
        return {"mode": "automated", "human_checkpoints": []}
    if condition == "direct":  # the sign-off that closes full text is left open: the run ends there
        return {"mode": "human_in_loop", "human_checkpoints": ["screening", "eligibility", "extraction"]}
    return {"mode": "human_in_loop", "human_checkpoints": ["screening", "eligibility"]}


def protocol_for(condition: str, models: list[str] | None = None,
                 until_screened: bool = False) -> tuple[dict[str, Any], dict[str, Any]]:
    """What the review is created with, and what is saved on it afterwards.

    ``fulltext_only_criteria`` and ``risk_of_bias_policy`` are settings the
    review's configuration takes once it exists, not fields it is created from.
    The policy's default framework is what lets an unattended run pass a report
    whose study design could not be read: risk of bias has no labels here.
    """
    protocol = json.loads(PROTOCOL.read_text(encoding="utf-8"))
    protocol.pop("_source", None)
    later = {"fulltext_only_criteria": protocol.pop("fulltext_only_criteria"),
             "risk_of_bias_policy": protocol.pop("risk_of_bias_policy"),
             "execution_policy": policy_for(condition, until_screened)}
    screening = protocol["screening_policy"]
    screening["human_required"] = condition != "ai"
    if models:
        screening["models"] = screening["eligibility_models"] = list(models)
        if condition == "direct":  # a paper's details are read before it is assessed, by a later role
            later.update(dict.fromkeys(LATER_ROLES, models[0]))
    if condition != "ai":
        protocol["reviewers"] = [reviewer_for(condition)]
    return protocol, later


def reviewer_for(condition: str, decide_refusals: bool = False) -> str:
    """The name a run's submitted decisions are recorded under, which is never a person's."""
    if condition == "direct":
        return DIRECT_REVIEWER
    return RULE_REVIEWER if decide_refusals else REVIEWER


def perg_decision(record: dict[str, Any], phase: str, *, retrieved: bool = True) -> tuple[str, str | None]:
    """PERG's decision on a record at a phase, in the form a reviewer's decision takes.

    A report whose full text could not be got is recorded as not retrieved
    whatever PERG decided: nobody on this review read it, and a retrieval
    failure is not an exclusion.
    """
    if phase != "screening" and not retrieved:
        return "not_retrieved", None
    column = "perg_abstract_result" if phase == "screening" else "perg_fulltext_result"
    if record[column] == "INCLUDE":
        return "include", None
    return "exclude", PERG_EXCLUSION_REASON


def read_sample(name: str) -> dict[str, Any]:
    path = dataset.OUT / f"sample-{name}.json"
    if not path.is_file():
        sys.exit(f"no {path}; run lassa_dataset.py draw {name} first")
    return json.loads(path.read_text(encoding="utf-8"))


def registry(data_dir: Path, builder: Any = None, reviewer: str = REVIEWER) -> Any:
    """The registry the workspace uses, on this evaluation's own directory."""
    from kherad.application.composition import build_default_orchestrator, public_adapters
    from kherad.application.registry import ReviewRegistry
    return ReviewRegistry(data_dir=data_dir, reviewer=reviewer, adapters=public_adapters(),
                          orchestrator_builder=builder or build_default_orchestrator)


def create(reviews: Any, name: str, sample: dict[str, Any], condition: str, models: list[str] | None,
           until_screened: bool = False) -> Any:
    """A new review holding the sample, with nothing PERG said about it."""
    protocol, later = protocol_for(condition, models, until_screened)
    reviews.create({**protocol, "title": f"{protocol['title']} [{name}]"}, name)
    service = reviews.service(name)
    service.update_configuration(later)
    split = f"AgentSLR {dataset.SPLIT.capitalize()} split"
    query = sample["records"][0].get("query") or split
    service.import_records({"source": SOURCE, "query": query, "content": dataset.to_ris(sample["records"]),
                            "format": "ris", "filename": f"{dataset.SPLIT}-{sample['sample']}.ris",
                            "note": f"{split}, sample {sample['sample']}, seed {sample['seed']}"})
    return service


def supply(review: Path) -> int:
    """Copy the hand-downloaded PDFs into a review's artifacts, so retrieval finds them. How many were new."""
    import shutil
    target = review / "artifacts"
    added = 0
    for path in sorted(dataset.SUPPLIED.glob("*.pdf")) if dataset.SUPPLIED.is_dir() else []:
        if not (target / path.name).is_file():
            target.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, target / path.name)
            added += 1
    return added


def continue_past_screening(service: Any) -> None:
    """Let a review that stopped at screening run on unattended, with its screening model in every later role."""
    state = service.store.get_state(service.review_id)
    models = ((state.get("review_config") or {}).get("screening_policy") or {}).get("models") or []
    service.update_configuration({"execution_policy": policy_for("ai"),
                                  **(dict.fromkeys(LATER_ROLES, models[0]) if models else {})})


def _decide_refused(service: Any, say: Any) -> bool:
    """Settle the open decision by the refusal rule. False when it is not a record a model refused."""
    from kherad.application.automation import open_gate_input
    from kherad.domain.state.keys import Gate, StateKey
    state = service.store.get_state(service.review_id)
    if state.get(StateKey.PENDING_GATE) != Gate.EVIDENCE_HUMAN_REVIEW:
        return False
    target = open_gate_input(state, Gate.EVIDENCE_HUMAN_REVIEW)
    record_id = target.get("target_id")
    entry = (state.get(target.get("target")) or {}).get(record_id) or {}
    if not entry.get("assessment_set_aside"):
        say(f"{record_id} waits for a person but no model refused it; stopping")
        return False
    if target.get("target") == "screening":
        service.submit(record_id, "include", None, note=RULE_NOTES["screening"])
    else:
        service.submit(record_id, "exclude", PERG_EXCLUSION_REASON, note=RULE_NOTES["eligibility"])
    return True


def _submit_direct(service: Any) -> bool:
    """Answer the open evidence decision by the direct condition's rule. False when no such decision is open."""
    from kherad.application.automation import open_gate_input
    from kherad.domain.state.keys import Gate, StateKey
    state = service.store.get_state(service.review_id)
    if state.get(StateKey.PENDING_GATE) != Gate.EVIDENCE_HUMAN_REVIEW:
        return False
    target = open_gate_input(state, Gate.EVIDENCE_HUMAN_REVIEW)
    record_id = target.get("target_id")
    if target.get("target") == "screening":
        service.submit(record_id, "include", None, note=DIRECT_NOTES["screening"])
        return True
    entry = (state.get(target.get("target")) or {}).get(record_id) or {}
    if entry.get("full_text_available") is False:  # nobody read it: a retrieval failure is not an exclusion
        service.submit(record_id, "not_retrieved", None, note=DIRECT_NOTES["eligibility"])
    else:
        service.submit(record_id, "exclude", PERG_EXCLUSION_REASON, note=DIRECT_NOTES["eligibility"])
    return True


def _submit_perg(service: Any, by_doi: dict[str, dict[str, Any]], say: Any) -> bool:
    """Answer the open evidence decision with PERG's. False when there is nothing it can answer."""
    from kherad.application.automation import open_gate_input
    from kherad.domain.state.keys import Gate, StateKey
    state = service.store.get_state(service.review_id)
    if state.get(StateKey.PENDING_GATE) != Gate.EVIDENCE_HUMAN_REVIEW:
        return False
    target = open_gate_input(state, Gate.EVIDENCE_HUMAN_REVIEW)
    record_id = target.get("target_id")
    phase = "screening" if target.get("target") == "screening" else "eligibility"
    entry = (state.get(target.get("target")) or {}).get(record_id) or {}
    doi = dataset.normalise_doi(((state.get("records") or {}).get(record_id) or entry.get("record_snapshot") or {}).get("doi"))
    labelled = by_doi.get(doi)
    if labelled is None:
        say(f"no PERG label for {record_id} (doi {doi!r}); stopping")
        return False
    decision, reason = perg_decision(labelled, phase, retrieved=entry.get("full_text_available") is not False)
    service.submit(record_id, decision, reason, note=PERG_NOTE)
    return True


def drive(service: Any, sample: dict[str, Any], condition: str, say: Any = print,
          decide_refusals: bool = False) -> dict[str, Any]:
    """Run until the review ends or needs what this evaluation cannot give it."""
    from kherad.application.automation import run_unattended
    from kherad.domain.state.keys import Gate
    by_doi = {dataset.normalise_doi(record["doi"]): record for record in sample["records"]}
    started = time.monotonic()
    answered = ruled = 0
    result = None
    for _ in range(MAX_ROUNDS):
        result = run_unattended(service, on_event=say)
        if result.stopped_at == Gate.EVIDENCE_HUMAN_REVIEW:
            if condition == "perg" and _submit_perg(service, by_doi, say):
                answered += 1
                continue
            if condition == "direct" and _submit_direct(service):
                ruled += 1
                continue
            if decide_refusals and _decide_refused(service, say):
                ruled += 1
                continue
        break
    state = service.store.get_state(service.review_id)
    return {"status": state.get("status"), "stopped_at": result.stopped_at if result else None,
            "reason": result.reason if result else "", "perg_decisions_submitted": answered,
            "rule_decisions": ruled,
            "seconds_this_session": round(time.monotonic() - started)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("name", help="the run's name; running a name again resumes it")
    parser.add_argument("--sample", choices=sorted(dataset.SAMPLES), required=True)
    parser.add_argument("--condition", choices=("ai", "perg", "direct"), required=True)
    parser.add_argument("--models", help="three comma-separated screening and full-text models, replacing the protocol's")
    parser.add_argument("--resume-blocked", metavar="NOTE", help="take a blocked review out of blocked, recording why that is sound")
    parser.add_argument("--until-screened", action="store_true", help="a new review stops once every record is screened")
    parser.add_argument("--continue-past-screening", action="store_true",
                        help="a review created with --until-screened runs on unattended, its screening model in every later role")
    parser.add_argument("--decide-refusals", action="store_true",
                        help="an ai run settles each record a model refused by the protocol's rule, as refusal-rule")
    args = parser.parse_args()
    if args.decide_refusals and args.condition != "ai":
        parser.error("--decide-refusals is for the ai condition; under perg, PERG decides")
    from kherad.infrastructure.config.settings import provide
    from kherad.infrastructure.env import load_env
    load_env(ROOT / ".env")
    # As the workspace does: record which weights a local model name meant.
    provide("KHERAD_RECORD_MODEL_DIGESTS", "1")
    sample = read_sample(args.sample)
    models = [item.strip() for item in args.models.split(",")] if args.models else None
    if models and len(models) != 3:
        parser.error("--models takes exactly three")
    REVIEWS.mkdir(parents=True, exist_ok=True)
    reviews = registry(REVIEWS, reviewer=reviewer_for(args.condition, args.decide_refusals))
    if (REVIEWS / args.name / "review.sqlite3").is_file():
        print(f"resuming {args.name}", flush=True)
        service = reviews.service(args.name)
        if args.resume_blocked:
            service.resume(args.resume_blocked)
        if args.continue_past_screening:
            continue_past_screening(service)
    else:
        service = create(reviews, args.name, sample, args.condition, models, args.until_screened)
    if added := supply(REVIEWS / args.name):
        print(f"{added} supplied PDFs copied into the review's artifacts", flush=True)
    (dataset.OUT / "runs").mkdir(parents=True, exist_ok=True)
    meta = {"name": args.name, "sample": args.sample, "condition": args.condition}
    (dataset.OUT / "runs" / f"{args.name}.json").write_text(json.dumps(meta, indent=1) + "\n", encoding="utf-8")
    outcome = drive(service, sample, args.condition, say=lambda message: print(message, flush=True),
                    decide_refusals=args.decide_refusals)
    print(json.dumps(outcome, indent=1), flush=True)
    if outcome["status"] == "blocked":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
