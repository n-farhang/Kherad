"""The risk-of-bias assessor as it now is, on the same held-out trials as v1 and v3.

    PYTHONPATH=src .venv/bin/python scripts/evaluation/medsr/medsr_rob_current.py run     # the current assessor on the 60 trials
    PYTHONPATH=src .venv/bin/python scripts/evaluation/medsr/medsr_rob_current.py score   # v1, v3 and now, on the trials all three judged
    PYTHONPATH=src .venv/bin/python scripts/evaluation/medsr/medsr_rob_current.py scored-run     # now, on the paper's 30 scored trials
    PYTHONPATH=src .venv/bin/python scripts/evaluation/medsr/medsr_rob_current.py scored-score   # v1, v3 and now on those 30

The paper's main reading is the 30 trials of the five runs given the bench's trials
(``r<review>-gold``), judged by ``risk-of-bias-v1``. The same files are judged again here.
Faults that shaped v3 and the later assessor were found on those trials, so the
current assessor's score there is partly a fit; the held-out 60 are the test.

    PYTHONPATH=src .venv/bin/python scripts/evaluation/medsr/medsr_rob_current.py rob2-fetch   # the bench's RoB 2 trials, fetched again
    PYTHONPATH=src .venv/bin/python scripts/evaluation/medsr/medsr_rob_current.py rob2-run     # the current assessor on those fetched
    PYTHONPATH=src .venv/bin/python scripts/evaluation/medsr/medsr_rob_current.py rob2-score   # RoB 2 against RoB 2

Every other comparison sets Kherad's RoB 2 against the authors' RoB 1.0, two editions
of the tool. 27 trials of five bench reviews (10, 21, 23, 54, 59) were judged by their
Cochrane authors with RoB 2 itself, so on those the comparison is like for like. The
first fetch (``fetchability/``) obtained 4 of them and never tried review 21; they are
fetched again here with the retriever as it now is, into ``rob2-trials/``, the old cache
left as it was. A trial whose only copy is behind access controls stays unread. The
authors judged a result, per outcome where they judged several; the assessor judges the
trial's primary outcome, and the most severe of the authors' judgements of a domain
stands, as the protocol reads the bench.

An earlier reading measured
``risk-of-bias-v3`` (RoB 2's signalling questions) against v1 on 60 held-out
trials: a seeded draw from the unseen reviews (``medsr_rob_prompt.sample``).
The assessor changed after that, after a review of the
phase: a quote check that may raise a
level and never lower it, favourable answers that must be quoted, 5.1 answered
against a ClinicalTrials.gov record or not at all, the guidance's wording for
2.3, and answers that cannot be read flagged. This runs what is now deployed --
the tool, with its checks and its registry reader -- on the same trials, the
same text and the same local model, and scores it the same way.

Decided before anything was scored:

* **Trials.** The 60 of ``medsr_rob_prompt.sample()``; scored on those that v1,
  v3 and now all judged.
* **Reference.** The Cochrane authors' judgements, mapped onto RoB 2's domains as
  the protocol maps them, with every limit it gives them (mostly RoB 1.0).
* **Statistics.** As ``medsr_agreement.report``: exact agreement, weighted
  kappa and AC2 with 95% intervals from 10,000 draws of whole trials, all
  domains and without the one whose question changed, and each domain.
* **Also read.** How many trials had a registry record read, and how many
  assessments the tool would put to a reviewer.

One model is used for every role, as in the scored runs, so no second assessor
runs: the agreement measured is one assessor's.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from medsr import medsr_agreement as agreement  # noqa: E402
from medsr import medsr_dataset as dataset  # noqa: E402
from medsr import medsr_rob_prompt as earlier  # noqa: E402
from medsr import medsr_run as runner  # noqa: E402
from medsr import medsr_score as scorer  # noqa: E402
from medsr import medsr_trials as trials  # noqa: E402

FOLDER = dataset.OUT / "rob-prompt-test"
V1, V3 = "risk-of-bias-v1", "risk-of-bias-v3"


def current_version() -> str:
    from kherad.agents.risk_bias.evaluator import RISK_BIAS_PROMPT_VERSION
    return RISK_BIAS_PROMPT_VERSION


def out_path() -> Path:
    return FOLDER / f"heldout_{current_version().removeprefix('risk-of-bias-')}.jsonl"


def read(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def tool() -> Any:
    """The risk-of-bias tool as a run of this review's protocol builds it, with the deployed registry reader."""
    from kherad.agents.risk_bias import RiskBiasTool
    from kherad.application.composition import build_evaluators, llm_settings_from
    from kherad.infrastructure.env import load_env

    load_env(runner.ROOT / ".env")
    protocol, _ = runner.protocol_for(dataset.read_review(min(earlier.SEEN - {20})), "gold", 0)
    evaluators = build_evaluators(protocol, llm_settings_from(protocol))
    return RiskBiasTool(evaluators.assessor, second=evaluators.second_assessor, registry=evaluators.registry)


def run(sample: list[dict[str, Any]] | None = None, path: Path | None = None) -> None:
    version, path = current_version(), path or out_path()
    sample = earlier.sample() if sample is None else sample
    finished = {(row["review"], row["pmid"]) for row in read(path) if "error" not in row}
    path.parent.mkdir(parents=True, exist_ok=True)
    assess = tool()
    for trial in sample:
        if (trial["review"], trial["pmid"]) in finished:
            continue
        row: dict[str, Any] = {"review": trial["review"], "pmid": trial["pmid"], "prompt": version,
                               "bench": trial["bench"]}
        try:
            state = {"retrieval": {trial["pmid"]: {"artifact_path": trial["path"]}}}
            action = type("Action", (), {"input": {"report_id": trial["pmid"], "frameworks": [trials.RANDOMISED]}})()
            observation = assess.execute(state, action)
            if not observation.success:
                raise RuntimeError(observation.message)
            assessed = observation.result["assessment"]
            row["items"] = {item["domain"]: {key: item.get(key) for key in
                                             ("judgment", "rationale", "evidence_span", "signalling", "verification")}
                            for item in assessed["items"]}
            row.update(needs_reviewer=observation.result.get("needs_human"), uncertainty=observation.uncertainty,
                       registry=(assessed.get("registry") or {}).get("registration"),
                       sources=assessed.get("sources"), truncated=assessed.get("truncated"),
                       digest=hashlib.sha256(Path(trial["path"]).read_bytes()).hexdigest())
        except Exception as exc:
            row["error"] = f"{type(exc).__name__}: {exc}"[:300]
        with path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
        print(f"review {trial['review']} {trial['pmid']}: {row.get('error') or {d: i['judgment'] for d, i in row['items'].items()}}"
              f"{' (registry ' + row['registry'] + ')' if row.get('registry') else ''}", flush=True)


GIVEN_RUNS = tuple(f"r{number}-gold" for number in (32, 36, 64, 78, 88))


def scored_trials() -> list[dict[str, Any]]:
    """The paper's 30: every trial a given run retrieved and the bench judged, with the run's file and its v1 levels."""
    found = []
    for name in GIVEN_RUNS:
        _, review, _, state = scorer.load(name)
        study_of = {str(t["pmid"]): t.get("study name") for t in review.get("trials") or []}
        for pmid, report_id in sorted(trials.retrieved_reports(state).items()):
            bench = trials.bench_domains(review, study_of.get(pmid) or "")
            if not bench:
                continue
            found.append({"review": review["id"] if "id" in review else int(name[1:].split("-")[0]), "pmid": pmid,
                          "path": state["retrieval"][report_id]["artifact_path"],
                          "bench": {domain: entry["judgement"] for domain, entry in bench.items()},
                          "v1": trials.backend_domains((state.get("risk_of_bias") or {}).get(report_id) or {})})
    return found


def scored_path() -> Path:
    return FOLDER / f"scored_{current_version().removeprefix('risk-of-bias-')}.jsonl"


def run_scored() -> None:
    run(scored_trials(), scored_path())


def score_scored(draws: int = agreement.DRAWS) -> dict[str, Any]:
    """v1 as scored, v3, and now, on the 30. v1 is the copy kept with the v3 test (``old``), not the runs' state.

    On 2026-11-13 run r88-gold was reset and four of its trials assessed again with a later
    assessor, so its stored risk of bias is no longer v1's. The copy taken on 2026-11-12,
    before that, is the judgement the paper scored.
    """
    drawn = scored_trials()
    v3 = read(FOLDER / "scored_v3.jsonl")
    v1 = [{"review": r["review"], "pmid": r["pmid"], "bench": r["bench"],
           "items": {d: {"judgment": j} for d, j in (r.get("old") or {}).items()}} for r in v3 if r.get("old")]
    return compare({V1: v1, V3: v3, current_version(): read(scored_path())},
                   {(t["review"], t["pmid"]) for t in drawn}, draws)


ROB2_REVIEWS = (10, 21, 23, 54, 59)
ROB2_DIR = dataset.OUT / "rob2-trials"
_ROB2_DOMAIN = re.compile(r"randomi[sz]ation process|deviations from intended|measurement of the outcome|"
                          r"selection of the reported", re.I)


def rob2_judged() -> list[dict[str, Any]]:
    """Every bench trial whose Cochrane authors judged it with RoB 2, with their judgements on its domains."""
    found = []
    for number in ROB2_REVIEWS:
        review = dataset.read_review(number)
        for trial in review.get("trials") or []:
            study = trial.get("study name") or ""
            entry = next((row for row in review.get(study) or [] if isinstance(row, dict) and row.get("RoB")), None)
            if entry and any(_ROB2_DOMAIN.search(key) for key in entry if key.startswith("Domain")):
                bench = trials.bench_domains(review, study) or {}
                found.append({"review": number, "pmid": str(trial["pmid"]), "study": study,
                              "bench": {domain: value["judgement"] for domain, value in bench.items()}})
    return found


def rob2_fetch() -> None:
    """Fetch each RoB 2 trial's full text with the current retriever, from its PubMed record. Kept once."""
    from dataclasses import asdict

    from kherad.agents.fulltext.retrieval import FullTextRetriever
    from kherad.agents.search.importers import parse_medline
    from kherad.domain.contracts import Action
    from kherad.infrastructure.env import load_env
    load_env(runner.ROOT / ".env")   # the licensed routes are offered only with the deployment's keys, as in a run
    found = read_json(ROB2_DIR / "fetched.json")
    wanted = [t for t in rob2_judged() if t["pmid"] not in found]
    blocks = dataset.fetch_medline([t["pmid"] for t in wanted]) if wanted else {}
    records = {record.pmid: record for record in parse_medline("\n\n".join(blocks.values()), "pubmed")}
    for trial in wanted:
        record = records.get(trial["pmid"])
        if record is None:
            found[trial["pmid"]] = {"review": trial["review"], "available": False, "reason": "not in PubMed"}
        else:
            tool = FullTextRetriever(None, ROB2_DIR / str(trial["review"]))
            entry = tool.execute({"prisma": {}}, Action("retrieve_full_text", "fulltext_retriever", {
                "record_key": trial["pmid"], "record": asdict(record)})).result["state_update"]["retrieval"][trial["pmid"]]
            found[trial["pmid"]] = {"review": trial["review"], "available": bool(entry["available"]),
                                    "path": entry.get("artifact_path"), "source": entry.get("source"),
                                    "reason": entry.get("failure_reason")}
        print(trial["review"], trial["pmid"], found[trial["pmid"]].get("source") or found[trial["pmid"]].get("reason"),
              flush=True)
        ROB2_DIR.mkdir(parents=True, exist_ok=True)
        (ROB2_DIR / "fetched.json").write_text(json.dumps(found, indent=1) + "\n", encoding="utf-8")


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}


#: Full texts the reviewer obtained with their own access, one per trial, named ``<pmid>.pdf`` (or .html,
#: .xml, .txt). The retriever does not work around access controls; a person may supply what they can read.
SUPPLIED = ROB2_DIR / "supplied"


def supplied(pmid: str) -> Path | None:
    return next((path for path in sorted(SUPPLIED.glob(f"{pmid}.*")) if path.suffix in {".pdf", ".html", ".xml", ".txt"}),
                None)


def rob2_trials() -> list[dict[str, Any]]:
    """The RoB 2 trials with a full text: fetched by the retriever, else supplied by the reviewer."""
    fetched = read_json(ROB2_DIR / "fetched.json")
    found = []
    for trial in rob2_judged():
        entry = fetched.get(trial["pmid"]) or {}
        if entry.get("available") and entry.get("path"):
            found.append({**trial, "path": entry["path"], "obtained": f"retrieved ({entry.get('source')})"})
        elif supplied(trial["pmid"]):
            found.append({**trial, "path": str(supplied(trial["pmid"])), "obtained": "supplied by the reviewer"})
    return found


def rob2_path() -> Path:
    return ROB2_DIR / f"judged_{current_version().removeprefix('risk-of-bias-')}.jsonl"


def rob2_score(draws: int = agreement.DRAWS) -> dict[str, Any]:
    """The current assessor against the authors, both with RoB 2, on the trials obtained."""
    drawn = {(t["review"], t["pmid"]) for t in rob2_trials()}
    rows = [row for row in read(rob2_path()) if "error" not in row and (row["review"], row["pmid"]) in drawn]
    found = pairs(rows, {(row["review"], row["pmid"]) for row in rows})
    whole = agreement.report(found, trials.ROB2_DOMAINS, draws=draws)
    fetched = read_json(ROB2_DIR / "fetched.json")
    return {"judged_with_rob2": len(rob2_judged()), "obtained": len(drawn), "assessed": len(rows),
            "not_obtained": {pmid: entry.get("reason") for pmid, entry in fetched.items() if not entry.get("available")},
            "all": whole["all"], "kappa_by_domain": {d: whole["domains"][d]["values"].get("weighted_kappa")
                                                     for d in trials.ROB2_DOMAINS},
            "domains": {d: {k: whole["domains"][d][k] for k in ("judgements", "same", "milder", "stricter", "table")}
                        for d in trials.ROB2_DOMAINS},
            "registry_records": sum(1 for row in rows if row.get("registry")),
            "put_to_a_reviewer": sum(1 for row in rows if row.get("needs_reviewer"))}


def pairs(rows: list[dict[str, Any]], keep: set[tuple[int, str]]) -> list[dict[str, Any]]:
    return [{"trial": (row["review"], row["pmid"]), "pmid": row["pmid"], "domain": domain, "bench": wanted,
             "said": (row["items"].get(domain) or {}).get("judgment")}
            for row in rows if (row["review"], row["pmid"]) in keep for domain, wanted in row["bench"].items()]


def score(draws: int = agreement.DRAWS) -> dict[str, Any]:
    drawn = {(trial["review"], trial["pmid"]) for trial in earlier.sample()}
    return compare({V1: [row for row in read(earlier.OUT) if row.get("prompt") == V1],
                    V3: read(FOLDER / "heldout_v3.jsonl"), current_version(): read(out_path())}, drawn, draws)


def compare(runs: dict[str, list[dict[str, Any]]], drawn: set[tuple[int, str]], draws: int) -> dict[str, Any]:
    """Each version against the bench on the trials every version judged, by ``medsr_agreement``."""
    now = current_version()
    runs = {name: [row for row in rows if "error" not in row and (row["review"], row["pmid"]) in drawn]
            for name, rows in runs.items()}
    every = set.intersection(*({(row["review"], row["pmid"]) for row in rows} for rows in runs.values()))
    report: dict[str, Any] = {"trials": len(every), "reviews": len({review for review, _ in every})}
    for name, rows in runs.items():
        found = pairs(rows, every)
        whole = agreement.report(found, trials.ROB2_DOMAINS, draws=draws)
        report[name] = {
            "all": whole["all"], "without_changed_construct": whole["without_changed_construct"],
            "middle": sum(1 for pair in found if pair["said"] in ("some_concerns", "unclear")),
            "unclear": whole["backend_unclear"],
            "kappa_by_domain": {domain: whole["domains"][domain]["values"].get("weighted_kappa")
                                for domain in trials.ROB2_DOMAINS}}
    latest = [row for row in runs[now] if (row["review"], row["pmid"]) in every]
    report["now_read"] = {"registry_records": sum(1 for row in latest if row.get("registry")),
                          "put_to_a_reviewer": sum(1 for row in latest if row.get("needs_reviewer")),
                          "truncated": sum(1 for row in latest if row.get("truncated")),
                          "unverified_answers": sum(1 for row in latest for item in row["items"].values()
                                                    for answer in (item.get("signalling") or {}).values()
                                                    if answer.get("verified") is False)}
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("command", choices=("run", "score", "scored-run", "scored-score", "rob2-fetch", "rob2-run",
                                            "rob2-score"))
    command = parser.parse_args().command
    if command == "run":
        run()
    elif command == "scored-run":
        run_scored()
    elif command == "rob2-fetch":
        rob2_fetch()
    elif command == "rob2-run":
        run(rob2_trials(), rob2_path())
    else:
        print(json.dumps({"score": score, "scored-score": score_scored, "rob2-score": rob2_score}[command](), indent=1))


if __name__ == "__main__":
    main()
