"""Test one change to the risk-of-bias prompt on trials it was not written from.

    PYTHONPATH=src .venv/bin/python scripts/evaluation/medsr/medsr_rob_prompt.py run      # both prompts on every held-out trial
    PYTHONPATH=src .venv/bin/python scripts/evaluation/medsr/medsr_rob_prompt.py score    # read what has been run

``risk-of-bias-v2`` added one piece, ``unread_documents`` (``PIECE_TEXT`` below): a
registration or protocol a report only names is not evidence of what it says. It was
written after reading the selective-reporting judgements of the 30 trials of the five
scored reviews, so those trials cannot test it. This runs the assessor twice, with and
without that piece, on the same text of other bench trials: a seeded draw of 60 from the
123 trials of the 44 unseen reviews that were fetched when the reviews were drawn and
that the bench judges for selective reporting. An assessment takes about 90 seconds on
the local model, so 60 trials is three hours and all of them six; the number was fixed
before any was scored. Nothing else of the pipeline runs: the assessor, and the tool's
check that each quote is in the paper.

The test found the piece did not lower the fault, and the prompt went back to
``risk-of-bias-v1``; the piece's text is held here so the test stays runnable, put into
the sent prompt where v2 had it, after the rules.

What is read, decided before the run:

* **The fault.** Of the trials whose selective reporting the bench does not call low, the
  share the assessor calls low. The piece is meant to lower it.
* **The cost.** Of the trials the bench calls low, the share the assessor also calls low.
  The piece will lower this too, since "unclear" is not low; how far is the price.
* **Agreement** on selective reporting, as scripts/evaluation/medsr/medsr_agreement.py reads it.
* **The other domains.** The piece names no domain, so it may move them. The share of
  judgements that keep their level, beside the 87% the assessor repeats of its own.

The reference is the Cochrane authors' judgement, with every limit the protocol gives it.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from medsr import medsr_agreement as agreement  # noqa: E402
from medsr import medsr_dataset as dataset  # noqa: E402
from medsr import medsr_run as runner  # noqa: E402
from medsr import medsr_trials as trials  # noqa: E402

FETCHED = dataset.OUT / "fetchability"
OUT = dataset.OUT / "rob-prompt-test" / "judgements.jsonl"
#: The reviews the piece was written from, and the smoke review.
SEEN = frozenset({20, 32, 36, 64, 78, 88})
WITHOUT, WITH = "risk-of-bias-v1", "risk-of-bias-v2"
PIECE = "unread_documents"
#: The piece as risk-of-bias-v2 sent it, one folded paragraph.
PIECE_TEXT = ("A document the report only names -- a trial registration, a protocol, a supplement, an earlier "
              "paper -- is not evidence of what that document says, because you were not given it. Where a "
              "judgment depends on comparing the report with such a document, the judgment is 'unclear' unless "
              "the report itself shows the answer: it shows a problem when something its own methods say was "
              "measured or planned has no result, and that is at least some_concerns.")
TARGET = "reporting"
SAMPLE, SEED = 60, 20261109


def held_out() -> list[dict[str, Any]]:
    """Every fetched trial of an unseen review that the bench judges for selective reporting."""
    found = []
    for folder in sorted((path for path in FETCHED.iterdir() if path.is_dir()), key=lambda path: int(path.name)):
        if int(folder.name) in SEEN:
            continue
        review = dataset.read_review(int(folder.name))
        for trial in review["trials"]:
            pmid = str(trial["pmid"])
            path = next((item for item in sorted(folder.glob(f"{pmid}.*")) if item.suffix != ".md"), None)
            bench = trials.bench_domains(review, trial.get("study name") or "")
            if path is not None and bench and TARGET in bench:
                found.append({"review": int(folder.name), "pmid": pmid, "path": str(path),
                              "bench": {domain: entry["judgement"] for domain, entry in bench.items()}})
    return found


def sample() -> list[dict[str, Any]]:
    """The trials the test is made on: drawn once, by seed, before anything was scored."""
    return random.Random(SEED).sample(held_out(), SAMPLE)


def assessors() -> dict[str, Any]:
    """The assessor of the scored runs, as it is and with the tested piece put into what it sends."""
    from kherad.agents.risk_bias.evaluator import PROMPTS
    from kherad.application.composition import build_evaluators, llm_settings_from
    from kherad.infrastructure.env import load_env

    load_env(runner.ROOT / ".env")
    protocol, _ = runner.protocol_for(dataset.read_review(min(SEEN - {20})), "gold", 0)
    current = build_evaluators(protocol, llm_settings_from(protocol)).assessor
    tested = build_evaluators(protocol, llm_settings_from(protocol)).assessor
    rules, send = PROMPTS.text("rules") + "\n", tested.client.complete_json

    def with_piece(system: str, user: str) -> Any:
        if system.count(rules) != 1:
            raise RuntimeError("the rules piece is not in the prompt once: nowhere to put the tested piece")
        return send(system.replace(rules, rules + PIECE_TEXT + "\n"), user)

    tested.client.complete_json = with_piece
    return {WITHOUT: current, WITH: tested}


def done() -> list[dict[str, Any]]:
    if not OUT.is_file():
        return []
    return [json.loads(line) for line in OUT.read_text(encoding="utf-8").splitlines() if line.strip()]


def run() -> None:
    from kherad.agents.risk_bias.tool import FRAMEWORKS_BY_NAME, _checked
    from kherad.infrastructure.documents import read_document

    framework = FRAMEWORKS_BY_NAME[trials.RANDOMISED]
    finished = {(row["review"], row["pmid"], row["prompt"]) for row in done() if "error" not in row}
    OUT.parent.mkdir(parents=True, exist_ok=True)
    judges = assessors()
    for trial in sample():
        try:
            text = read_document(trial["path"])
        except Exception as exc:  # a paper that cannot be read is named, once, and the run goes on
            print(f"review {trial['review']} {trial['pmid']}: not read: {type(exc).__name__}: {exc}"[:200], flush=True)
            continue
        digest = hashlib.sha256(Path(trial["path"]).read_bytes()).hexdigest()
        for prompt, judge in judges.items():
            if (trial["review"], trial["pmid"], prompt) in finished:
                continue
            row = {"review": trial["review"], "pmid": trial["pmid"], "prompt": prompt, "bench": trial["bench"]}
            try:
                items = _checked(judge(text, framework, trial["pmid"], digest), text, [])["items"]
                row["items"] = {item["domain"]: {key: item.get(key) for key in ("judgment", "rationale", "evidence_span")}
                                for item in items}
            except Exception as exc:
                row["error"] = f"{type(exc).__name__}: {exc}"[:300]
            with OUT.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
            print(f"review {trial['review']} {trial['pmid']} {prompt}: "
                  f"{row.get('error') or row['items'].get(TARGET, {}).get('judgment')}", flush=True)


def pairs_of(rows: list[dict[str, Any]], prompt: str, both: set[tuple[int, str]]) -> list[dict[str, Any]]:
    return [{"trial": (row["review"], row["pmid"]), "pmid": row["pmid"], "domain": domain, "bench": wanted,
             "said": (row["items"].get(domain) or {}).get("judgment")}
            for row in rows if row["prompt"] == prompt and (row["review"], row["pmid"]) in both
            for domain, wanted in row["bench"].items()]


def score(rows: list[dict[str, Any]], drawn: set[tuple[int, str]], draws: int = agreement.DRAWS) -> dict[str, Any]:
    """Each prompt against the bench over the drawn trials both prompts judged, and one prompt against the other."""
    rows = [row for row in rows if "error" not in row and (row["review"], row["pmid"]) in drawn]
    judged = {prompt: {(row["review"], row["pmid"]) for row in rows if row["prompt"] == prompt} for prompt in (WITHOUT, WITH)}
    both = judged[WITHOUT] & judged[WITH]
    report: dict[str, Any] = {"trials": len(both), "reviews": len({review for review, _ in both})}
    said: dict[str, dict[tuple[Any, str], str | None]] = {}
    for prompt in (WITHOUT, WITH):
        pairs = pairs_of(rows, prompt, both)
        said[prompt] = {(pair["trial"], pair["domain"]): pair["said"] for pair in pairs}
        target = [pair for pair in pairs if pair["domain"] == TARGET and pair["said"] in agreement.LEVEL]
        concern = [pair for pair in target if pair["bench"] != "low"]
        clear = [pair for pair in target if pair["bench"] == "low"]
        whole = agreement.report(pairs, trials.ROB2_DOMAINS, draws=draws)
        report[prompt] = {
            "called_low_where_bench_has_a_concern": [sum(pair["said"] == "low" for pair in concern), len(concern)],
            "called_low_where_bench_says_low": [sum(pair["said"] == "low" for pair in clear), len(clear)],
            "said": {name: sum(pair["said"] == name for pair in target) for name in ("low", "some_concerns", "unclear", "high")},
            TARGET: whole["domains"][TARGET], "all": whole["all"]}
    kept: dict[str, list[int]] = {}
    for key, first in said[WITHOUT].items():
        second = said[WITH].get(key)
        if first in agreement.LEVEL and second in agreement.LEVEL:
            slot = kept.setdefault(key[1], [0, 0])
            slot[0] += agreement.LEVEL[first] == agreement.LEVEL[second]
            slot[1] += 1
    report["kept_its_level"] = kept
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("command", choices=("run", "score", "list"))
    command = parser.parse_args().command
    if command == "run":
        run()
    elif command == "list":
        found = held_out()
        print(len(found), "trials of", len({trial["review"] for trial in found}), "reviews;", SAMPLE, "drawn")
    else:
        print(json.dumps(score(done(), {(trial["review"], trial["pmid"]) for trial in sample()}), indent=1))


if __name__ == "__main__":
    main()
