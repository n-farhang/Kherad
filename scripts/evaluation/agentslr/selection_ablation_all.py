"""Every decision rule in every study-selection condition, with the counts behind each score.

    PYTHONPATH=src .venv/bin/python scripts/evaluation/agentslr/selection_ablation_all.py [--json FILE]

Runs ``selection_ablation.py`` once per benchmark, condition and rule with the paper's own
scoring commands, and prints for each: macro precision, recall and F1, the experts' inclusions
retained, the false inclusions and the include-class precision. Then, from the same stored
runs, how often a quotation failed the check and how often the round of argument ran and
changed the outcome. No model is called and no review is written.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from agentslr import lassa_score as scorer  # noqa: E402

REFERENCE = HERE.parents[2] / "data" / "reference"
SLOTS = scorer.SLOTS
SINGLE = ("assessor_a", "assessor_b", "assessor_c")
UNCHECKED = ("unanimous_unchecked", "assessor_a_unchecked")
FULL_TEXT = ("deployed", "majority", "deliberated", "unanimous_independent", *SINGLE, *UNCHECKED)
#: Per condition: the rules scored, and the key of the scorer's output that holds the result.
CONDITIONS: dict[str, tuple[tuple[str, ...], str]] = {
    "a": (("deployed", "majority", "deliberated", *SINGLE), "screening"),
    "b": (FULL_TEXT, "two_stage_over_all"),
    "c": (FULL_TEXT, "fulltext_on_expert_abstracts"),
    "d": ((*FULL_TEXT, "deployed+reweighted", "unanimous_independent+reweighted"), "direct_fulltext"),
}
#: The paper's scoring command for each benchmark and condition.
COMMANDS: dict[str, dict[str, list[str]]] = {
    "lassa": {
        "a": ["small-ai-r2", "--rest", "rest-ai"],
        "b": ["--two-stage-screened", "rest-ai", "small-ai-r2", "--two-stage-read", "small-ai-r2", "small-direct-muse",
              "forwarded-direct", "--two-stage-copies", "supplied-direct-muse", "supplied-later-direct-muse", "--drop-unread"],
        "c": ["score-supplied", "small-perg", "supplied-direct-muse", "supplied-later-direct-muse", "--drop-unread"],
        "d": ["score-supplied", "small-direct-muse", "supplied-direct-muse", "supplied-later-direct-muse", "--drop-unread"]},
    "marburg": {
        "a": ["score", "full-screen"],
        "b": ["score", "--two-stage-screened", "full-screen", "--two-stage-read", "small-ai", "small-direct", "forwarded-direct",
              "--two-stage-copies", "supplied-direct", "--drop-unread"],
        "c": ["score-supplied", "small-perg", "supplied-direct", "--drop-unread"],
        "d": ["score-supplied", "small-direct", "supplied-direct", "--drop-unread"]},
    "nipah": {
        "a": ["score", "full-screen"],
        "b": ["score", "--two-stage-screened", "full-screen", "--two-stage-read", "small-ai", "small-direct", "forwarded-direct",
              "--two-stage-copies", "supplied-direct", "supplied-direct-excluded", "--drop-unread"],
        "c": ["score-supplied", "small-perg", "supplied-direct", "supplied-direct-excluded", "--drop-unread"],
        "d": ["score-supplied", "small-direct", "supplied-direct", "supplied-direct-excluded", "--drop-unread"]},
    "sars": {
        "a": ["score", "full-screen"],
        "b": ["score", "--two-stage-screened", "full-screen", "--two-stage-read", "small-direct", "forwarded-direct",
              "--two-stage-copies", "supplied-direct", "supplied-direct-excluded", "--drop-unread"],
        "c": ["score-supplied", "small-perg", "supplied-direct", "supplied-direct-excluded", "--drop-unread"],
        "d": ["score-supplied", "small-direct", "supplied-direct", "supplied-direct-excluded", "--drop-unread"]},
}
#: The run that read, at full text, the records only the votes after the argument send on. Read for that rule alone,
#: so every other rule is scored on the runs it was scored on before.
ARGUED_RUN = "forwarded-argued-direct"
#: The runs whose stored votes are counted for the quotation check and the round of argument.
COUNTED: dict[str, dict[str, list[str]]] = {
    "lassa": {"screening": ["small-ai-r2", "rest-ai"], "fulltext_eligibility": ["small-perg"]},
    "marburg": {"screening": ["full-screen"], "fulltext_eligibility": ["small-perg"]},
    "nipah": {"screening": ["full-screen"], "fulltext_eligibility": ["small-perg"]},
    "sars": {"screening": ["full-screen"], "fulltext_eligibility": ["small-perg"]},
}


def _result(output: dict[str, Any], key: str) -> dict[str, Any]:
    """The scored block: at the top level, or under the one run the command scored."""
    if key in output:
        return output[key]
    for value in output.values():
        if isinstance(value, dict) and (key in value or "screening_all_records" in value):
            return value.get("screening_all_records") or value[key]
    raise KeyError(key)


def score(bench: str, condition: str, rule: str) -> dict[str, Any]:
    """One rule in one condition: the scorer's measures and the counts under them."""
    arguments = list(COMMANDS[bench][condition])
    if rule == "deliberated" and condition == "b":
        arguments.insert(arguments.index("forwarded-direct") + 1, ARGUED_RUN)
    command = [sys.executable, str(HERE / "selection_ablation.py"), bench, rule, "--", *arguments]
    done = subprocess.run(command, capture_output=True, text=True, check=True)
    block = _result(json.loads(done.stdout), CONDITIONS[condition][1])
    table = block["table"]
    return {"macro_precision": block["macro_precision"], "macro_recall": block["macro_recall"],
            "macro_f1": block["macro_f1"], "retained": int(table["tp"]), "inclusions": block["positives"],
            "false_inclusions": int(table["fp"]), "include_precision": block["precision"], "scored": block["scored"]}


def _positions(entry: dict[str, Any], which: str) -> list[str | None]:
    return [item.get("decision") for item in (entry.get("deliberation") or {}).get(which) or []]


def counts(bench: str, collection: str) -> dict[str, Any]:
    """Quotations not found among the independent votes, and what the round of argument changed."""
    scorer.REVIEWS = REFERENCE / f"{bench}-v1" / "reviews"
    entries: dict[str, dict[str, Any]] = {}
    for run in COUNTED[bench][collection]:
        entries.update(scorer.by_doi(scorer.state_of(run), collection))
    quoted = [item for entry in entries.values() for slot in SLOTS
              for item in (entry.get(slot) or {}).get("criterion_judgements") or [] if item.get("quote")]
    missing = sum(1 for item in quoted if not item.get("grounded"))
    voted = [entry for entry in entries.values() if all((entry.get(slot) or {}).get("decision") for slot in SLOTS)]
    one_missing = sum(1 for entry in voted if any(
        item.get("quote") and not item.get("grounded")
        for slot in SLOTS for item in (entry.get(slot) or {}).get("criterion_judgements") or []))
    argued = [entry for entry in voted if len(_positions(entry, "positions")) == 3]
    changed = {needed: sum(1 for entry in argued
                           if (_positions(entry, "independent_positions").count("exclude") >= needed)
                           != (_positions(entry, "positions").count("exclude") >= needed)) for needed in (2, 3)}
    return {"records_voted": len(voted), "judgments_quoted": len(quoted), "quotations_not_found": missing,
            "share_not_found": round(missing / len(quoted), 4) if quoted else None,
            "records_with_a_quotation_not_found": one_missing, "records_argued": len(argued),
            "majority_exclusion_changed_by_argument": changed[2], "unanimous_exclusion_changed_by_argument": changed[3]}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--json", type=Path, help="also write the results here")
    args = parser.parse_args()
    results: dict[str, Any] = {"scores": {}, "counts": {}}
    for bench in COMMANDS:
        for condition, (rules, _) in CONDITIONS.items():
            for rule in rules:
                row = score(bench, condition, rule)
                results["scores"].setdefault(condition, {}).setdefault(rule, {})[bench] = row
                print(condition, rule, bench, json.dumps(row), flush=True)
        results["counts"][bench] = {collection: counts(bench, collection) for collection in COUNTED[bench]}
        print("counts", bench, json.dumps(results["counts"][bench]), flush=True)
    if args.json:
        args.json.write_text(json.dumps(results, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
