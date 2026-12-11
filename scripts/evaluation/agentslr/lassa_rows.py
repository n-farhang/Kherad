"""Extract a Lassa run's reports again with the form's repeating groups, and score the rows.

    PYTHONPATH=src .venv/bin/python scripts/evaluation/agentslr/lassa_rows.py run small-perg
    PYTHONPATH=src .venv/bin/python scripts/evaluation/agentslr/lassa_rows.py score small-perg
    PYTHONPATH=src .venv/bin/python scripts/evaluation/agentslr/lassa_rows.py run small-perg --supplied supplied-direct-muse
    PYTHONPATH=src .venv/bin/python scripts/evaluation/agentslr/lassa_rows.py score small-perg --supplied supplied-direct-muse

The form gave one value per field, so a paper that estimated six parameters was
recorded with one. Most of PERG's numbers Muse Glimmer missed under ``small-perg``
were in the text it read, on papers with several parameters. The Lassa protocol now
declares three repeating groups -- parameters, transmission models, outbreaks -- and
the extractor lists every instance of each as its own row (``extraction_schema.groups``).

Every report the run extracted is extracted once more, now, the way the pipeline
would: the current code and reader, the protocol's current form (its fields, their
definitions and the groups), the run's own model settings, which name Muse Glimmer.
Papers PERG recorded numbers from go first, so a run stopped partway has already
answered on them. Nothing in the run's review is written: its papers are read and
its state is copied.

The score is paired on the same extraction, which holds the fields and the rows:

* **fields** -- the rows set aside: what the form without groups gives today.
* **with rows** -- the same extraction with its rows: rows found, flagging (a row's
  type is a flag, ``lassa_score.named_fields``), and the
  stricter row score (``lassa_score.score_rows``): a PERG row matched only when one
  extracted row of its kind states all its numbers, and how many rows of each kind
  each paper got against PERG's count.

Rows found counts a PERG number found anywhere in the extraction, so more rows can
match by chance as well as by finding; the row score is the reading that cannot.

``--supplied`` names a run that read copies a reviewer supplied. The reports PERG
included at full text that the first run did not extract are extracted from those
copies, the same way, and flagging is scored over every report PERG included at full
text, which is the set AgentSLR's published rows are over.
"""
from __future__ import annotations

import argparse
import copy
import json
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from agentslr import lassa_dataset as dataset  # noqa: E402
from agentslr import lassa_score as scorer  # noqa: E402

OUT = dataset.OUT / "rows"
PROTOCOL = dataset.ROOT / "examples" / "lassa_eval_protocol.json"
TABLES = ("parameter", "outbreak")


def form() -> dict[str, Any]:
    """The protocol's extraction form as the pipeline reads it: fields, definitions, groups."""
    from kherad.application.policy import normalise_extraction_schema
    return normalise_extraction_schema(json.loads(PROTOCOL.read_text(encoding="utf-8"))["extraction_schema"])


def labels() -> dict[str, list[dict[str, Any]]]:
    return json.loads((dataset.OUT / "extraction_labels.json").read_text(encoding="utf-8"))


def targets(name: str) -> list[dict[str, Any]]:
    """The run's extracted reports with a readable file, those PERG took numbers from first."""
    _, _, state, _ = scorer.load(name)
    retrieved = state.get("retrieval") or {}
    numbered = {str(row.get("doi")) for table in TABLES for row in labels()[table] if scorer._row_targets(table, row)}
    found = []
    for key in sorted(state.get("extraction") or {}):
        path = (retrieved.get(key) or {}).get("artifact_path")
        if path and Path(path).is_file():
            found.append({"key": key, "path": path, "numbered": key in numbered})
    return sorted(found, key=lambda target: not target["numbered"])


def supplied_targets(name: str, other: str) -> list[dict[str, Any]]:
    """The reports PERG included at full text that ``name`` did not extract, each with the copy ``other`` read."""
    _, sample, state, _ = scorer.load(name)
    extracted, copies = scorer.by_doi(state, "extraction"), scorer.by_doi(scorer.load(other)[2], "retrieval")
    found = []
    for record in sample["records"]:
        doi = dataset.normalise_doi(record["doi"])
        path = (copies.get(doi) or {}).get("artifact_path")
        if scorer.is_fulltext_positive(record) and doi not in extracted and path and Path(path).is_file():
            found.append({"key": doi, "path": path, "numbered": True})
    return found


def done(name: str) -> list[dict[str, Any]]:
    path = OUT / f"{name}.jsonl"
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()] \
        if path.is_file() else []


def run(name: str, other: str | None = None) -> None:
    from kherad.agents.extraction.tool import ExtractionTool
    from kherad.application.composition import build_evaluators, llm_settings_from
    from kherad.domain.contracts import Action
    from kherad.infrastructure.env import load_env

    load_env(dataset.ROOT / ".env")
    _, _, state, _ = scorer.load(name)
    config = state["review_config"]
    evaluators = build_evaluators(config, llm_settings_from(config))
    tool = ExtractionTool(evaluators.extractor, model_version=evaluators.model_version)
    schema = form()
    out = f"{name}+{other}" if other else name
    finished = {row["key"] for row in done(out) if row.get("ok")}
    versions = {row["model_version"] for row in done(name) if row.get("ok")}
    OUT.mkdir(parents=True, exist_ok=True)
    for target in supplied_targets(name, other) if other else targets(name):
        if target["key"] in finished:
            continue
        observation = tool.execute(state, Action("extract", "structured_extraction", {
            "report_id": target["key"], "artifact_path": target["path"], "schema": schema["fields"],
            "definitions": schema.get("definitions") or {}, "groups": schema.get("groups") or {}}))
        payload = (observation.result or {}).get("state_update", {}).get("extraction", {}).get(target["key"])
        row = {"run": name, "key": target["key"], "numbered": target["numbered"],
               "ok": observation.success and payload is not None, "message": observation.message,
               "model_version": (payload or {}).get("model_version") or evaluators.model_version, "payload": payload}
        if other and row["ok"] and row["model_version"] not in versions:
            # Two versions are not mixed: the report is kept as not extracted, and the run stops.
            row.update(ok=False, message=f"extracted under {row['model_version']}, not {sorted(versions)}")
        with (OUT / f"{out}.jsonl").open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
        rows = {group: len(items) for group, items in ((payload or {}).get("rows") or {}).items()}
        print(f"{out} {target['key'][:40]}: {'ok ' + json.dumps(rows) if row['ok'] else row['message']}", flush=True)
        if other and not row["ok"]:
            break


def _scores(state: dict[str, Any], sample: dict[str, Any], gold: dict[str, Any]) -> dict[str, Any]:
    extraction = scorer.score_extraction(state, gold)
    flagging = scorer.score_flagging(state, sample, gold)
    agentslr = scorer.score_flagging_agentslr(state, sample, gold)
    return {"rows_found": {table: [extraction[table]["numbers_found"], extraction[table]["rows_with_numbers"]]
                           for table in TABLES},
            "flagging_f1": {table: flagging[table].get("macro_f1") for table in flagging},
            "flagging_agentslr": {table: [agentslr[table][key] for key in (
                ("precision", "recall", "f1") if table == "parameter" else
                ("macro_precision", "macro_recall", "macro_f1"))] for table in agentslr},
            "rows": scorer.score_rows(state, gold)}


def score(name: str) -> dict[str, Any]:
    """The run as it was, and on the re-extracted reports: fields alone, and fields with rows."""
    _, sample, state, _ = scorer.load(name)
    gold = labels()
    new = {row["key"]: row["payload"] for row in done(name) if row.get("ok")}
    report: dict[str, Any] = {"run": name, "reports": len(new),
                              "model_version": sorted({row["model_version"] for row in done(name) if row.get("ok")}),
                              "as_run": _scores(state, sample, gold)}
    for reading in ("fields", "with_rows"):
        copied = copy.deepcopy(state)
        for key, payload in new.items():
            copied["extraction"][key] = payload if reading == "with_rows" else {
                item: value for item, value in payload.items() if item != "rows"}
        report[reading] = _scores(copied, sample, gold)
    return report


FLAGS = ("Transmission model type", "Outbreak country")


def without_flags(payload: dict[str, Any]) -> dict[str, Any]:
    """An extraction with its model and outbreak flag fields emptied, in the fields and in every row."""
    rows = {group: [{cell: value for cell, value in row.items() if cell not in FLAGS} for row in items]
            for group, items in (payload.get("rows") or {}).items()}
    return {**payload, "fields": [field for field in payload.get("fields") or [] if field.get("field") not in FLAGS],
            "rows": rows}


def state_with(name: str, other: str, reading: str = "fields") -> tuple[dict[str, Any], dict[str, Any]]:
    """A copy of ``name``'s state holding the new extraction of every report, the supplied ones too, and its sample."""
    _, sample, state, _ = scorer.load(name)
    new = {row["key"]: row["payload"] for out in (name, f"{name}+{other}") for row in done(out) if row.get("ok")}
    votes = {**scorer.by_doi(scorer.load(other)[2], "fulltext_eligibility"), **scorer.by_doi(state, "fulltext_eligibility")}
    copied = copy.deepcopy(state)
    for key, payload in new.items():
        entry = payload if reading == "with_rows" else {item: value for item, value in payload.items() if item != "rows"}
        if reading == "fields_own_vote" and not scorer.agents_include(votes.get(key) or {}):
            entry = without_flags(entry)
        copied["extraction"][key] = entry
    return copied, sample


def every_include(name: str, other: str) -> dict[str, Any]:
    """Flagging over every report PERG included at full text, the missing ones extracted from supplied copies.

    ``fields`` is the extraction with its rows set aside and ``with_rows`` the same extraction whole.
    ``fields_own_vote`` leaves a report unflagged for models and outbreaks where Kherad's own full-text
    vote did not include it, as AgentSLR's pipeline extracts those two only where its own screening did.
    """
    new = {row["key"]: row["payload"] for out in (name, f"{name}+{other}") for row in done(out) if row.get("ok")}
    report: dict[str, Any] = {"run": name, "supplied": other, "reports": len(new),
                              "from_supplied_copies": sorted(row["key"] for row in done(f"{name}+{other}") if row.get("ok")),
                              "model_version": sorted({row["model_version"] for out in (name, f"{name}+{other}")
                                                       for row in done(out) if row.get("ok")})}
    for reading in ("fields", "with_rows", "fields_own_vote"):
        copied, sample = state_with(name, other, reading)
        scored = scorer.score_flagging_agentslr(copied, sample, labels(), every_include=True)
        report[reading] = {table: {key: value for key, value in scored[table].items()
                                   if key in ("scored", "reports", "rows", "positives", "table", "precision", "recall", "f1",
                                              "macro_precision", "macro_recall", "macro_f1")} for table in scored}
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("command", choices=("list", "run", "score"))
    parser.add_argument("runs", nargs="*", default=["small-perg"])
    parser.add_argument("--supplied", help="a run that read supplied copies of the reports the first did not extract")
    args = parser.parse_args()
    for name in args.runs:
        if args.command == "list":
            found = supplied_targets(name, args.supplied) if args.supplied else targets(name)
            print(name, len(found), "reports,", sum(target["numbered"] for target in found), "with PERG numbers")
            print("\n".join(f"  {target['key']}  {target['path']}" for target in found) if args.supplied else "", end="")
        elif args.command == "run":
            run(name, args.supplied)
        else:
            print(json.dumps(every_include(name, args.supplied) if args.supplied else score(name), indent=1))


if __name__ == "__main__":
    main()
