"""Replay title/abstract screening on the reference set, and score runs against its labels.

    PYTHONPATH=src .venv/bin/python scripts/evaluation/screening/screening_score.py replay NAME [--overrides FILE] [--no-deliberation]
    PYTHONPATH=src .venv/bin/python scripts/evaluation/screening/screening_score.py score baseline NAME [--split dev|test|all]

The paper does not report this measurement; the AgentSLR scorer
(scripts/evaluation/agentslr/lassa_score.py) imports its scoring functions.

``replay`` runs today's screening -- three screeners from ``.env``, the tool, the
protocol's automated rule -- on every record of the reference review
(scripts/evaluation/screening/screening_reference.py), keeping each vote, one record at a time, in
data/reference/screening-v1/runs/NAME.json. A model call can take minutes, so a
replay resumes where it stopped, and refuses to resume under another protocol
or model: a run is one configuration. ``--overrides`` is a JSON object with
``fulltext_only_criteria`` and/or ``core_criteria``, validated as a protocol
save validates them. ``baseline`` is not a replay: it is the source reviews'
own stored votes, the prompt that no longer exists in the code.

``score`` treats screening as a diagnostic test (STARD 2015) of one question --
should this record be read in full? -- against a reference standard:

* The **reference** is the labellers' decision of record: two people voting
  independently, then agreeing or resolving. A record they send on (include,
  or uncertain: the abstract cannot settle it) is a positive; exclude is a
  negative. ``--reference NAME`` scores against one labeller's votes instead,
  as an interim reference, and the report says so.
* The **index test** forwards what the pipeline's automated rule would send to
  full text.
* From the 2x2 table: **recall** (sensitivity) first, since a record excluded
  here is never read again; then specificity, precision, the share forwarded,
  and **WSS** at the run's own recall (Cohen et al. 2006; Kusa et al. 2023).
* The sample is stratified, so every estimate is weighted back to the frame
  by inverse sampling fractions recomputed for the records actually scored
  (Begg and Greenes 1983), with a stratified bootstrap 95% interval; raw
  counts are shown beside them with Wilson intervals.
* Settings chosen by looking at scores are chosen on ``--split dev``; the
  claim is made once, on ``--split test``. The split is fixed by a seed,
  half of each stratum each side.
* The labellers' agreement is Cohen's kappa, on the three labels and on the
  forward/exclude question.
* Runs scored together are **paired**: compared on the records every one of
  them decided, with recall compared by an exact McNemar test on the
  positives the two runs decide differently.
"""
from __future__ import annotations

import argparse
import json
import math
import random
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from screening import screening_reference as reference  # noqa: E402

RUNS = reference.OUT / "runs"
FORWARD_LABELS = {"include", "uncertain"}
SPLIT_SEED = reference.SEED + 1
BOOTSTRAP = 2000


# ---------------------------------------------------------------- the design

def split(items: list[dict[str, Any]], seed: int = SPLIT_SEED) -> dict[str, str]:
    """``{record_key: "dev" | "test"}``: half of each stratum each side, fixed by the seed."""
    rng = random.Random(seed)
    assigned: dict[str, str] = {}
    for name in sorted({item["stratum"] for item in items}):
        keys = sorted(item["record_key"] for item in items if item["stratum"] == name)
        rng.shuffle(keys)
        for n, key in enumerate(keys):
            assigned[key] = "dev" if n % 2 == 0 else "test"
    return assigned


def joined(labels: dict[str, Any], run: dict[str, Any], *, reference_from: str = "consensus",
           part: str = "all") -> list[dict[str, Any]]:
    """One row per record with a reference label and the run's decision, in the chosen part of the split.

    Each row's weight is its stratum's population over the rows scored from
    that stratum, so a stratum half labelled, or half in the split, still
    stands for all of itself.
    """
    sides = split(labels["items"])
    rows = []
    for item in labels["items"]:
        if part != "all" and sides[item["record_key"]] != part:
            continue
        label = (item.get("reference") or {}) if reference_from == "consensus" \
            else (item.get("labels") or {}).get(reference_from) or {}
        outcome = (run.get("records") or {}).get(item["record_key"]) or {}
        if not label.get("decision") or not outcome.get("decision"):
            continue
        rows.append({"record_key": item["record_key"], "title": item.get("title"), "stratum": item["stratum"],
                     "label": label["decision"], "positive": label["decision"] in FORWARD_LABELS,
                     "forwarded": outcome["decision"] != "exclude", "outcome": outcome})
    scored = {name: sum(1 for row in rows if row["stratum"] == name) for name in labels["design"]}
    for row in rows:
        row["weight"] = labels["design"][row["stratum"]]["population"] / scored[row["stratum"]]
    return rows


# ------------------------------------------------------------------ measures

def wilson(successes: int, total: int, z: float = 1.96) -> tuple[float, float] | None:
    """The Wilson score interval for a proportion; None for an empty denominator."""
    if total == 0:
        return None
    p = successes / total
    centre = (p + z * z / (2 * total)) / (1 + z * z / total)
    half = z * math.sqrt(p * (1 - p) / total + z * z / (4 * total * total)) / (1 + z * z / total)
    return round(max(0.0, centre - half), 3), round(min(1.0, centre + half), 3)


def table(rows: list[dict[str, Any]], weighted: bool) -> dict[str, float]:
    """The 2x2 table: true and false positives and negatives, counted or weighted to the frame."""
    cells = {"tp": 0.0, "fn": 0.0, "fp": 0.0, "tn": 0.0}
    for row in rows:
        cell = ("tp" if row["forwarded"] else "fn") if row["positive"] else ("fp" if row["forwarded"] else "tn")
        cells[cell] += row["weight"] if weighted else 1
    return cells


def measures(cells: dict[str, float]) -> dict[str, float | None]:
    """Recall, specificity, precision, share forwarded and WSS from a 2x2 table."""
    tp, fn, fp, tn = cells["tp"], cells["fn"], cells["fp"], cells["tn"]
    total = tp + fn + fp + tn

    def ratio(a: float, b: float) -> float | None:
        return a / b if b else None
    recall = ratio(tp, tp + fn)
    return {"recall": recall, "specificity": ratio(tn, tn + fp), "precision": ratio(tp, tp + fp),
            "forwarded": ratio(tp + fp, total),
            # Work saved over sampling at the run's own recall: the share it spares
            # from full-text reading, less what random sampling would spare for the
            # same recall (Cohen et al. 2006; as defined for a fixed operating point
            # by Kusa et al. 2023).
            "wss": (tn + fn) / total - (1 - recall) if total and recall is not None else None}


def bootstrap(rows: list[dict[str, Any]], reps: int = BOOTSTRAP, seed: int = SPLIT_SEED) -> dict[str, Any]:
    """Percentile 95% intervals for the weighted measures, resampling rows within each stratum."""
    rng = random.Random(seed)
    strata: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        strata.setdefault(row["stratum"], []).append(row)
    draws: dict[str, list[float]] = {}
    for _ in range(reps):
        sample = [rng.choice(members) for members in strata.values() for _ in members]
        for name, value in measures(table(sample, weighted=True)).items():
            if value is not None:
                draws.setdefault(name, []).append(value)
    intervals = {}
    for name, values in draws.items():
        values.sort()
        intervals[name] = (round(values[int(0.025 * (len(values) - 1))], 3),
                           round(values[int(0.975 * (len(values) - 1))], 3))
    return intervals


def kappa(pairs: list[tuple[str, str]]) -> float | None:
    """Cohen's kappa for two raters' labels on the same items."""
    if not pairs:
        return None
    categories = sorted({label for pair in pairs for label in pair})
    observed = sum(a == b for a, b in pairs) / len(pairs)
    expected = sum((sum(a == c for a, _ in pairs) / len(pairs)) * (sum(b == c for _, b in pairs) / len(pairs))
                   for c in categories)
    return round((observed - expected) / (1 - expected), 3) if expected < 1 else 1.0


def agreement(labels: dict[str, Any]) -> dict[str, Any]:
    """How far the labellers agreed, on records both labelled, before any disagreement was resolved."""
    names = sorted({name for item in labels["items"] for name in (item.get("labels") or {})})
    if len(names) < 2:
        return {"labellers": names, "both": 0, "kappa": None, "kappa_forward": None}
    first, second = names[:2]
    pairs = [(item["labels"][first]["decision"], item["labels"][second]["decision"]) for item in labels["items"]
             if first in (item.get("labels") or {}) and second in (item.get("labels") or {})]
    forward = [(a in FORWARD_LABELS and "forward" or "exclude", b in FORWARD_LABELS and "forward" or "exclude")
               for a, b in pairs]
    return {"labellers": [first, second], "both": len(pairs), "kappa": kappa(pairs), "kappa_forward": kappa(forward)}


def _vote_shape(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """What the votes looked like: decisions, unanimity, and per-criterion agreement where there is any."""
    decisions = [vote.get("decision") for row in rows for vote in row["outcome"].get("votes") or []]
    unanimous = [row for row in rows if len({v.get("decision") for v in row["outcome"].get("votes") or []}) == 1]
    agreed = compared = 0
    for row in rows:
        votes = row["outcome"].get("votes") or []
        judged = [{j.get("id"): j.get("judgement") for j in (vote.get("criterion_judgements") or [])} for vote in votes]
        if len(judged) != 3 or not all(judged):
            continue
        for key in set(judged[0]) & set(judged[1]) & set(judged[2]):
            compared += 1
            agreed += len({judged[0][key], judged[1][key], judged[2][key]}) == 1
    return {"share": {d: round(decisions.count(d) / len(decisions), 3) for d in ("include", "uncertain", "exclude")}
            if decisions else {},
            "unanimous": round(len(unanimous) / len(rows), 3) if rows else None,
            "criterion_agreement": round(agreed / compared, 3) if compared else None,
            "absence_exclusions": sum(1 for row in rows for vote in row["outcome"].get("votes") or []
                                      if vote.get("absence_exclusion"))}


def score(labels: dict[str, Any], run: dict[str, Any], *, reference_from: str = "consensus",
          part: str = "all") -> dict[str, Any]:
    """The run against the reference, in one part of the split."""
    rows = joined(labels, run, reference_from=reference_from, part=part)
    raw = table(rows, weighted=False)
    frame = sum(entry["population"] for entry in labels["design"].values())
    weighted = measures(table(rows, weighted=True))
    return {
        "run": run.get("name"), "reference": reference_from, "split": part, "scored": len(rows),
        "positives": int(raw["tp"] + raw["fn"]), "table": raw,
        "raw": {"recall": wilson(int(raw["tp"]), int(raw["tp"] + raw["fn"])),
                "specificity": wilson(int(raw["tn"]), int(raw["tn"] + raw["fp"])),
                "precision": wilson(int(raw["tp"]), int(raw["tp"] + raw["fp"]))},
        "weighted": {name: round(value, 3) if value is not None else None for name, value in weighted.items()},
        "ci95": bootstrap(rows) if rows else {},
        "full_text_reads_in_frame": round(weighted["forwarded"] * frame) if weighted["forwarded"] is not None else None,
        "frame": frame,
        "false_exclusions": [{"record_key": row["record_key"], "title": row["title"], "label": row["label"]}
                             for row in rows if row["positive"] and not row["forwarded"]],
        "votes": _vote_shape(rows),
        "rows": rows,
    }


def paired_runs(runs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """The runs cut to the records every one of them decided, so they are compared on the same records."""
    common = set.intersection(*(set(run.get("records") or {}) for run in runs)) if runs else set()
    return [{**run, "records": {key: value for key, value in (run.get("records") or {}).items() if key in common}}
            for run in runs]


def mcnemar(first: dict[str, Any], second: dict[str, Any]) -> dict[str, Any]:
    """Recall compared on the same positives: the discordant pairs and an exact two-sided McNemar p-value."""
    forwarded = {row["record_key"]: row["forwarded"] for row in second["rows"] if row["positive"]}
    only_first = sum(1 for row in first["rows"] if row["positive"] and row["forwarded"]
                     and forwarded.get(row["record_key"]) is False)
    only_second = sum(1 for row in first["rows"] if row["positive"] and not row["forwarded"]
                      and forwarded.get(row["record_key"]) is True)
    n = only_first + only_second
    tail = sum(math.comb(n, k) for k in range(min(only_first, only_second) + 1)) / 2 ** n if n else 1.0
    return {"runs": [first["run"], second["run"]], "forwarded_only_by_first": only_first,
            "forwarded_only_by_second": only_second, "p_exact": round(min(1.0, 2 * tail), 4)}


def report(results: list[dict[str, Any]], agreed: dict[str, Any]) -> str:
    """The scores as text: the reference's own agreement, one block per run, then each run's false exclusions."""
    lines = [f"labellers {', '.join(agreed['labellers']) or '-'}: {agreed['both']} records labelled by both; "
             f"kappa {agreed['kappa']} (three labels), {agreed['kappa_forward']} (forward or exclude)"]
    for result in results:
        interim = "" if result["reference"] == "consensus" else "  INTERIM: one labeller, not a reference standard"
        weighted, ci, raw, t = result["weighted"], result["ci95"], result["raw"], result["table"]

        def show(name: str) -> str:
            value = weighted.get(name)
            if value is None:
                return "n/a"
            low, high = ci.get(name, (None, None))
            return f"{value:.3f} [{low:.3f}, {high:.3f}]" if low is not None else f"{value:.3f}"
        lines += [f"== {result['run']}  split {result['split']}, reference {result['reference']}: "
                  f"{result['scored']} records, {result['positives']} positive{interim}",
                  f"  2x2 (counts)  TP {t['tp']:.0f}  FN {t['fn']:.0f}  FP {t['fp']:.0f}  TN {t['tn']:.0f}",
                  f"  recall        {show('recall')}   raw Wilson {raw['recall']}",
                  f"  specificity   {show('specificity')}   raw Wilson {raw['specificity']}",
                  f"  precision     {show('precision')}   raw Wilson {raw['precision']}",
                  f"  WSS           {show('wss')}",
                  f"  forwarded     {show('forwarded')}  -> about {result['full_text_reads_in_frame']} of "
                  f"{result['frame']} records read in full",
                  f"  votes {result['votes']['share']}; unanimous {result['votes']['unanimous']}; "
                  f"criterion agreement {result['votes']['criterion_agreement']}; "
                  f"absence exclusions {result['votes']['absence_exclusions']}"]
    for first, second in zip(results, results[1:]):
        test = mcnemar(first, second)
        lines.append(f"-- recall, {test['runs'][0]} vs {test['runs'][1]} on the same positives: forwarded only by "
                     f"the first {test['forwarded_only_by_first']}, only by the second "
                     f"{test['forwarded_only_by_second']}; exact McNemar p = {test['p_exact']}")
    for result in results:
        if result["false_exclusions"]:
            lines.append(f"-- {result['run']}: excluded, but the reference sends it on")
            lines += [f"  [{item['label']}] {item['title']}" for item in result["false_exclusions"]]
    return "\n".join(lines)


# --------------------------------------------------------------- the baseline

def baseline(manifest: dict[str, Any], states: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """The source reviews' own votes, as a run: the old prompt, on the reference protocol.

    Only reviews whose criteria are the reference protocol's count; a record
    seen only in a review with other criteria has no baseline. The decision is
    the automated rule applied to the three votes -- not a reviewer's later
    decision, which is not the screeners' -- so no consensus sends it on.
    """
    from kherad.domain.consensus import summarize_votes
    # The manifest says which reviews the set was built from.
    reference_criteria = _criteria(states[manifest["protocol_from"]])
    same = {name for name, state in states.items() if _criteria(state) == reference_criteria}
    records = {}
    for item in manifest["items"]:
        seen = next((entry for entry in item["seen"] if entry["review"] in same
                     and all(vote in {"include", "exclude", "uncertain"} for vote in entry["votes"])), None)
        if seen is None:
            continue
        recommendation = summarize_votes(list(seen["votes"]))["recommendation"]
        records[item["record_key"]] = {"decision": "exclude" if recommendation == "exclude" else "include",
                                       "recommendation": recommendation, "source_review": seen["review"],
                                       "votes": [{"decision": vote} for vote in seen["votes"]]}
    return {"name": "baseline", "note": "the source reviews' stored votes (agentic-prompts-v4)", "records": records}


def _criteria(state: dict[str, Any]) -> tuple[list[str], list[str]]:
    return list(state.get("inclusion_criteria") or []), list(state.get("exclusion_criteria") or [])


# ------------------------------------------------------------------ replaying

def replay_state(reference_state: dict[str, Any], overrides: dict[str, Any]) -> dict[str, Any]:
    """The state the screening tool reads: the reference protocol, with the run's overrides validated."""
    from kherad.application.policy import normalise_core_criteria, normalise_fulltext_only_criteria
    config = dict(reference_state.get("review_config") or {})
    inclusion, exclusion = _criteria(reference_state)
    unknown = set(overrides) - {"fulltext_only_criteria", "core_criteria"}
    if unknown:
        raise ValueError(f"overrides may set fulltext_only_criteria and core_criteria, not {sorted(unknown)}")
    deferred = normalise_fulltext_only_criteria(overrides.get("fulltext_only_criteria"), inclusion, exclusion)
    core = normalise_core_criteria(overrides.get("core_criteria"), inclusion, exclusion, deferred)
    config.update({"inclusion_criteria": inclusion, "exclusion_criteria": exclusion,
                   "fulltext_only_criteria": deferred, "core_criteria": core})
    return {"review_config": config, "inclusion_criteria": inclusion, "exclusion_criteria": exclusion}


def _outcome(payload: dict[str, Any]) -> dict[str, Any]:
    """What one record's screening entry says, kept small enough to score and read."""
    keep = ("decision", "deciding_criterion", "exclusion_reason", "absence_exclusion", "not_established",
            "absent", "criterion_judgements", "model_version")
    votes = [{k: (payload.get(slot) or {}).get(k) for k in keep} for slot in reference.SLOTS]
    return {"decision": (payload.get("automated_final_decision") or {}).get("decision"),
            "recommendation": (payload.get("automated_consensus") or {}).get("recommendation"),
            "votes": votes, "deliberation": (payload.get("deliberation") or {}).get("summary")}


def replay(name: str, overrides: dict[str, Any], deliberate: bool, evaluators: list[Any] | None = None,
           limit: int | None = None) -> dict[str, Any]:
    """Screen the reference records not yet in run ``name``, saving after each one."""
    from kherad.agents.screening.tool import ScreeningTool
    from kherad.domain.contracts import Action
    reference_state = reference._read_state(reference.REFERENCE_ID)
    manifest = json.loads((reference.OUT / "manifest.json").read_text(encoding="utf-8"))
    state = replay_state(reference_state, overrides)
    evaluators = evaluators or _evaluators_from_env()
    versions = sorted({getattr(evaluator, "model_version", "?") for evaluator in evaluators})
    config = {"overrides": overrides, "deliberate": deliberate, "model_versions": versions}
    path = RUNS / f"{name}.json"
    run = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {
        "name": name, "created": datetime.now(timezone.utc).isoformat(), **config, "records": {}, "errors": {}}
    if {key: run.get(key) for key in config} != config:
        raise SystemExit(f"run {name} was made under another configuration; start a new name")
    tool = ScreeningTool(evaluators, deliberate=deliberate, human_required=False)
    records = reference_state.get("records") or {}
    todo = [item["record_key"] for item in manifest["items"] if item["record_key"] not in run["records"]]
    RUNS.mkdir(parents=True, exist_ok=True)
    for count, key in enumerate(todo[:limit] if limit else todo, 1):
        observation = tool.execute(state, Action("replay", ScreeningTool.name, {"record_key": key, "record": records[key]}))
        if observation.success:
            run["records"][key] = _outcome(observation.result["decision"])
            run["errors"].pop(key, None)
        else:
            run["errors"][key] = observation.message
        path.write_text(json.dumps(run, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"{count}/{len(todo)} {key}: {run['records'].get(key, {}).get('decision') or observation.message}",
              flush=True)
    return run


def _evaluators_from_env() -> list[Any]:
    """Three screeners as the workspace composes them: the model in .env, three personas."""
    from kherad.agents.screening.evaluator import LLMScreeningEvaluator
    from kherad.infrastructure.env import load_env
    from kherad.infrastructure.llm import LLMSettings, three_settings
    load_env(reference.ROOT / ".env")
    settings = LLMSettings.from_env()
    if settings is None:
        raise SystemExit("no model configured: set KHERAD_LLM_MODEL and its key in .env")
    return [LLMScreeningEvaluator(item) for item in three_settings(settings)]


def _load_run(name: str) -> dict[str, Any]:
    if name == "baseline":
        manifest = json.loads((reference.OUT / "manifest.json").read_text(encoding="utf-8"))
        return baseline(manifest, {review: reference._read_state(review) for review in manifest["sources"]})
    return json.loads((RUNS / f"{name}.json").read_text(encoding="utf-8"))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("replay", help="screen the reference records under today's code")
    run.add_argument("name")
    run.add_argument("--overrides", type=Path, help="JSON: fulltext_only_criteria and/or core_criteria")
    run.add_argument("--no-deliberation", action="store_true")
    run.add_argument("--limit", type=int, help="screen at most this many records now")
    marks = commands.add_parser("score", help="score runs against the labels")
    marks.add_argument("runs", nargs="+", help="run names; 'baseline' is the source reviews' own votes")
    marks.add_argument("--split", choices=("dev", "test", "all"), default="dev",
                       help="dev while choosing settings; test once, for the claim")
    marks.add_argument("--reference", default="consensus",
                       help="'consensus' (the labellers' decision of record) or one labeller's name (interim)")
    marks.add_argument("--json", type=Path, help="also write the scores here")
    args = parser.parse_args()
    if args.command == "replay":
        overrides = json.loads(args.overrides.read_text(encoding="utf-8")) if args.overrides else {}
        replay(args.name, overrides, not args.no_deliberation, limit=args.limit)
        return
    labels = json.loads((reference.OUT / "labels.json").read_text(encoding="utf-8"))
    runs = [_load_run(name) for name in args.runs]
    if len(runs) > 1:
        # Compared on the records every run decided: the baseline has none for a
        # record seen only in a review with other criteria.
        runs = paired_runs(runs)
        print(f"paired: the runs are compared on the {len(runs[0]['records'])} records all of them decided")
    results = [score(labels, run, reference_from=args.reference, part=args.split) for run in runs]
    print(report(results, agreement(labels)))
    if args.json:
        kept = [{key: value for key, value in result.items() if key != "rows"} for result in results]
        args.json.write_text(json.dumps(kept, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
