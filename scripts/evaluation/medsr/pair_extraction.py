"""Extraction asked one group at a time, as MedSR-Copilot's systems are asked.

    PYTHONPATH=src .venv/bin/python scripts/evaluation/medsr/pair_extraction.py run medsr|yun [--only PAIR] [--workers N]
    PYTHONPATH=src .venv/bin/python scripts/evaluation/medsr/pair_extraction.py score medsr|yun

``run`` asks the targeted extractor (agents/extraction/targeted.py) for each pair's group, one
call per pair, and writes data/reference/pair-extraction-v1/<bench>/<pair>.json; a pair already
written is skipped, so the run resumes. ``score`` reads them: group recall (in one cell, and
with the arms paired by role, the value the protocol reports), data-item accuracy
in the answer's cell and in its best cell, with intervals that resample whole trials, and writes
result.json beside them.

MedSR-Bench: the 490 pairs of Figure 7 (the ``fix3`` runs given the bench's trials), each on the
trial's stored full text. Yun Bench: the 412 complete triples, each on the RCT's Markdown.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import random
import sys
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from medsr import medsr_copilot as copilot  # noqa: E402
from medsr import medsr_dataset as dataset  # noqa: E402
from medsr import medsr_run as runner  # noqa: E402
from medsr import medsr_score as scorer  # noqa: E402
from medsr import medsr_trials as trials  # noqa: E402

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "data" / "reference" / "pair-extraction-v1"
YUN = ROOT / "data" / "reference" / "yun-v1"
SEED, DRAWS = 20261122, 2000
#: The data types a pair asks for, by the scorer's names.
KIND = {"binary": "dichotomous", "continuous": "continuous"}
NUMBERS = ("events", "n_events", "n", "mean", "sd")
#: Group recall's two readings, by the row flag each counts: in one cell (primary), or arms paired by role.
RECALL = {"group_recall": "found", "group_recall_by_role": "by_role"}
DETAIL_MAX = 600
LOCK = threading.Lock()


def _named(short: str, details: str) -> str:
    return f"{short}. {details}"[:DETAIL_MAX] if details else short


# --- the pairs -----------------------------------------------------------------------------

def medsr_pairs() -> list[dict[str, Any]]:
    """Each pair of Figure 7: its group as the bench states it, its numbers, and its trial's state."""
    base = dataset.OUT / "fix3"
    runner.REVIEWS, runner.RUNS = base / "reviews", base / "runs"
    pairs = []
    for number in copilot.REVIEWS:
        _, review, _, state = scorer.load(f"r{number}-gold")
        reports = trials.retrieved_reports(state)
        for place, group in enumerate(review.get("study group") or []):
            for pmid, row in scorer.gold_rows(review, group).items():
                arms = trials.bench_arms(row) if pmid in reports else None
                if arms is None:
                    continue
                subgroup = dataset.short(group.get("Subgroup"))
                pairs.append({
                    "id": f"r{number}-{place}-{group['group num']}-{pmid}", "trial": pmid, "report_id": reports[pmid],
                    "kind": arms[0], "numbers": arms[1], "state": state,
                    "target": {"outcome": runner.outcome_name(group.get("outcome")),
                               "meaning": dataset.details(group.get("outcome"))[:DETAIL_MAX],
                               "subgroup": _named(subgroup, dataset.details(group.get("Subgroup"))) if subgroup else "",
                               "comparison": _named(dataset.short(group.get("study arm")), dataset.details(group.get("study arm"))),
                               "kind": KIND[arms[0]]}})
    assert len(pairs) == 490 and len({pair["id"] for pair in pairs}) == 490, len(pairs)
    return pairs


def yun_pairs() -> list[dict[str, Any]]:
    sys.path.insert(0, str(YUN))
    import score as yun_score  # data/reference/yun-v1/score.py: the arms as that score reads them
    rows = [row for row in json.loads((YUN / "source" / "annotated_rct_dataset.json").read_text(encoding="utf-8"))
            if row["is_data_complete"] == "TRUE"]
    pairs = []
    for row in rows:
        kind, numbers = yun_score.arms(row)
        pmcid = f"PMC{row['pmcid']}"
        pairs.append({"id": f"{pmcid}-{row['id']}", "trial": pmcid, "report_id": pmcid, "kind": kind, "numbers": numbers,
                      "document": (YUN / "source" / "no_attributes_markdown_files" / f"{pmcid}.md").read_text(encoding="utf-8"),
                      "target": {"outcome": row["outcome"].strip(),
                                 "comparison": f"{row['intervention'].strip()} versus {row['comparator'].strip()}",
                                 "kind": KIND[kind]}})
    assert len(pairs) == 412 and len({pair["id"] for pair in pairs}) == 412, len(pairs)
    return pairs


PAIRS: dict[str, Callable[[], list[dict[str, Any]]]] = {"medsr": medsr_pairs, "yun": yun_pairs}


# --- the run -------------------------------------------------------------------------------

def log(folder: Path, line: str) -> None:
    with LOCK:
        with (folder / "run.log").open("a", encoding="utf-8") as handle:
            handle.write(f"{time.strftime('%Y-%m-%dT%H:%M:%S')} {line}\n")
        print(line, flush=True)


def ask(tool: Any, folder: Path, pair: dict[str, Any]) -> None:
    from kherad.domain.contracts import Action
    target = folder / f"{pair['id']}.json"
    if target.exists():
        return
    request = {"report_id": pair["report_id"], "schema": [], "target": pair["target"]}
    if "document" in pair:
        request["document"] = pair["document"]
    message = ""
    for attempt in (1, 2, 3):
        started = time.time()
        observation = tool.execute(pair.get("state") or {}, Action("extract", "structured_extraction", request))
        payload = (observation.result or {}).get("state_update", {}).get("extraction", {}).get(pair["report_id"])
        if observation.success and payload is not None:
            record = {"pair": pair["id"], "trial": pair["trial"], "target": pair["target"],
                      "seconds": round(time.time() - started, 1), "attempt": attempt, "payload": payload}
            target.write_text(json.dumps(record, ensure_ascii=False), encoding="utf-8")
            log(folder, f"{pair['id']} ok attempt={attempt} seconds={record['seconds']} "
                        f"results={len((payload.get('structured') or {}).get('results') or [])}")
            return
        message = observation.message or ""
        server = any(word in message.lower() for word in ("unavailable", "timed out", "timeout", "connection", "refused"))
        log(folder, f"{pair['id']} failed attempt={attempt} server={server}: {message[:300]}")
        if not server:
            break
        time.sleep(30)
    (folder / f"{pair['id']}.failed").write_text(message, encoding="utf-8")


def run(bench: str, only: str | None, workers: int) -> None:
    from kherad.agents.extraction.targeted import LLMTargetedExtractor
    from kherad.agents.extraction.tool import ExtractionTool
    from kherad.application.composition import build_evaluators, llm_settings_from
    from kherad.infrastructure.env import load_env
    load_env(ROOT / ".env")
    config = json.loads((YUN / "review_config.json").read_text(encoding="utf-8"))   # the MedSR runs' model settings
    evaluators = build_evaluators(config, llm_settings_from(config))
    assert not getattr(evaluators, "heuristic", False), "no model configured"
    extractor = LLMTargetedExtractor(evaluators.extractor.settings)
    tool = ExtractionTool(extractor, model_version=extractor.model_version)
    folder = OUT / bench
    folder.mkdir(parents=True, exist_ok=True)
    pairs = [pair for pair in PAIRS[bench]() if only is None or pair["id"] == only]
    log(folder, f"start {len(pairs)} pairs, model_version={extractor.model_version}, workers={workers}")
    with concurrent.futures.ThreadPoolExecutor(workers) as pool:
        for future in [pool.submit(ask, tool, folder, pair) for pair in pairs]:
            future.result()
    log(folder, f"end: {len(list(folder.glob('*.json')))} written, {len(list(folder.glob('*.failed')))} failed")


# --- the score -----------------------------------------------------------------------------

def both_arms(cell: dict[str, Any]) -> bool:
    return all(any(trials._number((cell.get(arm) or {}).get(k)) is not None for k in NUMBERS)
               for arm in ("intervention", "control"))


def paired_by_role(payload: dict[str, Any]) -> bool:
    """One outcome with a number in an intervention arm and one in a control arm, whatever their time point.

    The group-recall value the protocol reports: a before-and-after
    comparison is answered with each arm at its own time point, in two cells.
    """
    structured = payload.get("structured") or {}
    roles = {arm.get("arm_id"): arm.get("role") for arm in structured.get("arms") or []}
    found: dict[Any, set[str]] = {}
    for result in structured.get("results") or []:
        role = roles.get(result.get("arm_id"))
        if role in {"intervention", "control"} and any(trials._number(result.get(k)) is not None for k in NUMBERS):
            found.setdefault(result.get("outcome_id"), set()).add(role)
    return any(len(roles_found) == 2 for roles_found in found.values())


def items_right(numbers: dict[str, dict[str, float | None]], cell: dict[str, Any]) -> list[tuple[str, bool]]:
    """Each of the pair's items and whether the cell gives it: counts equal, means and SDs within 1%."""
    return [(name, (trials._equal if name in {"events", "n"} else trials._near)((cell.get(arm) or {}).get(name), value))
            for arm, values in numbers.items() for name, value in values.items() if value is not None]


def the_answer(cells: list[dict[str, Any]]) -> dict[str, Any]:
    """The cell the answer marks as its result, else its first."""
    marked = [cell for cell in cells if any((cell.get(arm) or {}).get("is_primary") for arm in ("intervention", "control"))]
    return (marked or cells or [{}])[0]


#: The answer's data items by outcome type and by item, as the paper's figure breaks them down: name -> which items count.
BREAKDOWN: dict[str, Callable[[str, str], bool]] = {
    "dichotomous": lambda kind, _: kind == "binary", "continuous": lambda kind, _: kind == "continuous",
    "totals": lambda _, item: item == "n", "events": lambda _, item: item == "events",
    "means": lambda _, item: item == "mean", "sds": lambda _, item: item == "sd"}


def by_item(rows: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """Data items in the answer's cell, by outcome type and by item; a description of the primary value, no interval."""
    out = {}
    for name, counts in BREAKDOWN.items():
        items = [ok for row in rows for item, ok in row["answer"] if counts(row["kind"], item)]
        out[name] = {"right": sum(items), "total": len(items), "share": sum(items) / len(items) if items else None}
    return out


def score(bench: str) -> dict[str, Any]:
    folder = OUT / bench
    rows = []
    for pair in PAIRS[bench]():
        path = folder / f"{pair['id']}.json"
        payload = json.loads(path.read_text(encoding="utf-8"))["payload"] if path.exists() else {}
        cells = trials.extracted_cells(payload) if payload else []
        answer = items_right(pair["numbers"], the_answer(cells))
        best = max((items_right(pair["numbers"], cell) for cell in cells), key=lambda items: sum(ok for _, ok in items),
                   default=items_right(pair["numbers"], {}))
        rows.append({"trial": pair["trial"], "asked": path.exists(), "found": any(both_arms(c) for c in cells),
                     "by_role": bool(payload) and paired_by_role(payload),
                     "one_arm": bool(cells) and not any(both_arms(c) for c in cells),
                     "kind": pair["kind"], "answer": answer, "best": best})
    rng = random.Random(SEED)
    by_trial: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        by_trial.setdefault(row["trial"], []).append(row)
    clusters = list(by_trial.values())

    def measure(sample: list[dict[str, Any]], key: str) -> tuple[int, int]:
        if key in RECALL:
            return sum(row[RECALL[key]] for row in sample), len(sample)
        items = [ok for row in sample for _, ok in row[key]]
        return sum(items), len(items)

    result: dict[str, Any] = {"pairs": len(rows), "trials": len(clusters), "asked": sum(row["asked"] for row in rows),
                              "no_answer": sum(not row["found"] and not row["one_arm"] for row in rows),
                              "one_arm_only": sum(row["one_arm"] for row in rows)}
    for key in ("group_recall", "answer", "best", "group_recall_by_role"):
        right, total = measure(rows, key)
        draws = sorted((lambda r: r[0] / r[1] if r[1] else 0.0)(measure([row for c in (rng.choice(clusters) for _ in clusters)
                                                                         for row in c], key)) for _ in range(DRAWS))
        result[key] = {"right": right, "total": total, "share": right / total if total else None,
                       "ci": [draws[int(0.025 * DRAWS) - 1], draws[int(0.975 * DRAWS) - 1]]}
    result["by_item"] = by_item(rows)
    (folder / "result.json").write_text(json.dumps(result, indent=1), encoding="utf-8")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("command", choices=("run", "score"))
    parser.add_argument("bench", choices=sorted(PAIRS))
    parser.add_argument("--only")
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    if args.command == "run":
        run(args.bench, args.only, args.workers)
    else:
        print(json.dumps(score(args.bench), indent=1))


if __name__ == "__main__":
    main()
