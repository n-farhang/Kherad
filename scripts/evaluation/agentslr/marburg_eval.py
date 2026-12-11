"""Run the Lassa evaluation's three scripts on the Marburg split of AgentSLR.

    PYTHONPATH=src .venv/bin/python scripts/evaluation/agentslr/marburg_eval.py dataset fetch
    PYTHONPATH=src .venv/bin/python scripts/evaluation/agentslr/marburg_eval.py dataset draw pilot|small|full|rest|supplied
    PYTHONPATH=src .venv/bin/python scripts/evaluation/agentslr/marburg_eval.py dataset check-supplied
    PYTHONPATH=src .venv/bin/python scripts/evaluation/agentslr/marburg_eval.py run NAME --sample SAMPLE --condition ai|perg|direct [...]
    PYTHONPATH=src .venv/bin/python scripts/evaluation/agentslr/marburg_eval.py score RUN [RUN ...] [--rest RUN] [--json FILE]
    PYTHONPATH=src .venv/bin/python scripts/evaluation/agentslr/marburg_eval.py score-supplied RUN SUPPLIED_RUN [SUPPLIED_RUN ...] [--json FILE]

Nothing is written again for a second pathogen. Each command is the Lassa
script of that name (``lassa_dataset.py``, ``lassa_run.py``, ``lassa_score.py``)
and takes its arguments, with four things pointed elsewhere first: the split
that is fetched, the directory everything is kept under
(data/reference/marburg-v1/), the criteria a review is created with
(examples/marburg_eval_protocol.json) and the published scores printed beside
ours. AgentSLR released no extraction labels for Marburg, so ``fetch`` keeps
the screening table alone and the scorer's extraction rows come out empty.

``score-supplied`` is the one command of its own. It scores a run again with,
for each report the run sought and could not obtain, the full-text answer of a
second run that read a copy the reviewer supplied (data/reference/marburg-v1/supplied/).
Neither run's review is written.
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

OUT = dataset.ROOT / "data" / "reference" / "marburg-v1"
PROTOCOL = dataset.ROOT / "examples" / "marburg_eval_protocol.json"
#: What the dataset script is given in place of its Lassa values. No extraction table: the dataset has none.
PLACE: dict[str, Any] = {"SPLIT": "marburg", "OUT": OUT, "SUPPLIED": OUT / "supplied", "EXTRACTIONS": {}}
#: What AgentSLR published for Marburg, as macro F1 (arXiv 2603.22327v2, Tables 13, 14 and 24). gpt-oss-120b,
#: then the best of the five models; Table 24 reports the last two strategies for gpt-oss-120b only.
PUBLISHED = {"screening": {"gpt-oss-120b": 0.69, "best (kimi-k2.5, gpt-oss-120b)": 0.69},
             "fulltext_expert_conditioned": {"gpt-oss-120b": 0.80},
             "two_stage": {"gpt-oss-120b": 0.75, "best (glm-4.7)": 0.76},
             "direct_fulltext": {"gpt-oss-120b": 0.69}}
COMMANDS = ("dataset", "run", "score")
#: The command that is not a Lassa script: a run scored with the reviewer's copies read in a second run.
WITH_COPIES = "score-supplied"
#: What a review keeps about a report's copy and about the agents' reading of it.
READ_FROM_COPY = ("retrieval", "fulltext_eligibility")


def point_at_marburg() -> dict[str, Any]:
    """The three Lassa scripts, reading and writing the Marburg evaluation. Call once, in a process of its own."""
    for name, value in PLACE.items():
        setattr(dataset, name, value)
    from agentslr import lassa_run as runner
    from agentslr import lassa_score as scorer
    runner.REVIEWS = scorer.REVIEWS = OUT / "reviews"
    runner.PROTOCOL = PROTOCOL
    scorer.RUNS = OUT / "runs"
    scorer.PUBLISHED = PUBLISHED
    return {"dataset": dataset, "run": runner, "score": scorer}


def is_its_paper(copy_of: dict[str, Any]) -> bool:
    """Whether a supplied copy was read and is not another paper's.

    A review reads what a reviewer hands it and records that the document names another paper; a score
    does not take the reading of another paper as the reading of this one.
    """
    return bool(copy_of.get("available")) and (copy_of.get("identity") or {}).get("status") != "mismatch"


def with_copies(state: dict[str, Any], supplied: dict[str, Any]) -> tuple[dict[str, Any], list[str]]:
    """A run's state with the supplied run's reading of each report the run sought and did not obtain.

    Only a report the run itself sent to full text is touched, so what it excluded at screening stays
    excluded, and a report it did read keeps its own reading. A copy the review found to be another
    paper gives no reading. Which records were given one, by key.
    """
    merged = copy.deepcopy(state)
    copies = supplied.get("retrieval") or {}
    given = sorted(key for key, entry in (state.get("retrieval") or {}).items()
                   if not entry.get("available") and is_its_paper(copies.get(key) or {}))
    for key in given:
        for collection in READ_FROM_COPY:
            if key in (supplied.get(collection) or {}):
                merged.setdefault(collection, {})[key] = supplied[collection][key]
            else:
                merged.get(collection, {}).pop(key, None)
    return merged, given


def together(states: list[dict[str, Any]]) -> dict[str, Any]:
    """What several runs that read supplied copies kept, as one. The runs hold different records."""
    merged: dict[str, Any] = {collection: {} for collection in READ_FROM_COPY}
    for state in states:
        for collection in READ_FROM_COPY:
            merged[collection].update(state.get(collection) or {})
    return merged


def score_with_copies(scorer: Any, arguments: list[str]) -> None:
    parser = argparse.ArgumentParser(prog=f"marburg_eval.py {WITH_COPIES}", description=with_copies.__doc__)
    parser.add_argument("run")
    parser.add_argument("supplied_run", nargs="+", help="one or more runs that read supplied copies; no two hold a record")
    parser.add_argument("--json", type=Path, help="also write the scores here")
    parser.add_argument("--drop-unread", action="store_true",
                        help="leave out a report with no full-text reading, as AgentSLR's code does")
    args = parser.parse_args(arguments)
    meta, sample, state, _ = scorer.load(args.run)
    merged, given = with_copies(state, together([scorer.load(name)[2] for name in args.supplied_run]))
    result = {"run": args.run, "supplied_run": " ".join(args.supplied_run), "read_from_a_supplied_copy": given,
              "drop_unread": args.drop_unread,
              **scorer.score_stages(merged, sample, meta["condition"], drop_unread=args.drop_unread)}
    text = json.dumps(result, indent=1, ensure_ascii=False)
    print(text)
    if args.json:
        args.json.write_text(text + "\n", encoding="utf-8")


def main() -> None:
    if len(sys.argv) > 1 and sys.argv[1] == WITH_COPIES:
        score_with_copies(point_at_marburg()["score"], sys.argv[2:])
        return
    if len(sys.argv) < 2 or sys.argv[1] not in COMMANDS:
        sys.exit(__doc__)
    command = sys.argv[1]
    sys.argv = [f"marburg_eval.py {command}", *sys.argv[2:]]
    point_at_marburg()[command].main()


if __name__ == "__main__":
    main()
