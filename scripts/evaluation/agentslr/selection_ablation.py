"""Study selection with the decision rule changed: one assessor, a majority, the votes after the argument, quotations not checked.

    PYTHONPATH=src .venv/bin/python scripts/evaluation/agentslr/selection_ablation.py BENCH RULE -- EVAL_ARGS...

BENCH is lassa, marburg, nipah or sars; EVAL_ARGS are the arguments of that benchmark's own
scoring command (``lassa_score.py`` for Lassa, ``<bench>_eval.py`` otherwise), so the runs,
copies and denominators are the paper's. RULE replaces only the function that turns a phase
entry's stored votes into a decision (``lassa_score.agents_include`` at full text,
``agents_forward`` at title and abstract); ``deployed`` replaces nothing and reproduces the
paper. No model is called and no review is written.

RULE may end in ``+reweighted``: a sampled record with no full text is still dropped, but the
records read in its stratum then stand for the whole stratum (N_h / (n_h - u_h)) instead of
keeping the design weight N_h / n_h. A sensitivity check on condition (d); the paper's
estimator is the design weight.
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Callable

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

SLOTS = {"a": "agent_decision_a", "b": "agent_decision_b", "c": "agent_decision_c"}
#: Votes stored without criterion judgments, which cannot be aggregated again; counted, and left as stored.
UNAGGREGATED: list[str] = []


def _vote(entry: dict[str, Any], slot: str) -> str | None:
    return (entry.get(SLOTS[slot]) or {}).get("decision")


def _vote_unchecked(entry: dict[str, Any], slot: str) -> str | None:
    """The slot's full-text vote with every quotation taken as found."""
    from kherad.domain.eligibility import aggregate
    vote = entry.get(SLOTS[slot]) or {}
    judgements, protocol = vote.get("criterion_judgements"), entry.get("protocol_presented")
    if judgements is None or protocol is None:
        UNAGGREGATED.append(str(entry.get("report_id")))
        return vote.get("decision")
    return aggregate([{**item, "grounded": True if item.get("quote") else item.get("grounded")} for item in judgements],
                     protocol)["decision"]


def _assessed(entry: dict[str, Any]) -> bool:
    return all(_vote(entry, slot) for slot in SLOTS)


def _exclusions_after_argument(entry: dict[str, Any]) -> int:
    """Exclusions among the positions held after the round of argument; the first-round votes where none ran.

    The rule of ``kherad.domain.consensus.votes_of_record``: three positions, each with a decision,
    or the first round.
    """
    positions = (entry.get("deliberation") or {}).get("positions") or []
    if len(positions) == 3 and all((item or {}).get("decision") for item in positions):
        return sum(item["decision"] == "exclude" for item in positions)
    return sum(_vote(entry, slot) == "exclude" for slot in SLOTS)


def include_rule(name: str) -> Callable[[dict[str, Any]], bool | None] | None:
    """A full-text rule: whether the report is included; None where no assessor voted."""
    def excluded_by(count: Callable[[dict[str, Any]], int], needed: int) -> Callable[[dict[str, Any]], bool | None]:
        return lambda entry: (count(entry) < needed) if _assessed(entry) else None
    votes = lambda entry: sum(_vote(entry, s) == "exclude" for s in SLOTS)  # noqa: E731
    unchecked = lambda entry: sum(_vote_unchecked(entry, s) == "exclude" for s in SLOTS)  # noqa: E731
    rules: dict[str, Callable[[dict[str, Any]], bool | None] | None] = {
        "deployed": None,
        "unanimous_independent": excluded_by(votes, 3),
        "majority": excluded_by(votes, 2),
        "deliberated": excluded_by(_exclusions_after_argument, 2),
        **{f"assessor_{s}": excluded_by(lambda e, s=s: int(_vote(e, s) == "exclude"), 1) for s in SLOTS},
        "unanimous_unchecked": excluded_by(unchecked, 3),
        "assessor_a_unchecked": excluded_by(lambda e: int(_vote_unchecked(e, "a") == "exclude"), 1),
    }
    return rules[name]


def forward_rule(name: str) -> Callable[[dict[str, Any]], bool | None] | None:
    """A title-and-abstract rule: whether the record is sent on; None where it was not answered."""
    def stopped_by(needed: int, slots: tuple[str, ...]) -> Callable[[dict[str, Any]], bool | None]:
        return lambda entry: (sum(_vote(entry, s) == "exclude" for s in slots) < needed) if _assessed(entry) else None
    rules: dict[str, Callable[[dict[str, Any]], bool | None] | None] = {
        "deployed": None, "majority": stopped_by(2, tuple(SLOTS)),
        "deliberated": lambda entry: (_exclusions_after_argument(entry) < 2) if _assessed(entry) else None,
        **{f"assessor_{s}": stopped_by(1, (s,)) for s in SLOTS}}
    return rules[name]


def main() -> None:
    bench, rule, *rest = sys.argv[1:]
    rule, _, reweighted = rule.partition("+")
    arguments = rest[1:] if rest[:1] == ["--"] else rest
    if bench == "lassa":
        from agentslr import lassa_score as scorer
        from agentslr import marburg_eval as copies  # its score-supplied, used unpointed, on Lassa's runs and copies
        entry_point = scorer.main
        if arguments[:1] == ["score-supplied"]:
            entry_point, arguments = (lambda: copies.score_with_copies(scorer, sys.argv[1:])), arguments[1:]
    else:
        from agentslr import marburg_eval as base
        if bench != "marburg":
            module = __import__(f"{bench}_eval")
            getattr(module, f"point_at_{bench}")()
        entry_point = base.main
        scorer = base.point_at_marburg()["score"]
        base.point_at_marburg = lambda: {"dataset": base.dataset, "run": None, "score": scorer}  # pointed once
    at_full_text, at_abstract = include_rule(rule) if rule in _FULL_TEXT else None, forward_rule(rule) if rule in _ABSTRACT else None
    if rule not in _FULL_TEXT and rule not in _ABSTRACT:
        sys.exit(f"unknown rule {rule}")
    original_include, original_forward = scorer.agents_include, scorer.agents_forward
    if reweighted == "reweighted":
        design_rows = scorer._rows
        scorer._rows = lambda *args, **kwargs: design_rows(*args, **{**kwargs, "design_weights": False})
    elif reweighted:
        sys.exit(f"unknown suffix +{reweighted}")
    if at_full_text is not None:
        scorer.agents_include = lambda entry: at_full_text(entry) if _assessed(entry) else original_include(entry)
    if at_abstract is not None:
        scorer.agents_forward = lambda entry: (None if scorer.refused_in_argument(entry) else at_abstract(entry)) \
            if _assessed(entry) else original_forward(entry)
    sys.argv = ["selection_ablation", *arguments]
    entry_point()
    if UNAGGREGATED:
        print(f"# votes with no criterion judgments, left as stored: {len(set(UNAGGREGATED))}", file=sys.stderr)


_FULL_TEXT = ("deployed", "unanimous_independent", "majority", "deliberated", "assessor_a", "assessor_b", "assessor_c",
              "unanimous_unchecked", "assessor_a_unchecked")
_ABSTRACT = ("deployed", "majority", "deliberated", "assessor_a", "assessor_b", "assessor_c")


if __name__ == "__main__":
    main()
