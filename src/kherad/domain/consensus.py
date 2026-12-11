"""Deterministic summary of three advisory votes.

The summary is *advisory*: it never becomes an inclusion decision.  Ties and
complete disagreement are reported as ``no consensus`` rather than resolved by
dictionary ordering, which was previously non-deterministic across processes.
"""
from __future__ import annotations

from typing import Any

#: The reasons a record may be excluded for, shared by screening and eligibility.
EXCLUSION_REASONS = (
    "wrong_population",
    "wrong_intervention",
    "wrong_outcome",
    "wrong_study_design",
    "wrong_data_source",
    "wrong_publication_type",
    "insufficient_information",
    "full_text_unavailable",
    "duplicate",
    "other",
)

VOTES = ("include", "exclude", "uncertain")

INDEPENDENT, REPLICATED = "independent_evaluators", "replicated_single_evaluator"
_SLOTS = ("agent_decision_a", "agent_decision_b", "agent_decision_c")


def independence_of(models: list[Any]) -> str:
    """Whether three assessments are independent evidence: only when three different models made them.

    The model, not the prompt. Three prompts sent to one model share its
    knowledge, its training and its blind spots, and a different focus in the
    prompt changes what it is asked to look at, not what it can see; the
    evidence that role prompts change a model's accuracy is that the effect is
    about random (Zheng et al., Findings of EMNLP 2024). Counting a persona as
    independence recorded one model run three times as three reviewers.
    """
    return INDEPENDENT if len(models) == 3 and len(set(models)) == 3 and all(models) else REPLICATED


def model_of(model_version: Any) -> str | None:
    """The model part of an evaluator's model version, ``<model>@<persona>/<prompt version>``."""
    text = str(model_version or "").strip()
    return (text.rsplit("@", 1)[0] if "@" in text else text) or None


def evaluator_model(evaluator: Any) -> Any:
    """The model an evaluator object runs, for :func:`independence_of`.

    A model-backed evaluator names it in its settings. Anything else -- the
    heuristic placeholders, a test double -- is told apart by its model version
    or, failing that, by being a different object: two placeholders are one
    rule applied twice, which the model version says.
    """
    settings = getattr(evaluator, "settings", None)
    ref = getattr(settings, "ref", None)
    if ref:
        return ref
    return model_of(getattr(evaluator, "model_version", None)) or getattr(evaluator, "identity", None) or id(evaluator)


def recorded_independence(entry: dict[str, Any]) -> str | None:
    """How independent a phase entry's three assessments were, read from the models that made them.

    Entries written before the rule above say ``independent_evaluators`` for
    three personas of one model; the model versions they stored say otherwise,
    and those win. An entry without three model versions keeps what it says.
    """
    models = [model_of((entry.get(slot) or {}).get("model_version")) for slot in _SLOTS]
    if all(models):
        return independence_of(models)
    return entry.get("evaluator_independence")


def summarize_votes(votes: list[str]) -> dict[str, Any]:
    if len(votes) != 3:
        raise ValueError("exactly three votes are required")
    for vote in votes:
        if vote not in VOTES:
            raise ValueError(f"unknown vote: {vote}")
    counts = {value: votes.count(value) for value in VOTES}
    top = max(counts.values())
    leaders = [value for value in VOTES if counts[value] == top]
    if top == 3:
        agreement = "3/3 agreement"
    elif top == 2:
        agreement = "2/3 agreement"
    else:
        agreement = "complete disagreement"
    recommendation = leaders[0] if len(leaders) == 1 and top >= 2 else "no consensus"
    dissent = [value for value in VOTES if counts[value] and value != recommendation]
    return {
        "recommendation": recommendation,
        "agreement": agreement,
        "votes": counts,
        "unanimous": top == 3,
        "dissenting_votes": dissent,
    }


def _agent_reason(agents: list[dict[str, Any]] | None) -> tuple[str | None, str | None]:
    """The exclusion reason the agents gave, by majority, and a rationale to go with it."""
    from collections import Counter

    reasons = Counter(str(a.get("exclusion_reason")) for a in (agents or [])
                      if a and a.get("decision") == "exclude" and a.get("exclusion_reason") in EXCLUSION_REASONS)
    rationale = next((a.get("rationale") for a in (agents or []) if a and a.get("decision") == "exclude"), None)
    if reasons:
        return reasons.most_common(1)[0][0], rationale
    return None, rationale


def _dissenting_exclusion(agents: list[dict[str, Any]] | None) -> dict[str, Any] | None:
    """An exclusion vote whose evidence checked out, among votes that did not carry.

    One exclusion criterion met is the whole answer on eligibility, so a record
    the majority included over a grounded exclusion is not settled by the count.
    A vote whose quote is not in the document is left out: it observed nothing.
    """
    for agent in agents or []:
        if not agent or agent.get("decision") != "exclude":
            continue
        if ((agent.get("verification") or {}).get("valid")) is False:
            continue
        return {"exclusion_reason": agent.get("exclusion_reason"),
                "criteria_evaluated": list(agent.get("criteria_evaluated") or []),
                "rationale": agent.get("rationale"), "agent": agent.get("agent")}
    return None


def _not_established(agents: list[dict[str, Any]] | None) -> list[str] | None:
    """The criteria the assessors' own judgements left open, in the order first named."""
    found: list[str] = []
    for agent in agents or []:
        for key in (agent or {}).get("not_established") or []:
            if key not in found:
                found.append(key)
    return found or None


def _exclusion_shown(agent: dict[str, Any] | None) -> bool:
    """Whether an exclusion vote rests on a quote found in the paper.

    Judged by the criterion the exclusion rests on, not by every quote the vote
    gave. An assessor that quoted a passage the verifier could not find while
    judging some other criterion has a defect in that judgement, not in its
    exclusion: reading the whole vote as unverified kept a report all three
    assessors had shown to fail a criterion, each with the quote in the paper.
    A vote that gave one verdict rather than judging each criterion has no
    deciding criterion, and is judged by all of its quotes, as before.
    """
    agent = agent or {}
    if agent.get("decision") != "exclude":
        return False
    key = str(agent.get("deciding_criterion") or "")
    judgements = agent.get("criterion_judgements")
    if judgements is not None and key:
        failing = "not_met" if key.startswith("I") else "met"
        return any(item.get("id") == key and item.get("judgement") == failing and item.get("grounded")
                   for item in judgements)
    return ((agent.get("verification") or {}).get("valid")) is not False


#: How many of the three assessors must exclude a report at full text, each on a criterion shown to fail.
#: Two, as at title and abstract: the rule the published evaluation scores. Three kept more eligible
#: reports and many more ineligible ones.
FULLTEXT_EXCLUSIONS = 2


def _fulltext_outcome(consensus: dict[str, Any], agents: list[dict[str, Any]] | None,
                      unverified: list[dict[str, Any]]) -> tuple[str, str, bool]:
    """``(decision, resolution_rule, needs_verification)`` at full text: include or exclude, never uncertain.

    Full-text review is where a report's eligibility is decided and nothing
    after it looks at an excluded report again. A report is excluded when a
    majority of the assessors (``FULLTEXT_EXCLUSIONS``) exclude it, each on a
    criterion shown to fail by a quote found in the paper; the criteria need
    not be the same. An exclusion whose own quote is not in the paper does not
    count towards the majority. An exclusion that one assessor did not join is
    flagged for a person, as it cannot be recovered downstream. Anything less
    keeps the report: a single exclusion, a criterion the paper did not settle,
    a quote that is not in the paper. Such a report is included and flagged,
    with the criteria it did not show, so a person checks it; if they exclude
    it, what was built on it is withdrawn (``decisions.revise``). It used to be
    left "uncertain", awaiting classification, which is not a decision at the
    one point where one has to be made.
    """
    votes = consensus.get("votes") or {}
    if agents:
        shown = sum(_exclusion_shown(agent) for agent in agents)
    else:
        shown = 0 if unverified else int(votes.get("exclude", 0))
    if shown >= 3:
        return "exclude", "every assessor excluded it on a criterion shown to fail", False
    if shown >= FULLTEXT_EXCLUSIONS:
        return "exclude", "a majority of the assessors excluded it on a criterion shown to fail", True
    clean = votes.get("include", 0) == 3 and not unverified and not _not_established(agents)
    if clean:
        return "include", "consensus", False
    return ("include", "kept: a report is excluded at full text only when a majority of the assessors show "
                       "it fails a criterion", True)


def votes_of_record(consensus: dict[str, Any], agents: list[dict[str, Any]] | None,
                    deliberation: dict[str, Any] | None) -> tuple[dict[str, Any], list[dict[str, Any]] | None, bool]:
    """``(consensus, votes, after_deliberation)``: the votes an automated rule counts.

    Where the assessors disagreed and argued for one round, the rule counts the
    positions they held after it; where they agreed at once, or could not argue,
    it counts the first round. An argument whose outcome nothing reads costs
    three model calls and changes nothing, so a review run without a reviewer
    counts it. The first round is still stored as it was, and the decision says
    which round it counted: agreement reached after the assessors read each
    other is not three independent assessments, and is never recorded as such.
    """
    positions = (deliberation or {}).get("positions") or []
    if len(positions) != 3 or not all((item or {}).get("decision") in VOTES for item in positions):
        return consensus, agents, False
    after = summarize_votes([item["decision"] for item in positions])
    after["independent"] = False
    return after, positions, True


def automated_decision(consensus: dict[str, Any], model_version: str,
                       agents: list[dict[str, Any]] | None = None, *, phase: str = "screening",
                       deliberation: dict[str, Any] | None = None) -> dict[str, Any]:
    """The consensus as a decision, for a protocol that screens without a reviewer.

    The votes counted are those after the round of argument where one ran, and
    the first-round votes otherwise: see :func:`votes_of_record`.

    Where the three evaluators do not agree, the record is *included*. At title
    and abstract a wrongly excluded record is never looked at again, while a
    wrongly included one is caught at full text, so disagreement resolves towards
    the recoverable error. The rule is recorded on the decision rather than left
    implicit, because it changes what the review's exclusion count means.

    At full text an exclusion also needs a majority, and each exclusion in it
    must rest on a quote found in the paper: see :func:`_fulltext_outcome`.
    """
    consensus, agents, deliberated = votes_of_record(consensus, agents, deliberation)
    recommendation = consensus.get("recommendation")
    resolved_by_rule = recommendation not in {"include", "exclude"}
    # A vote that survived verification can still rest on a citation that is not
    # in the document: the rule voids a vote only when most of what it cites is
    # absent, so an agreement built on one fabricated span reads as a clean
    # consensus. It is not one. The decision stands -- voiding it would trade a
    # citation defect for an exclusion, and at full text that is the error that
    # cannot be recovered -- but it is marked for a person to check, so it
    # leaves the automated path instead of closing silently.
    unverified = [agent for agent in (agents or [])
                  if ((agent or {}).get("verification") or {}).get("valid") is False]
    at_fulltext = phase == "eligibility"
    if at_fulltext:
        decision, rule, flagged = _fulltext_outcome(consensus, agents, unverified)
    else:
        decision = "include" if resolved_by_rule else recommendation
        # Three assessors who all answer "uncertain" agree, so the rule says which
        # of the two it applied: "no consensus" beside "3/3 agreement" read as a fault.
        unsure = "uncertain" if recommendation == "uncertain" else "no consensus"
        rule = f"{unsure} resolves to include" if resolved_by_rule else "consensus"
        flagged = False
    reason, rationale = _agent_reason(agents) if decision == "exclude" else (None, None)
    # The rule the evaluators are given is that one exclusion criterion met makes
    # the record ineligible. A majority can still include over one evaluator's
    # grounded exclusion, and the count is honoured; but that exclusion was an
    # observation, not an opinion, so the record is put in front of a person
    # rather than closed as a clean include.
    dissent = _dissenting_exclusion(agents) if decision == "include" else None
    return {
        "decision": decision,
        "automated": True,
        "reviewer": None,
        "source": "automated_consensus",
        "agreement": consensus.get("agreement"),
        "independent": bool(consensus.get("independent")),
        # Which round the rule counted: the positions after the argument, or the first round.
        "after_deliberation": deliberated,
        "resolution_rule": rule,
        # Which criterion the exclusion rests on, as the assessors' judgements named it.
        "deciding_criterion": next((a.get("deciding_criterion") for a in (agents or [])
                                    if a and a.get("decision") == "exclude" and a.get("deciding_criterion")
                                    and (not at_fulltext or _exclusion_shown(a))), None)
        if decision == "exclude" else None,
        # The inclusion criteria the paper did not show met, where it was kept anyway.
        "not_established": _not_established(agents) if at_fulltext and decision == "include" else None,
        "needs_verification": bool(flagged or unverified or dissent),
        "unverified_evidence": len(unverified) or None,
        "dissenting_exclusion": dissent,
        "model_version": model_version,
        # The same field a reviewer's decision carries, from the same taxonomy, so
        # PRISMA's reason breakdown is populated whoever decided. "other" when the
        # agents named none: an unnamed reason is not invented.
        "standardized_reason": (reason or "other") if decision == "exclude" else None,
        "free_text_reason": rationale if decision == "exclude" and not reason else None,
    }
