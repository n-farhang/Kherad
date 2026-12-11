"""Letting three screeners argue, without letting the argument become the answer.

Three independent screeners disagreeing is information: it says the record is
genuinely hard, or that the criteria are ambiguous on it. Making them talk can
turn that into something better — a screener who missed a sentence is shown it,
a screener who misread a criterion is corrected — or into something much worse,
three screeners talking each other into a confident shared error with no trace
that any of them ever disagreed.

Two rules keep the second from being mistaken for agreement:

* **The independent round is never overwritten.** What each screener said before
  seeing the others survives verbatim in ``agent_decision_a/b/c``. Deliberation
  is recorded beside it, never in place of it.
* **Agreement after deliberation is reported as its own thing.** Three screeners
  who agree after reading each other are not three screeners who agreed
  independently; the second is evidence and the first is a conversation. They are
  summarised separately and labelled, so nothing downstream and no reviewer can
  read a converged vote as an independent one.

Where a reviewer decides, deliberation never decides the record. It runs before
the human, not instead of them: the reviewer gets the disagreement, the arguments,
and who moved. A screener that changed its mind is the most interesting thing on
the page, and the reviewer should see whether it changed on evidence or on being
outnumbered.

Where the protocol runs the stage without a reviewer, the automated rule counts
the positions held after the argument (``domain.consensus.votes_of_record``): an
argument nothing reads costs three model calls and changes nothing. The decision
says so in ``after_deliberation`` and is never marked independent.
"""
from __future__ import annotations

from typing import Any

from kherad.domain.consensus import summarize_votes

#: Slot labels shown to the screeners during deliberation. Deliberately not the
#: agent_decision_a/b/c keys: a screener should argue with a position, not with a
#: name it might defer to.
SLOT_LABELS = ("Screener 1", "Screener 2", "Screener 3")


def needs_deliberation(consensus: dict[str, Any]) -> bool:
    """Whether the screeners disagreed enough to be worth making them talk.

    Unanimity is left alone: there is nothing to argue about, and prompting three
    agreeing screeners to reconsider invites them to invent a disagreement.
    """
    return not consensus.get("unanimous", False)


def peer_briefs(decisions: list[dict[str, Any]], index: int) -> list[dict[str, Any]]:
    """What screener ``index`` is shown about the others.

    Carries each peer's decision, its judgements, quoted evidence and reasoning — enough
    to be persuaded by, or to answer. Not the peer's identity or model: the
    argument should turn on the record, not on whose it is.
    """
    briefs = []
    for position, decision in enumerate(decisions):
        if position == index:
            continue
        briefs.append({
            "label": SLOT_LABELS[position],
            "focus": decision.get("focus") or "",
            "decision": decision.get("decision"),
            "evidence_span": decision.get("evidence_span") or joined_evidence(decision.get("evidence")),
            "rationale": decision.get("rationale"),
            "uncertainty": decision.get("uncertainty"),
            # Per criterion, where the screener judged them one at a time, so an
            # argument can be about the criterion the screeners actually differ on.
            "criterion_judgements": decision.get("criterion_judgements"),
        })
    return briefs


def joined_evidence(evidence: Any) -> str | None:
    """A full-text vote's quotes as one string, criterion by criterion, for a brief."""
    if not isinstance(evidence, list) or not evidence:
        return None
    parts = []
    for item in evidence:
        if isinstance(item, dict) and item.get("span"):
            parts.append(f"{item.get('criterion') or 'evidence'}: \u201c{item['span']}\u201d")
    return "; ".join(parts) or None


def position_change(before: dict[str, Any], after: dict[str, Any]) -> str:
    """``held``, ``moved``, or ``withdrew`` — what one screener did with the argument."""
    if before.get("decision") == after.get("decision"):
        return "held"
    if after.get("decision") == "uncertain":
        return "withdrew"
    return "moved"


def summarize_deliberation(before: list[dict[str, Any]], after: list[dict[str, Any]]) -> dict[str, Any]:
    """A deterministic account of what the argument did, computed rather than asked for.

    ``converged`` says only that the votes now match. It is not a quality signal
    and is deliberately not folded into confidence anywhere: unanimity produced by
    discussion is the outcome this module exists to keep distinguishable from
    unanimity produced by three independent reads.
    """
    if len(before) != 3 or len(after) != 3:
        raise ValueError("deliberation summarises exactly three positions")
    changes = [position_change(b, a) for b, a in zip(before, after)]
    prior = summarize_votes([str(item.get("decision")) for item in before])
    post = summarize_votes([str(item.get("decision")) for item in after])
    return {
        "rounds": 1,
        "changes": changes,
        "moved": sum(1 for change in changes if change != "held"),
        "prior_agreement": prior["agreement"],
        "agreement": post["agreement"],
        "recommendation": post["recommendation"],
        "votes": post["votes"],
        "converged": post["unanimous"] and not prior["unanimous"],
        "persisted_disagreement": not post["unanimous"],
        # Said in the payload rather than left to the reader, because this is the
        # one thing about a deliberated vote that is easy to forget downstream.
        "note": ("Positions here were taken after each screener read the others. Agreement "
                 "among them is not independent agreement and must not be counted as three "
                 "independent assessments; the independent round is recorded separately."),
    }
