"""Full-text eligibility as a rule over per-criterion judgements.

An assessor is asked about each criterion on its own -- met, not met, or not
reported -- with a verbatim quote for every judgement that claims something
about the paper. The report's outcome is then derived, not asked for:

* one exclusion criterion shown to apply, or one inclusion criterion shown not
  to be met, excludes, and names that criterion (the first in protocol order,
  as a hierarchical checklist would);
* every inclusion criterion shown to be met, and no exclusion shown to apply,
  includes;
* anything else is *not established*, and the report is kept: include, with
  the criteria the text did not settle listed as ``not_established``, so a
  person can see what to check. Full-text review ends in include or exclude,
  and the one error it must not make is to throw away a study that could be
  eligible: an exclusion needs a criterion shown to fail, and "the text did
  not say" shows nothing (MECIR C41: an exclusion's reason has to be true of
  the study). An included report that should not be is caught when a person
  checks it; an excluded one is never seen again.

A judgement whose quote is not in the document observed nothing and is read as
not reported: an unverifiable claim can neither include nor exclude.

A paper too long to read in one request is read in parts, and a criterion is
then judged once per part. The judgements are combined per criterion: met
anywhere is met (a criterion is met when any cohort, arm or analysis meets it,
and one exclusion shown to apply anywhere applies), otherwise not met anywhere
is not met, otherwise it is not reported.

Title and abstract screening uses the same rule over the criteria an abstract
can settle (:func:`aggregate_screening`), with the rest left to the full text.

The protocol lists sometimes hold more than criteria: a heading ("### Inclusion
Criteria"), an introduction ("... if it meets all of the following:"), or a
procedural rule ("Unclear / human review when ..."), and one protocol repeated
its rules in both lists. Presented as "ALL must be met", each of those becomes a
condition no paper can satisfy. :func:`structure_criteria` separates them.
"""
from __future__ import annotations

import re
from typing import Any, Iterable

JUDGEMENTS = ("met", "not_met", "not_reported")

_NUMBERED = re.compile(r"^\s*(?:[-*•]\s*)?(?:\*\*)?\(?\d{1,2}[.)]\s*\S")
_HEADING = re.compile(r"^\s*#{1,6}\s")


def _is_heading(item: str) -> bool:
    text = item.strip()
    return bool(_HEADING.match(text)) or (text.endswith(":") and not _NUMBERED.match(text))


def _clean(item: str) -> str:
    return re.sub(r"\s+", " ", str(item or "")).strip()


def structure_criteria(inclusion: Iterable[Any], exclusion: Iterable[Any]) -> dict[str, list[str]]:
    """``{"inclusion": [...], "exclusion": [...], "notes": [...]}`` from the protocol's two lists.

    Headings and introductions are dropped. In a list that numbers its items,
    the unnumbered ones are notes -- instructions about how to apply the
    criteria, shown to the assessor as such -- and an item that appears in both
    lists is a note too, since no condition is both an inclusion and an
    exclusion. The protocol itself is untouched; this is how it is presented.
    """
    inc = [_clean(i) for i in inclusion or [] if _clean(i)]
    exc = [_clean(i) for i in exclusion or [] if _clean(i)]
    shared = set(inc) & set(exc)
    notes: list[str] = []

    def split(items: list[str]) -> list[str]:
        items = [i for i in items if not _is_heading(i)]
        numbered = any(_NUMBERED.match(i) for i in items)
        kept = []
        for item in items:
            if item in shared or (numbered and not _NUMBERED.match(item)):
                if item not in notes:
                    notes.append(item)
            else:
                kept.append(item)
        return kept

    return {"inclusion": split(inc), "exclusion": split(exc), "notes": notes}


def criterion_ids(structured: dict[str, list[str]]) -> dict[str, str]:
    """``{"I1": text, ..., "E1": text, ...}`` in protocol order."""
    ids = {f"I{n}": text for n, text in enumerate(structured.get("inclusion") or [], 1)}
    ids.update({f"E{n}": text for n, text in enumerate(structured.get("exclusion") or [], 1)})
    return ids


def unjudged(answer: dict[str, Any], asked: Iterable[str]) -> list[str]:
    """The asked criteria an answer's per-criterion list leaves out, in protocol order.

    A screener that stops at the first failed inclusion criterion has still
    voted, but on less than the protocol: the exclusions it never read cannot
    have been weighed. Every answer is completed before it is counted.
    """
    items = answer.get("criteria")
    asked = list(asked)
    if not isinstance(items, list):
        return asked
    given = {str(item.get("id") or "").strip().upper() for item in items if isinstance(item, dict)}
    return [key for key in asked if key not in given]


def with_judgements(answer: dict[str, Any], more: dict[str, Any], wanted: Iterable[str]) -> dict[str, Any]:
    """``answer`` with ``more``'s judgements of the ``wanted`` criteria added; nothing it judged is replaced."""
    wanted = {key.upper() for key in wanted}
    extra = [item for item in (more.get("criteria") or []) if isinstance(item, dict)
             and str(item.get("id") or "").strip().upper() in wanted]
    return {**answer, "criteria": [*(answer.get("criteria") or []), *extra]} if extra else answer


def _by_id(judgements: list[dict[str, Any]], ids: dict[str, str]) -> dict[str, dict[str, Any]]:
    """The first judgement given for each known criterion."""
    by_id: dict[str, dict[str, Any]] = {}
    for item in judgements:
        key = str(item.get("id") or "").strip().upper()
        if key in ids and key not in by_id:
            by_id[key] = item
    return by_id


def _settled(key: str, item: dict[str, Any], values: tuple[str, ...], unsettled: str) -> str:
    """A judgement as the evidence supports it: ``unsettled`` when its quote is missing or not found.

    Claiming a criterion is met or not met needs the passage that shows it; an
    exclusion criterion that does not apply is the one claim that can rest on
    the whole text rather than on one sentence of it.
    """
    judgement = item.get("judgement") if item.get("judgement") in values else unsettled
    if judgement not in {"met", "not_met"}:
        return judgement
    if item.get("grounded") is False:
        return unsettled
    needs_quote = not (key.startswith("E") and judgement == "not_met")
    if needs_quote and not item.get("grounded"):
        return unsettled
    return judgement


def _first_failing(keys: Iterable[str], outcome: dict[str, str]) -> str | None:
    """The first criterion, in protocol order, that excludes: an inclusion not met or an exclusion met."""
    return next((key for key in keys if (key.startswith("I") and outcome[key] == "not_met")
                 or (key.startswith("E") and outcome[key] == "met")), None)


def aggregate(judgements: list[dict[str, Any]], structured: dict[str, list[str]]) -> dict[str, Any]:
    """One assessor's outcome from its per-criterion judgements.

    Each judgement is ``{"id", "judgement", "grounded"}``; ``grounded`` is
    whether its quote was found in the document (None where no quote was
    needed); a criterion may be judged more than once, once per part read.
    Returns ``{"decision", "deciding_criterion", "not_established"}``; the
    decision is include or exclude, and an include with ``not_established``
    is one the paper did not show eligible, kept rather than thrown away.
    """
    ids = criterion_ids(structured)
    every: dict[str, list[dict[str, Any]]] = {}
    for item in judgements:
        key = str(item.get("id") or "").strip().upper()
        if key in ids:
            every.setdefault(key, []).append(item)
    outcome = {}
    for key in ids:
        found = {_settled(key, item, JUDGEMENTS, "not_reported") for item in every.get(key) or [{}]}
        outcome[key] = "met" if "met" in found else "not_met" if "not_met" in found else "not_reported"
    failing = _first_failing(ids, outcome)
    if failing:
        return {"decision": "exclude", "deciding_criterion": failing, "not_established": []}
    missing = [key for key in ids if key.startswith("I") and outcome[key] != "met"]
    if not missing:
        return {"decision": "include", "deciding_criterion": None, "not_established": []}
    return {"decision": "include", "deciding_criterion": None, "not_established": missing}


def exclusion_reason(outcome: dict[str, Any], ids: dict[str, str],
                     given: tuple[str | None, str | None] | None = None) -> tuple[str | None, str | None]:
    """The exclusion reason and its wording for an outcome of :func:`aggregate`; ``(None, None)`` unless it excludes.

    The reason the assessor gave (``given``, a normalised ``(reason, wording)``)
    is kept; where it gave none, "other" with the deciding criterion's text.
    """
    if outcome["decision"] != "exclude":
        return None, None
    reason, wording = given or (None, None)
    if not reason:
        return "other", ids.get(outcome["deciding_criterion"] or "")
    return reason, wording


# ------------------------------------------------------------------ screening
#
# Title and abstract are judged the same way, with two differences that follow
# from what an abstract can show. Some criteria it cannot settle at all --
# peer-review status, a sub-model reported separately, the recording setting --
# and the protocol says which (``fulltext_only_criteria``); those are not asked
# at screening, because a criterion no abstract can meet makes "include"
# unreachable, and every record, plausible or not, then arrived at "uncertain".
# And "not reported" is split in two: ``unclear`` (the abstract touches the
# criterion but does not settle it) and ``absent`` (it says nothing about it),
# because an abstract silent on the review's core exposure and one silent on
# the participants' age are different kinds of silence. Neither excludes on a
# screener's word. The one exception is a *core* criterion (``core_criteria``):
# an abstract that never mentions the review's exposure is excluded, but only
# when a search of the abstract for the concept's terms confirms the silence.

SCREENING_JUDGEMENTS = ("met", "not_met", "unclear", "absent")


def deferred_criteria(structured: dict[str, list[str]], fulltext_only: Iterable[Any] | None) -> list[str]:
    """The criterion ids, in protocol order, that the protocol leaves to the full text.

    Matched on the criterion's text as the assessor is shown it (whitespace
    collapsed), so a tag follows its criterion when the lists are reordered.
    """
    tagged = {_clean(item) for item in fulltext_only or [] if _clean(item)}
    return [key for key, text in criterion_ids(structured).items() if text in tagged]


def unmatched_fulltext_only(fulltext_only: Iterable[Any] | None, inclusion: Iterable[Any],
                            exclusion: Iterable[Any]) -> list[str]:
    """Tags that name no criterion the assessors are shown: a stale or mistyped tag."""
    known = set(criterion_ids(structure_criteria(inclusion, exclusion)).values())
    return [_clean(item) for item in fulltext_only or [] if _clean(item) and _clean(item) not in known]


def core_criteria(structured: dict[str, list[str]], core: Iterable[Any] | None) -> dict[str, dict[str, Any]]:
    """``{"I3": {"terms": [...], "reason": ...}}``: the protocol's core concepts, by criterion id.

    A core concept is an inclusion criterion the review cannot do without --
    its exposure, its population -- together with the words by which a record
    about it would say so. Matched on the criterion's text like a full-text
    tag. Only inclusion criteria can be core: an exclusion criterion a record
    never mentions is one that does not apply.
    """
    by_text = {text: key for key, text in criterion_ids(structured).items() if key.startswith("I")}
    found: dict[str, dict[str, Any]] = {}
    for item in core or []:
        if not isinstance(item, dict):
            continue
        key = by_text.get(_clean(item.get("criterion")))
        terms = [str(term).strip() for term in item.get("terms") or [] if str(term).strip()]
        if key and terms:
            found[key] = {"terms": terms, "reason": item.get("reason") or None}
    return found


def aggregate_screening(judgements: list[dict[str, Any]], structured: dict[str, list[str]],
                        deferred: Iterable[str] = (), core: Iterable[str] = ()) -> dict[str, Any]:
    """One screener's outcome from its per-criterion judgements on a title and abstract.

    * a criterion judged at screening that is shown to fail (an inclusion not
      met, an exclusion met, each with a quote found in the record) excludes,
      and names the first such criterion in protocol order;
    * so does a core criterion the record never mentions: judged ``absent``
      *and* confirmed by the calling tool, which found none of the concept's
      terms in an abstract (``absence_confirmed``). The screener's word alone
      never excludes on silence, and neither does the term search alone;
    * every inclusion criterion judged at screening shown to be met, and no
      exclusion shown to apply, includes: the record goes on to full text;
    * anything else is uncertain, with the inclusion criteria left open.

    Deferred criteria are neither asked nor counted, whatever a screener said
    about them. A protocol that defers every inclusion criterion never includes
    on nothing: the record is uncertain, and the reviewer (or the protocol's
    rule for uncertain records) decides. Returns ``{"decision",
    "deciding_criterion", "not_established", "absent", "unmentioned"}``;
    ``unmentioned`` says the exclusion rests on a confirmed absence rather
    than a quote.
    """
    ids = criterion_ids(structured)
    skipped = set(deferred)
    judged = [key for key in ids if key not in skipped]
    by_id = _by_id(judgements, ids)
    outcome = {key: _settled(key, by_id.get(key) or {}, SCREENING_JUDGEMENTS, "unclear") for key in judged}
    absent = [key for key in judged if outcome[key] == "absent"]
    core_ids = set(core)
    unmentioned = {key for key in absent if key in core_ids and (by_id.get(key) or {}).get("absence_confirmed")}
    failing = next((key for key in judged if key in unmentioned or key == _first_failing([key], outcome)), None)
    if failing:
        return {"decision": "exclude", "deciding_criterion": failing, "not_established": [], "absent": absent,
                "unmentioned": failing in unmentioned}
    inclusion = [key for key in judged if key.startswith("I")]
    missing = [key for key in inclusion if outcome[key] != "met"]
    if inclusion and not missing:
        return {"decision": "include", "deciding_criterion": None, "not_established": [], "absent": absent,
                "unmentioned": False}
    return {"decision": "uncertain", "deciding_criterion": None, "not_established": missing, "absent": absent,
            "unmentioned": False}
