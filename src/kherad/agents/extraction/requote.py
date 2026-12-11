"""One more question, for the quotes of a relational extraction that are not in the report.

A model writing a quote from memory joins a table row's label to one of its cells,
or writes a sentence with the arm sizes it took from elsewhere put in. Both fail
verification, and a reviewer then checks that number by hand. The model is shown
each such quote once and asked for the passage as the report prints it. A new quote
is kept only when it is in the report *and* prints the numbers taken from it, so a
number the report never printed cannot pass by being re-quoted from a sentence
without it: that quote keeps failing, and the conflict stays for a person.
"""
from __future__ import annotations

import json
import math
import re
from collections.abc import Callable
from typing import Any

from kherad.domain.grounding import is_grounded
from kherad.infrastructure.llm import LLMRefusedError

#: The numbers each kind of item takes from its quote.
ARM_NUMBERS = ("n_randomised", "n_analysed")
RESULT_NUMBERS = ("n", "events", "mean", "sd", "se", "median", "q1", "q3", "min", "max",
                  "tp", "fp", "fn", "tn", "n_events", "n_non_events")
EFFECT_NUMBERS = ("value", "ci_low", "ci_high")


def _items(structured: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """Each quotable item by the name verification gives it: ``arm a1``, ``outcome o1``, ``result 3``."""
    items = {f"arm {arm.get('arm_id')}": arm for arm in structured.get("arms") or []}
    items.update({f"outcome {o.get('outcome_id')}": o for o in structured.get("outcomes") or []})
    items.update({f"result {index}": result for index, result in enumerate(structured.get("results") or [], 1)})
    return items


def _number(value: Any) -> float | None:
    if isinstance(value, bool):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def taken_numbers(where: str, item: dict[str, Any]) -> list[float]:
    """The numbers an item's quote has to print."""
    if where.startswith("arm "):
        names, effect = ARM_NUMBERS, {}
    elif where.startswith("result "):
        names, effect = RESULT_NUMBERS, item.get("effect") or {}
    else:
        return []
    values = [_number(item.get(name)) for name in names] + [_number(effect.get(name)) for name in EFFECT_NUMBERS]
    return [value for value in values if value is not None]


def prints(quote: str, numbers: list[float]) -> bool:
    """Whether a quote prints every one of these numbers, as reported or as a percentage."""
    printed = []
    for token in re.findall(r"-?\d+(?:[.,]\d+)?", quote.replace("−", "-")):
        try:
            printed.append(abs(float(token.replace(",", "."))))
        except ValueError:
            continue
    return all(any(math.isclose(x, abs(target), rel_tol=1e-9, abs_tol=1e-9)
                   for x in printed for target in (value, value * 100, value / 100)) for value in numbers)


def unfound(structured: dict[str, Any], document: str) -> dict[str, str]:
    """``where -> quote`` for every quote not in the document."""
    return {where: str(item["evidence_span"]) for where, item in _items(structured).items()
            if item.get("evidence_span") and not is_grounded(str(item["evidence_span"]), document)}


def apply_quotes(structured: dict[str, Any], answer: dict[str, Any], asked: dict[str, str],
                 document: str) -> list[str]:
    """Put each new quote in that is in the document and prints its item's numbers; what was replaced."""
    items = _items(structured)
    replaced = []
    for entry in answer.get("quotes") or []:
        if not isinstance(entry, dict):
            continue
        where, quote = str(entry.get("where") or ""), entry.get("evidence_span")
        if where not in asked or where not in items or not isinstance(quote, str) or not quote.strip():
            continue
        if is_grounded(quote, document) and prints(quote, taken_numbers(where, items[where])):
            items[where]["evidence_span"] = quote
            replaced.append(where)
    return replaced


def requote(client: Any, system: str, user: str, structured: dict[str, Any], document: str,
            question: Callable[[str], str]) -> dict[str, Any]:
    """``structured`` with the quotes not in the document asked for once more.

    ``question(quotes)`` is the follow-up, given the failing quotes as JSON. The
    items re-quoted are listed under ``requoted``; a question that fails leaves
    the extraction as it was, its quotes still failing.
    """
    asked = unfound(structured, document)
    if not asked:
        return structured
    listed = json.dumps([{"where": where, "evidence_span": quote} for where, quote in asked.items()], ensure_ascii=False)
    try:
        answer = client.complete_json(system, "\n".join([user, "", question(listed)]))
    except LLMRefusedError:   # as for a repair: no answer on the record
        raise
    except Exception:   # a follow-up that fails leaves the extraction as it was
        return structured
    replaced = apply_quotes(structured, answer if isinstance(answer, dict) else {}, asked, document)
    if replaced:
        structured["requoted"] = replaced
    return structured
