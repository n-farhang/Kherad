"""Which free-text descriptions name the same thing.

A synthesis groups studies by what they measured, and papers do not name
outcomes the same way: "MDD presence defined by PHQ-9 >= 10", "depression
screening" and "classify a user as depressed or not depressed" are one
outcome for a review of depression detection, and grouping on the strings
made each a group of one. Deciding that they are one is a judgement, so it
is made in one place, recorded with its reasons, and shown to the reviewer
at the synthesis gate before anything pooled on it is approved.

Two harmonisers share one contract, ``harmoniser(values, categories=...,
context=...) -> Harmonisation``:

* :class:`LexicalHarmoniser`, the default and the fallback: it folds case,
  punctuation and articles, reads a duration in any unit into one spelling,
  and assigns a value to a reviewer-named category only when every word of the
  category's name occurs in it. It never merges two differently worded
  outcomes on its own, so without categories or a model it is conservative to
  a fault -- the correct failure for a synthesis.
* :class:`~kherad.agents.synthesis.evaluator.LLMHarmoniser`, which asks a
  model, and whose answer is checked here: every value is placed exactly once,
  and a value the model dropped keeps a group of its own. A dimension of which
  it placed nothing is asked once more; if it is still unplaced it is named
  in ``unplaced``, and the synthesis stage warns, because its grouping is then
  the lexical one and nothing says so but a note. It is also shown what the
  reports say of a value beyond its name (:func:`described`): an arm called
  "Control group" is placed by what it was given.
"""
from __future__ import annotations

from typing import Any

from kherad.domain.evidence.horizons import fold, horizon_label

#: The dimension parsed as a duration rather than read as words.
HORIZON_DIMENSIONS = frozenset({"time_horizon", "timepoint", "follow_up"})
NOT_REPORTED = "not reported"


def lexical_category(dimension: str, value: Any, categories: list[str] | None = None,
                     aliases: dict[str, list[str]] | None = None) -> str:
    """The category a value falls in: every word of a category's name, or of one of its other names, occurs in it.

    The longest name is tried first, so "type 2 diabetes" wins over "diabetes".
    """
    if value is None or not str(value).strip():
        return NOT_REPORTED
    if dimension in HORIZON_DIMENSIONS:
        return horizon_label(value) or NOT_REPORTED
    folded = fold(value)
    names = [(name, category) for category in categories or []
             for name in [category, *((aliases or {}).get(category) or [])]]
    for name, category in sorted(names, key=lambda pair: -len(fold(pair[0]))):
        words = fold(name).split()
        if words and all(word in folded.split() for word in words):
            return category
    return folded or NOT_REPORTED


def _grouped(mapping: dict[str, str], rationale: str) -> list[dict[str, Any]]:
    members: dict[str, list[str]] = {}
    for value, category in mapping.items():
        members.setdefault(category, []).append(value)
    return [{"category": category, "members": sorted(values), "rationale": rationale}
            for category, values in sorted(members.items())]


class LexicalHarmoniser:
    model_version = "lexical-harmoniser-v1"

    def __call__(self, values: dict[str, list[Any]], *, categories: dict[str, list[str]] | None = None,
                 context: str = "", aliases: dict[str, dict[str, list[str]]] | None = None,
                 definitions: dict[str, str] | None = None,
                 described: dict[str, dict[str, list[str]]] | None = None) -> dict[str, Any]:
        mapping: dict[str, dict[str, str]] = {}
        described: dict[str, list[dict[str, Any]]] = {}
        for dimension, items in values.items():
            named = (categories or {}).get(dimension)
            mapping[dimension] = {str(v): lexical_category(dimension, v, named, (aliases or {}).get(dimension))
                                  for v in items}
            described[dimension] = _grouped(
                mapping[dimension],
                "same duration in another unit" if dimension in HORIZON_DIMENSIONS else
                "the same words, or every word of a reviewer-named category" if named else
                "the same words once case, punctuation and articles are folded")
        return {"method": "lexical", "model_version": self.model_version, "mapping": mapping,
                "categories": described, "notes": []}


def checked(values: dict[str, list[Any]], proposed: dict[str, Any], *, method: str, model_version: str,
            categories: dict[str, list[str]] | None = None,
            aliases: dict[str, dict[str, list[str]]] | None = None) -> dict[str, Any]:
    """A model's grouping, made total and single-valued, with what was repaired said.

    ``proposed`` is ``{dimension: [{"category", "members", "rationale"}]}``.
    """
    mapping: dict[str, dict[str, str]] = {}
    described: dict[str, list[dict[str, Any]]] = {}
    notes: list[str] = []
    lexical: dict[str, int] = {}
    for dimension, items in values.items():
        wanted = {str(v) for v in items}
        placed: dict[str, str] = {}
        reasons: dict[str, str] = {}
        for entry in proposed.get(dimension) or []:
            if not isinstance(entry, dict):
                continue
            category = str(entry.get("category") or "").strip()
            if not category:
                continue
            for member in entry.get("members") or []:
                member = str(member)
                if member in wanted and member not in placed:
                    placed[member] = category
            reasons[category] = str(entry.get("rationale") or "")
        missing = sorted(wanted - set(placed))
        for value in missing:
            placed[value] = lexical_category(dimension, value, (categories or {}).get(dimension),
                                             (aliases or {}).get(dimension))
        if missing:
            notes.append(f"{dimension}: {len(missing)} value(s) the model did not place were grouped lexically")
            lexical[dimension] = len(missing)
        mapping[dimension] = placed
        groups = _grouped(placed, "")
        for group in groups:
            group["rationale"] = reasons.get(group["category"]) or "grouped lexically"
        described[dimension] = groups
    return {"method": method, "model_version": model_version, "mapping": mapping, "categories": described,
            "notes": notes, "lexical": lexical}


def same_categories(proposed: Any, categories: dict[str, list[str]] | None) -> dict[str, list[dict[str, Any]]]:
    """The reviewer's categories a model read as one thing, kept only where the answer can be trusted to mean it.

    ``proposed`` is ``{dimension: [{"categories": [name, name, ...], "rationale": "..."}]}``.
    A review may analyse one comparison, or one outcome, twice under two names --
    "NIPPV versus NCPAP" and, stratified by country, "NIPPV versus CPAP" -- and a
    trial's result placed under one name is then missing from every analysis under
    the other. Only the reviewer's own names count, copied exactly, two or more of
    them, in one dimension; a name given in two sets joins them, since "the same
    thing" is transitive. Anything else in the answer is dropped, never guessed at.
    """
    out: dict[str, list[dict[str, Any]]] = {}
    for dimension, entries in (proposed.items() if isinstance(proposed, dict) else ()):
        declared = {str(name) for name in (categories or {}).get(dimension) or []}
        sets: list[tuple[set[str], list[str]]] = []
        for entry in entries if isinstance(entries, list) else ():
            if not isinstance(entry, dict):
                continue
            names = {str(name) for name in entry.get("categories") or [] if str(name) in declared}
            if len(names) < 2:
                continue
            reasons = [str(entry.get("rationale") or "")]
            for other, said in [pair for pair in sets if pair[0] & names]:
                names |= other
                reasons = said + reasons
                sets.remove((other, said))
            sets.append((names, reasons))
        if sets:
            # In the reviewer's order, so the record does not move between runs.
            order = {name: i for i, name in enumerate((categories or {}).get(dimension) or [])}
            out[dimension] = [{"categories": sorted(names, key=lambda n: order.get(n, 0)),
                               "rationale": "; ".join(r for r in reasons if r)}
                              for names, reasons in sorted(sets, key=lambda pair: min(order.get(n, 0) for n in pair[0]))]
    return out


#: What a set the reviewer declared says of itself, where a model's set gives its reason.
DECLARED = "declared by the reviewer"


def with_declared(read: dict[str, list[dict[str, Any]]] | None, declared: dict[str, list[list[str]]] | None,
                  categories: dict[str, list[str]] | None) -> dict[str, list[dict[str, Any]]]:
    """What the harmoniser read as one thing, joined with what the reviewer declared one thing.

    ``declared`` is the strategy's ``same_categories``, ``{dimension: [[name, name, ...]]}``.
    The reviewer's sets come first and say so in their rationale, so a reader of the
    synthesis can tell a person's statement from a model's reading; a set of each that
    shares a name is one set, with both reasons.
    """
    proposed: dict[str, list[dict[str, Any]]] = {}
    for dimension, sets in (declared or {}).items():
        proposed[dimension] = [{"categories": list(names), "rationale": DECLARED} for names in sets]
    for dimension, entries in (read or {}).items():
        proposed.setdefault(dimension, []).extend(entries)
    return same_categories(proposed, categories)


def same_as(same: dict[str, list[dict[str, Any]]] | None, dimension: str) -> dict[str, tuple[str, ...]]:
    """Each category of a dimension with the others it was read as one with."""
    found: dict[str, tuple[str, ...]] = {}
    for entry in (same or {}).get(dimension) or []:
        names = [str(name) for name in entry.get("categories") or []]
        for name in names:
            found[name] = tuple(n for n in names if n != name)
    return found


def also_categories(proposed: Any, values: dict[str, list[Any]], categories: dict[str, list[str]] | None,
                    mapping: dict[str, dict[str, str]]) -> dict[str, dict[str, list[str]]]:
    """Each value the model read as meeting other reviewer categories besides the one it was placed under.

    ``proposed`` is ``{dimension: [{"value": value, "categories": [name, ...], "rationale": "..."}]}``.
    A review counts one result under every outcome it meets -- a myocardial
    infarction under cardiovascular events and under serious adverse events --
    and a harmoniser that may name one category only sent such a value to
    "other:", where neither analysis had it. Only values given and the reviewer's
    own names count, never the category the value was placed under; anything else
    in the answer is dropped, never guessed at.
    """
    out: dict[str, dict[str, list[str]]] = {}
    for dimension, entries in (proposed.items() if isinstance(proposed, dict) else ()):
        declared = [str(name) for name in (categories or {}).get(dimension) or []]
        given = {str(v) for v in values.get(dimension) or []}
        for entry in entries if isinstance(entries, list) else ():
            if not isinstance(entry, dict) or str(entry.get("value")) not in given:
                continue
            value = str(entry["value"])
            own = (mapping.get(dimension) or {}).get(value)
            names = [n for n in declared if n in {str(c) for c in entry.get("categories") or []} and n != own]
            if names:
                known = out.setdefault(dimension, {}).setdefault(value, [])
                known.extend(n for n in names if n not in known)
    return out


def placed_by_also(result: dict[str, Any], categories: dict[str, list[str]] | None) -> dict[str, Any]:
    """A value the model put under 'other:' while reading it as meeting reviewer categories, placed under the first.

    Its 'other:' category would set it apart from the synthesis, so the copies
    under the categories it meets would be all there is of it; placing it under
    the first and keeping the rest in ``also`` says the same thing once.
    """
    also = result.get("also") or {}
    for dimension, placed in also.items():
        declared = set((categories or {}).get(dimension) or [])
        mapping = (result.get("mapping") or {}).get(dimension) or {}
        for value, names in list(placed.items()):
            if mapping.get(value) in declared:
                continue
            mapping[value] = names[0]
            if names[1:]:
                placed[value] = names[1:]
            else:
                del placed[value]
        reasons = {group["category"]: group.get("rationale") or "" for group in (result.get("categories") or {}).get(dimension) or []}
        groups = _grouped(mapping, "")
        for group in groups:
            group["rationale"] = reasons.get(group["category"]) or "read as meeting this category too"
        result.setdefault("categories", {})[dimension] = groups
    result["also"] = {dimension: placed for dimension, placed in also.items() if placed}
    if not result["also"]:
        del result["also"]
    return result


def unplaced(values: dict[str, list[Any]], result: dict[str, Any]) -> list[str]:
    """The dimensions of which the model placed no value at all: grouped by their words alone."""
    counts = result.get("lexical") or {}
    return sorted(dim for dim, items in values.items()
                  if items and counts.get(dim, 0) >= len({str(v) for v in items}))


#: How many reports' descriptions of one value are passed on.
DESCRIBED_MAX = 4


def described(measures: list[dict[str, Any]], dimensions: list[str]) -> dict[str, dict[str, list[str]]]:
    """What the reports say of a dimension's values beyond their names: ``{dimension: {value: [said]}}``.

    A measure carries it beside the value, as ``<dimension>_detail``. Two reports may use
    one name for different things, so a value keeps what each said of it.
    """
    out: dict[str, dict[str, list[str]]] = {}
    for dimension in dimensions:
        said: dict[str, set[str]] = {}
        for measure in measures:
            labels = measure.get("labels") or {}
            value, detail = labels.get(dimension), labels.get(f"{dimension}_detail")
            if value not in (None, "") and detail:
                said.setdefault(str(value), set()).add(str(detail))
        if said:
            out[dimension] = {value: sorted(details)[:DESCRIBED_MAX] for value, details in sorted(said.items())}
    return out
