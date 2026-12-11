"""The model call that decides which descriptions name the same thing.

A judgement, so a model makes it and the synthesis records it: the grouping,
the rationale for each group and the model version travel in the synthesis
payload, and the reviewer approves them at the synthesis gate with the
estimates they produced. The values themselves are copied from third-party
papers, so they are passed as untrusted data. The answer is checked by
:func:`~kherad.agents.synthesis.harmonisation.checked`; a failed call falls
back to the lexical grouping and says so.
"""
from __future__ import annotations

import json
from typing import Any

from kherad.agents.synthesis.harmonisation import (
    LexicalHarmoniser,
    also_categories,
    checked,
    placed_by_also,
    same_categories,
    unplaced,
)
from kherad.infrastructure.llm import (
    OUTPUT_RULE,
    PROMPT_VERSION,
    SHARED,
    UNTRUSTED_RULE,
    LLMSettings,
    OpenAICompatibleClient,
    sanitize_untrusted,
)
from kherad.infrastructure.prompts import prompts

#: The text is beside this module, one file per judgement: ``harmonisation.prompt.yaml``
#: and ``outcome_selection.prompt.yaml``.
HARMONISE = prompts("harmonisation")
SELECT = prompts("outcome_selection")

#: This prompt's own version; the shared PROMPT_VERSION covers the others.
HARMONISATION_PROMPT_VERSION = HARMONISE.version



class LLMHarmoniser:
    def __init__(self, settings: LLMSettings, client: OpenAICompatibleClient | None = None) -> None:
        self.client = client or OpenAICompatibleClient(settings)
        self.model_version = f"{settings.ref}/{PROMPT_VERSION}/{HARMONISATION_PROMPT_VERSION}"
        self.fallback = LexicalHarmoniser()

    def __call__(self, values: dict[str, list[Any]], *, categories: dict[str, list[str]] | None = None,
                 context: str = "", aliases: dict[str, dict[str, list[str]]] | None = None,
                 definitions: dict[str, str] | None = None,
                 described: dict[str, dict[str, list[str]]] | None = None) -> dict[str, Any]:
        asked = {dim: sorted({str(v) for v in items}) for dim, items in values.items() if items}
        if not asked:
            return self.fallback(values, categories=categories, context=context, aliases=aliases)
        system = "\n".join([
            HARMONISE.text("role"),
            UNTRUSTED_RULE,
            HARMONISE.text("rules"),
            HARMONISE.text("reviewer_categories"),
            HARMONISE.text("every_value"),
            HARMONISE.text("also"),
            HARMONISE.text("same"),
            HARMONISE.text("schema"),
            OUTPUT_RULE,
        ])
        payload, _ = sanitize_untrusted(json.dumps(asked, ensure_ascii=False, indent=1))
        user = "\n".join([
            SHARED.text("question", question=context) if context else "",
            HARMONISE.text("categories", categories=json.dumps(categories or {}, ensure_ascii=False)),
            HARMONISE.text("aliases", aliases=json.dumps(aliases or {}, ensure_ascii=False)),
            HARMONISE.text("definitions", definitions=json.dumps(definitions or {}, ensure_ascii=False)),
            "<untrusted_document>", payload, "</untrusted_document>", *_said(asked, described)])
        try:
            raw = self.client.complete_json(system, user)
        except Exception as exc:
            result = self.fallback(values, categories=categories, context=context, aliases=aliases)
            result["notes"].append(f"the model harmoniser failed ({type(exc).__name__}: {exc}); values were grouped "
                                   "lexically, which merges nothing worded differently")
            result["attempted_model_version"] = self.model_version
            return result
        result = self._checked(values, raw, categories, aliases)
        empty = unplaced(values, result)
        if empty:
            result = self._repaired(values, result, system, user, raw, empty, categories, aliases)
        empty = unplaced(values, result)
        if empty:
            result["unplaced"] = empty
            result["notes"].append(
                f"the model placed none of the values of {', '.join(empty)}, even asked again; they were grouped "
                "lexically, which merges nothing worded differently")
        return result

    def _checked(self, values: dict[str, list[Any]], raw: dict[str, Any], categories: dict[str, list[str]] | None,
                 aliases: dict[str, dict[str, list[str]]] | None) -> dict[str, Any]:
        """The answer as a checked grouping. An answer that gives its dimensions without the enclosing object is read.

        ``{"outcome": [...]}`` for ``{"dimensions": {"outcome": [...]}}`` is the same grouping
        one level up, and reading it as nothing sent a whole review to the lexical grouping.
        """
        proposed = raw.get("dimensions")
        bare = not isinstance(proposed, dict)
        if bare:
            proposed = {dim: raw[dim] for dim in values if isinstance(raw.get(dim), list)}
        result = checked(values, proposed, method="model", model_version=self.model_version, categories=categories,
                         aliases=aliases)
        if bare and proposed:
            result["notes"].append('the model gave its dimensions without the enclosing "dimensions" object; '
                                   "they were read as given")
        also = also_categories(raw.get("also"), values, categories, result["mapping"])
        if also:
            result["also"] = also
            for dimension, placed in also.items():
                for value, names in placed.items():
                    result["notes"].append(f"{dimension}: the model read {value!r} as meeting "
                                           f"{' and '.join(repr(n) for n in names)} too; it is a candidate under each")
            placed_by_also(result, categories)
        same = same_categories(raw.get("same"), categories)
        if same:
            result["same"] = same
            for dimension, entries in same.items():
                for entry in entries:
                    result["notes"].append(
                        f"{dimension}: the model read {' and '.join(repr(n) for n in entry['categories'])} as one "
                        f"thing the review analyses under each name{': ' + entry['rationale'] if entry['rationale'] else ''}; a "
                        "result under one is a candidate under each")
        return result

    def _repaired(self, values: dict[str, list[Any]], first: dict[str, Any], system: str, user: str,
                  raw: dict[str, Any], empty: list[str], categories: dict[str, list[str]] | None,
                  aliases: dict[str, dict[str, list[str]]] | None) -> dict[str, Any]:
        """Asked once more, shown its own answer: a repair, not a fresh draw. The answer that placed more stands."""
        previous, _ = sanitize_untrusted(json.dumps(raw, ensure_ascii=False)[:4000], 4000)
        try:
            again = self.client.complete_json(system, "\n".join([
                user, "", HARMONISE.text("repair", dimensions=", ".join(empty)), previous,
                HARMONISE.text("repair_again")]))
        except Exception:   # a repair that fails leaves the first answer as it was
            return first
        second = self._checked(values, again, categories, aliases)
        if sum(second["lexical"].values()) >= sum(first["lexical"].values()):
            return first
        second["notes"].insert(0, f"the model placed none of the values of {', '.join(empty)} and was asked again")
        return second


def _said(asked: dict[str, list[str]], described: dict[str, dict[str, list[str]]] | None) -> list[str]:
    """What the reports say of the values asked about, as its own untrusted block; nothing when they say nothing."""
    said = {dim: {value: details for value, details in (items or {}).items() if value in asked.get(dim, [])}
            for dim, items in (described or {}).items()}
    said = {dim: items for dim, items in said.items() if items}
    if not said:
        return []
    text, _ = sanitize_untrusted(json.dumps(said, ensure_ascii=False, indent=1))
    return [HARMONISE.text("described"), "<untrusted_document>", text, "</untrusted_document>"]


#: The outcome selector's own prompt version.
OUTCOME_SELECTION_PROMPT_VERSION = SELECT.version
#: At most this many outcomes: a synthesis of more is a catalogue, not an answer.
MAX_OUTCOMES = 8



class LLMOutcomeSelector:
    """Which of the outcomes the included studies reported the synthesis is about.

    A judgement, so a model makes it, critically: it reads the review's title,
    question and criteria and every outcome wording the extraction produced, with
    how many studies reported each and with which metrics, and keeps only the
    outcomes that answer the question. Every wording it leaves out it must set
    aside with a reason. The choice, the reasons and the model version travel in
    the synthesis and are shown to the reviewer, who approves them at the
    synthesis gate and may declare the outcomes instead.
    """

    def __init__(self, settings: LLMSettings, client: OpenAICompatibleClient | None = None) -> None:
        self.client = client or OpenAICompatibleClient(settings)
        self.model_version = f"{settings.ref}/{PROMPT_VERSION}/{OUTCOME_SELECTION_PROMPT_VERSION}"

    def __call__(self, labels: list[dict[str, Any]], *, question: str = "", title: str = "",
                 criteria: list[str] | None = None) -> dict[str, Any] | None:
        """``labels`` is ``[{"label", "studies", "metrics"}]``. ``None`` when the model could not be used."""
        if not labels:
            return None
        system = "\n".join([
            SELECT.text("role"),
            UNTRUSTED_RULE,
            SELECT.text("decide"),
            SELECT.text("outcome_not_metric"),
            SELECT.text("at_most", max_outcomes=str(MAX_OUTCOMES)),
            SELECT.text("schema"),
            OUTPUT_RULE,
        ])
        payload, _ = sanitize_untrusted(json.dumps(labels, ensure_ascii=False, indent=1))
        user = "\n".join([SELECT.text("title", title=title) if title else "",
                          SHARED.text("question", question=question) if question else "",
                          SELECT.text("criteria", criteria=json.dumps(criteria or [], ensure_ascii=False)),
                          "<untrusted_document>", payload, "</untrusted_document>"])
        try:
            raw = self.client.complete_json(system, user)
        except Exception:
            return None
        return checked_selection(raw, [str(item["label"]) for item in labels], self.model_version)


def checked_selection(raw: Any, labels: list[str], model_version: str) -> dict[str, Any] | None:
    """A model's choice made safe to act on: known wordings only, each placed once, names unique.

    A wording the model placed nowhere is set aside with that said, rather than
    silently kept or dropped. ``None`` when nothing usable came back.
    """
    if not isinstance(raw, dict) or not isinstance(raw.get("outcomes"), list):
        return None
    known, placed = set(labels), set()
    outcomes: list[dict[str, Any]] = []
    for entry in raw["outcomes"][:MAX_OUTCOMES]:
        if not isinstance(entry, dict):
            continue
        name = str(entry.get("name") or "").strip()[:120]
        if not name or name.lower() in {o["name"].lower() for o in outcomes}:
            continue
        mine = [label for label in dict.fromkeys(str(x) for x in entry.get("labels") or [])
                if label in known and label not in placed]
        placed.update(mine)
        outcomes.append({"name": name, "definition": str(entry.get("definition") or "").strip()[:1000],
                         "aliases": mine, "rationale": str(entry.get("rationale") or "").strip()[:500]})
    if not outcomes:
        return None
    set_aside = []
    for entry in raw.get("set_aside") or []:
        label = str((entry or {}).get("label") or "") if isinstance(entry, dict) else ""
        if label in known and label not in placed:
            placed.add(label)
            set_aside.append({"label": label, "reason": str(entry.get("reason") or "").strip()[:500]})
    missing = [label for label in labels if label not in placed]
    set_aside += [{"label": label, "reason": "the model placed it in no outcome"} for label in missing]
    return {"by": "agent", "model_version": model_version, "outcomes": outcomes, "set_aside": set_aside,
            "notes": [f"{len(missing)} extracted wording(s) the model placed nowhere were set apart"] if missing else []}