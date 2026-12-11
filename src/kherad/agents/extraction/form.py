"""Proposing a review's extraction form from its question and criteria.

What a review collects decides what it can say, and a form was something a reviewer
wrote by hand or did without: no agent proposed one, so a review made in the
workspace started from an empty form whatever its field. A model proposes one here,
in the review's own terms -- fields, which repeat together as rows, which are chosen
from options, and what each means. It is a proposal and nothing more: this module
changes no state, and the form becomes the review's only when a reviewer saves it.
"""
from __future__ import annotations

import json
from typing import Any

from kherad.infrastructure.llm import OUTPUT_RULE, PROMPT_VERSION, SHARED, LLMSettings, OpenAICompatibleClient
from kherad.infrastructure.prompts import prompts

FORM = prompts("extraction_form")
FORM_PROMPT_VERSION = FORM.version

#: More fields than this is a form nobody defined carefully; the prompt says so and the check holds it.
MAX_FIELDS = 30
#: As ``application.policy.FIELD_OPTIONS_MAX``: a longer list is not a closed set.
MAX_OPTIONS = 60


def _text(value: Any) -> str:
    return " ".join(str(value).split()) if isinstance(value, (str, int, float)) and not isinstance(value, bool) else ""


def checked_form(raw: Any) -> dict[str, Any] | None:
    """A model's proposal as a form the protocol can hold, or ``None`` when it names no field.

    Kept: each named field once, its definition, its group, and its options where there
    are at least two. Dropped, without failing the proposal: a field with no name, a
    repeated name, an option list of one, a group's row text for a group no field is in,
    and the options of a group's fields where every one of them has options -- a row is
    found by what the report states, and the protocol refuses a group that states nothing.
    """
    if not isinstance(raw, dict) or not isinstance(raw.get("fields"), list):
        return None
    fields: list[str] = []
    groups: dict[str, list[str]] = {}
    choices: dict[str, list[str]] = {}
    definitions: dict[str, str] = {}
    for item in raw["fields"]:
        name = _text(item.get("name")) if isinstance(item, dict) else ""
        if not name or name in fields or len(fields) >= MAX_FIELDS:
            continue
        fields.append(name)
        if _text(item.get("definition")):
            definitions[name] = _text(item["definition"])
        if _text(item.get("group")):
            groups.setdefault(_text(item["group"]), []).append(name)
        options = list(dict.fromkeys(_text(o) for o in item.get("options") or [] if _text(o))) \
            if isinstance(item.get("options"), list) else []
        if 2 <= len(options) <= MAX_OPTIONS:
            choices[name] = options
    if not fields:
        return None
    groups = {group: members for group, members in groups.items() if group not in fields}
    for members in groups.values():
        if all(name in choices for name in members):
            for name in members:
                del choices[name]
    for item in raw.get("groups") if isinstance(raw.get("groups"), list) else []:
        name = _text(item.get("name")) if isinstance(item, dict) else ""
        if name in groups and _text(item.get("row")):
            definitions[name] = _text(item["row"])
    form: dict[str, Any] = {"fields": fields}
    form.update({key: value for key, value in (("groups", groups), ("choices", choices), ("definitions", definitions)) if value})
    return form


class LLMFormProposer:
    """Asks a model for the form; returns the checked proposal, its reasons and the model version."""

    def __init__(self, settings: LLMSettings, client: OpenAICompatibleClient | None = None) -> None:
        self.client = client or OpenAICompatibleClient(settings)
        self.model_version = f"{settings.ref}/{PROMPT_VERSION}/{FORM_PROMPT_VERSION}"

    def __call__(self, *, question: str, title: str = "", inclusion: list[str] | None = None,
                 exclusion: list[str] | None = None, outcomes: list[str] | None = None,
                 current: dict[str, Any] | None = None) -> dict[str, Any]:
        """Raises when the model cannot be reached or proposes no field; the caller says so to the reviewer."""
        revising = bool(current and current.get("fields"))
        system = "\n".join([FORM.text("role"), FORM.text("fit", max_fields=str(MAX_FIELDS)), FORM.text("repeat"),
                            FORM.text("options"), FORM.text("define"),
                            *([FORM.text("revise")] if revising else []), FORM.text("schema"), OUTPUT_RULE])
        # Everything here is the reviewer's own protocol, not a retrieved document.
        user = "\n".join(line for line in [
            FORM.text("title", title=title) if title else "",
            SHARED.text("question", question=question),
            FORM.text("inclusion", criteria=json.dumps(inclusion or [], ensure_ascii=False)),
            FORM.text("exclusion", criteria=json.dumps(exclusion or [], ensure_ascii=False)),
            FORM.text("outcomes", outcomes=json.dumps(outcomes, ensure_ascii=False)) if outcomes else "",
            FORM.text("current", form=json.dumps(current, ensure_ascii=False)) if revising else ""] if line)
        raw = self.client.complete_json(system, user)
        form = checked_form(raw)
        if form is None:
            raise ValueError("the model proposed no field")
        return {"form": form, "rationale": _text(raw.get("rationale")), "model_version": self.model_version}
