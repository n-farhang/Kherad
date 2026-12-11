"""One result of one report, for one analysis group a reviewer names.

The relational extractor reads a whole report and records every result it gives,
naming each outcome as the report does; which of them a meta-analysis takes is the
synthesis's decision. This asks the other question, the one an extraction benchmark
asks: given an outcome, its subgroup or time point, a comparison and a data type,
what are this report's numbers for it -- or does it not give them. The answer is in
the relational form, so the tool checks its quotes and the synthesis could read it
like any other; nothing in a review's own phases calls it.
"""
from __future__ import annotations

from dataclasses import replace
from typing import Any

from kherad.agents.extraction.evaluator import RELATIONAL, RELATIONAL_OUTPUT_TOKENS, RELATIONAL_PROMPT_VERSION
from kherad.agents.extraction.requote import requote
from kherad.agents.extraction.tool import ExtractionResult
from kherad.infrastructure.llm import (
    OUTPUT_RULE,
    PROMPT_VERSION,
    TRUNCATED_NOTE,
    UNTRUSTED_RULE,
    LLMSettings,
    OpenAICompatibleClient,
    sanitize_untrusted,
)
from kherad.infrastructure.prompts import prompts

TARGETED = prompts("extraction_targeted")
TARGETED_PROMPT_VERSION = TARGETED.version
#: The two data types a group can ask for, and the line that says which.
KINDS = {"dichotomous": "asked_dichotomous", "continuous": "asked_continuous"}


def asked(target: dict[str, Any]) -> list[str]:
    """The group as the user message states it: its outcome, meaning, subgroup, comparison and data type."""
    kind = str(target.get("kind") or "").lower()
    if not target.get("outcome") or not target.get("comparison") or kind not in KINDS:
        raise ValueError("a targeted extraction needs an outcome, a comparison and a data type "
                         f"({' or '.join(KINDS)}), and was given {sorted(k for k, v in target.items() if v)}")
    return [TARGETED.text("asked"),
            TARGETED.text("asked_outcome", outcome=str(target["outcome"])),
            *([TARGETED.text("asked_meaning", meaning=str(target["meaning"]))] if target.get("meaning") else []),
            *([TARGETED.text("asked_subgroup", subgroup=str(target["subgroup"]))] if target.get("subgroup") else []),
            TARGETED.text("asked_comparison", comparison=str(target["comparison"])),
            TARGETED.text(KINDS[kind])]


class LLMTargetedExtractor:
    """Callable as an extractor, with ``target={outcome, meaning?, subgroup?, comparison, kind}``.

    It gives no flat fields: the form's fields describe a study, and the question is one
    result. Its answer is ``structured``, as the relational extractor's is.
    """

    def __init__(self, settings: LLMSettings, client: OpenAICompatibleClient | None = None) -> None:
        if settings.max_output_tokens < RELATIONAL_OUTPUT_TOKENS:
            settings = replace(settings, max_output_tokens=RELATIONAL_OUTPUT_TOKENS)
        self.settings = settings
        self.client = client or OpenAICompatibleClient(settings)
        self.identity = settings.identity
        self.model_version = f"{settings.ref}/{PROMPT_VERSION}/{RELATIONAL_PROMPT_VERSION}+{TARGETED_PROMPT_VERSION}"

    def __call__(self, document: str, schema: list[str], report_id: str, digest: str, *,
                 target: dict[str, Any], **_: Any) -> ExtractionResult:
        question = asked(target)
        text, truncated = sanitize_untrusted(document)
        system = "\n".join([
            TARGETED.text("role"),
            UNTRUSTED_RULE,
            TARGETED.text("target"),
            RELATIONAL.text("numbers"),
            RELATIONAL.text("denominators"),
            RELATIONAL.text("quotes"),
            RELATIONAL.text("schema"),
            OUTPUT_RULE,
        ])
        user = "\n".join([*question, "", "<untrusted_document>",
                          text + ("\n" + TRUNCATED_NOTE if truncated else ""), "</untrusted_document>"])
        raw = self.client.complete_json(system, user)
        structured = {key: raw.get(key) for key in ("design", "setting", "country", "data_source", "participants",
                                                  "arms", "outcomes", "results") if raw.get(key) is not None}
        for key in ("arms", "outcomes", "results"):
            if not isinstance(structured.get(key), list):
                structured[key] = []
        structured = requote(self.client, system, user, structured, document,
                             lambda quotes: RELATIONAL.text("requote", quotes=quotes))
        conflicts = [] if structured["results"] else ["the report gives no result for the group asked"]
        return ExtractionResult(report_id, [], digest, conflicts, model_version=self.model_version,
                                structured=structured)
