"""The extractors: the fields a protocol asks for, or the relational form.

Two forms because they answer different questions. Fields collect what
the protocol names; the relational form -- arms, outcomes, results -- is
what makes pooling reachable."""
from __future__ import annotations

import json
import re
from dataclasses import replace
from typing import Any

from kherad.agents.extraction import ExtractedField, ExtractionResult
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

#: The text is beside this module, one file per extractor: ``extraction.prompt.yaml``
#: and ``extraction_relational.prompt.yaml``.
FIELDS = prompts("extraction")
RELATIONAL = prompts("extraction_relational")
ROWS = prompts("extraction_rows")
CODING = prompts("extraction_coding")

#: The extraction prompt's own version. The shared PROMPT_VERSION covers every
#: evaluator, and relabelling screening and risk of bias because the extraction
#: rules changed would make provenance say something untrue about them.
EXTRACTION_PROMPT_VERSION = FIELDS.version
#: The relational prompt's, for the same reason.
RELATIONAL_PROMPT_VERSION = RELATIONAL.version
#: The row extractor's, recorded beside the field prompt's on a report that has rows.
ROWS_PROMPT_VERSION = ROWS.version
#: The coding pass's, recorded beside the row extractor's on a report whose rows it coded.
CODING_PROMPT_VERSION = CODING.version
#: What the relational form needs to say. Every result of a paper with several
#: models, subgroups and time points is hundreds of tokens each, and the shared
#: 1200-token default cut the answer off before the tables were reached.
RELATIONAL_OUTPUT_TOKENS = 8000


def _outcome_list(outcomes: dict[str, str] | None) -> list[str]:
    """The review's declared outcomes for the user message, when it declared any."""
    return [FIELDS.text("outcome_list", outcomes=json.dumps(outcomes, ensure_ascii=False))] if outcomes else []


def _definition_list(definitions: dict[str, str] | None) -> list[str]:
    """What the protocol says each defined field means, for the user message, when it defined any."""
    return [FIELDS.text("definition_list", definitions=json.dumps(definitions, ensure_ascii=False))] if definitions else []


#: An answer that says the report does not say. It is no value: stored, it is a
#: finding the paper never made, and its quote is one no verifier can find. A
#: field that has options is not read with this, since "not stated" may be one.
_NOTHING_SAID = re.compile(r"\s*((not|none|no|un)\s*(stated|reported|specified|given|provided|mentioned|available)"
                           r"|no (data|information|value)|n\s*/\s*a|unknown)[\s.]*", re.I)


def says_nothing(value: Any) -> bool:
    """Whether a value is empty or only says the report gives none."""
    return value in (None, "", "null") or (isinstance(value, str) and _NOTHING_SAID.fullmatch(value) is not None)


def _cell(item: Any, row_quote: Any = None) -> dict[str, Any] | None:
    """One value of a row as the tool stores it, or None where the model gave none.

    The schema asks for a value, its units and a quote per field. A model often writes a
    row the shorter way instead -- each field a bare value, and one quote for the row --
    and such a value is kept with the row's quote as its own. Discarding it left a paper
    that states twelve fatality rates with no row at all, and nothing to say so.
    """
    if isinstance(item, dict):
        value, units, quote = item.get("value"), item.get("units"), item.get("evidence_span") or row_quote
    else:
        value, units, quote = item, None, row_quote
    if says_nothing(value) or isinstance(value, (dict, list)):
        return None
    return {"value": value, "units": units, "evidence_span": str(quote or "")}


def extract_rows(client: Any, text: str, group: str, fields: list[str],
                 definitions: dict[str, str] | None) -> list[dict[str, Any]]:
    """Every instance of one repeating group the report holds, one row each: ``[{field: cell}]``.

    A row keeps only the group's own fields, and a row with no value in any of
    them is no row at all. An answer that lists rows of which none can be read is an
    error, not a report without any: the caller records it.
    """
    definitions = definitions or {}
    of_fields = {name: definitions[name] for name in fields if name in definitions}
    of_row = definitions.get(group)
    system = "\n".join([ROWS.text("role"), UNTRUSTED_RULE, ROWS.text("rules"),
                        *([ROWS.text("row_definition")] if of_row else []),
                        *([FIELDS.text("field_definitions")] if of_fields else []), ROWS.text("schema"), OUTPUT_RULE])
    user = "\n".join([ROWS.text("group", group=group, fields=", ".join(fields)),
                      *([ROWS.text("group_definition", definition=of_row)] if of_row else []),
                      *_definition_list(of_fields), "", "<untrusted_document>", text, "</untrusted_document>"])
    raw = client.complete_json(system, user)
    given = [item for item in (raw.get("rows") or [] if isinstance(raw, dict) else []) if isinstance(item, dict)]
    rows = []
    for item in given:
        row = {name: cell for name in fields if (cell := _cell(item.get(name), item.get("evidence_span"))) is not None}
        if row:
            rows.append(row)
    if any(item.get(name) not in (None, "", "null") for item in given for name in fields) and not rows:
        raise ValueError(f"the answer listed {len(given)} row(s) and none could be read")
    return rows


def _row_as_listed(number: int, row: dict[str, Any]) -> dict[str, Any]:
    """One extracted row as the coding pass is shown it: its number, its values with units, one quote."""
    stated = {name: cell for name, cell in row.items() if not cell.get("coded")}
    values = {name: f"{cell.get('value')} {cell.get('units')}" if cell.get("units") else cell.get("value")
              for name, cell in stated.items()}
    quote = next((cell["evidence_span"] for cell in stated.values() if cell.get("evidence_span")), None)
    return {"row": number, **values, "quote": quote}


def code_rows(client: Any, text: str, group: str, rows: list[dict[str, Any]], choices: dict[str, list[str]],
              definitions: dict[str, str] | None) -> tuple[list[dict[str, Any]], list[str]]:
    """One of the form's options for each coded field of each row: ``[{field: cell}]``, and what was refused.

    The answers come back in the rows' order, one dict a row, and a row the model left
    out has an empty one. An answer that is not one of the field's options is not kept:
    it is named in the conflicts, for a person to code.
    """
    of_fields = {name: definitions[name] for name in choices if name in (definitions or {})}
    system = "\n".join([CODING.text("role"), UNTRUSTED_RULE, CODING.text("rules"),
                        *([FIELDS.text("field_definitions")] if of_fields else []), CODING.text("schema"), OUTPUT_RULE])
    listed = [_row_as_listed(number, row) for number, row in enumerate(rows, start=1)]
    user = "\n".join([CODING.text("group", group=group, options=json.dumps(choices, ensure_ascii=False)),
                      *_definition_list(of_fields),
                      CODING.text("rows", rows=json.dumps(listed, ensure_ascii=False)),
                      "", "<untrusted_document>", text, "</untrusted_document>"])
    raw = client.complete_json(system, user)
    given = {item.get("row"): item for item in (raw.get("rows") or [] if isinstance(raw, dict) else [])
             if isinstance(item, dict)}
    from kherad.agents.extraction.verification import option_of
    answers: list[dict[str, Any]] = []
    conflicts: list[str] = []
    for number in range(1, len(rows) + 1):
        item = given.get(number) or given.get(str(number)) or {}
        coded = {}
        for name, options in choices.items():
            value = item.get(name)["value"] if isinstance(item.get(name), dict) and "value" in item[name] else item.get(name)
            if value in (None, "", "null"):
                continue
            chosen = option_of(value, options)
            if chosen is None:
                conflicts.append(f"{group} row {number}, {name}: {str(value)[:80]!r} is not one of its options")
            else:
                coded[name] = {"value": chosen, "coded": True}
        answers.append(coded)
    if rows and not given:
        raise ValueError("the answer coded no row")
    return answers, conflicts


class LLMRelationalExtractor:
    """Extraction shaped like a study: arms, outcomes and results with intervals.

    The flat fields are still produced, because the record page, the exports and
    every existing reader use them. What this adds is the structure a synthesis
    needs to pool anything: which number belongs to which comparison, and how
    uncertain it is.
    """

    def __init__(self, settings: LLMSettings, client: OpenAICompatibleClient | None = None) -> None:
        self.settings = settings
        self.flat = LLMExtractor(settings, client)
        if settings.max_output_tokens < RELATIONAL_OUTPUT_TOKENS:
            settings = replace(settings, max_output_tokens=RELATIONAL_OUTPUT_TOKENS)
        self.client = client or OpenAICompatibleClient(settings)
        self.identity = settings.identity
        self.model_version = f"{settings.ref}/{PROMPT_VERSION}/{RELATIONAL_PROMPT_VERSION}"

    def __call__(self, document: str, schema: list[str], report_id: str, digest: str, *,
                 outcomes: dict[str, str] | None = None,
                 definitions: dict[str, str] | None = None,
                 groups: dict[str, list[str]] | None = None,
                 choices: dict[str, list[str]] | None = None) -> "ExtractionResult":
        result = self.flat(document, schema, report_id, digest, outcomes=outcomes, definitions=definitions,
                           groups=groups, choices=choices)
        text, truncated = sanitize_untrusted(document)
        system = "\n".join([
            RELATIONAL.text("role"),
            UNTRUSTED_RULE,
            RELATIONAL.text("outcomes"),
            RELATIONAL.text("coverage"),
            *([RELATIONAL.text("review_outcomes")] if outcomes else []),
            RELATIONAL.text("numbers"),
            RELATIONAL.text("arms"),
            RELATIONAL.text("denominators"),
            RELATIONAL.text("quotes"),
            RELATIONAL.text("schema"),
            OUTPUT_RULE,
        ])
        user = "\n".join([*_outcome_list(outcomes), "<untrusted_document>",
                          text + ("\n" + TRUNCATED_NOTE if truncated else ""), "</untrusted_document>"])
        try:
            raw = self.client.complete_json(system, user)
        except Exception as exc:      # the flat extraction still stands on its own
            result.conflicts.append(f"relational extraction failed: {type(exc).__name__}: {exc}")
            return result
        structured = {key: raw.get(key) for key in ("design", "setting", "country", "data_source", "participants",
                                                  "arms", "outcomes", "results")
                      if raw.get(key) is not None}
        for key in ("arms", "outcomes", "results"):
            if not isinstance(structured.get(key), list):
                structured[key] = []
        from kherad.agents.extraction.requote import requote
        result.structured = requote(self.client, system, user, structured, document,
                                    lambda quotes: RELATIONAL.text("requote", quotes=quotes))
        # The row extractor's version, and the coding pass's, as the field extractor recorded them.
        result.model_version = self.model_version + result.model_version[len(self.flat.model_version):]
        return result


class LLMExtractor:
    """Structured extraction; callable as ``extractor(document, schema, report_id, digest, outcomes=...)``."""

    def __init__(self, settings: LLMSettings, client: OpenAICompatibleClient | None = None) -> None:
        self.settings = settings
        self.client = client or OpenAICompatibleClient(settings)
        self.identity = settings.identity
        self.model_version = f"{settings.ref}/{PROMPT_VERSION}/{EXTRACTION_PROMPT_VERSION}"

    def __call__(self, document: str, schema: list[str], report_id: str, digest: str, *,
                 outcomes: dict[str, str] | None = None,
                 definitions: dict[str, str] | None = None,
                 groups: dict[str, list[str]] | None = None,
                 choices: dict[str, list[str]] | None = None) -> ExtractionResult:
        rules = definitions                  # with what one row of a group is, which only the row extractor is told
        definitions = {name: meaning for name, meaning in (definitions or {}).items() if name in schema}
        text, truncated = sanitize_untrusted(document)
        system = "\n".join([
            FIELDS.text("role"),
            UNTRUSTED_RULE,
            FIELDS.text("rules"),
            FIELDS.text("uncertainty_fields"),
            FIELDS.text("units"),
            FIELDS.text("several_results"),
            *([FIELDS.text("review_outcomes")] if outcomes else []),
            *([FIELDS.text("field_definitions")] if definitions else []),
            *([FIELDS.text("field_options")] if choices else []),
            FIELDS.text("schema"),
            OUTPUT_RULE,
        ])
        user = "\n".join([
            FIELDS.text("fields", fields=", ".join(schema)), *_definition_list(definitions),
            *([FIELDS.text("option_list", options=json.dumps(choices, ensure_ascii=False))] if choices else []),
            *_outcome_list(outcomes), "",
            "<untrusted_document>", text + ("\n" + TRUNCATED_NOTE if truncated else ""), "</untrusted_document>",
        ])
        raw = self.client.complete_json(system, user)
        fields: list[ExtractedField] = []
        conflicts: list[str] = []
        by_name = {str(item.get("field")): item for item in raw.get("fields", []) or [] if isinstance(item, dict)}
        for name in schema:
            item = by_name.get(name)
            if not item or item.get("value") in (None, "", "null") \
                    or (name not in (choices or {}) and says_nothing(item.get("value"))):
                conflicts.append(f"{name}: not reported")
                continue
            value = item.get("value")
            if isinstance(value, str):
                number = re.fullmatch(r"\s*(-?\d+(?:\.\d+)?)\s*(%)?\s*", value)
                if number:
                    value = float(number.group(1))
                    if number.group(2) and not item.get("units"):
                        item["units"] = "%"
            try:
                confidence = float(item.get("confidence", 0.5))
            except (TypeError, ValueError):
                confidence = 0.5
            fields.append(ExtractedField(name, value, str(item.get("evidence_span") or ""), item.get("location"),
                                         item.get("units"), confidence=max(0.0, min(1.0, confidence))))
        result = ExtractionResult(report_id, fields, digest, conflicts, model_version=self.model_version)
        if groups:
            self._rows(result, text + ("\n" + TRUNCATED_NOTE if truncated else ""), groups, rules, choices or {})
        return result

    def _rows(self, result: ExtractionResult, text: str, groups: dict[str, list[str]],
              definitions: dict[str, str] | None, choices: dict[str, list[str]]) -> None:
        """The repeating groups, each asked for only where the fields gave a value in it.

        A report whose single answer for a group is empty holds none of it, and asking
        again costs a model call per group per report for nothing. A group's rows are
        found from the fields the report states, and its fields with options are then
        coded row by row in a second call: finding a number and saying which of the
        review's categories it falls in are two tasks, and asked together the second
        crowds the first.
        """
        reported = {field.field for field in result.fields}
        result.rows = {}
        coded = False
        for group, members in groups.items():
            if not reported.intersection(members):
                result.rows[group] = []
                continue
            options = {name: choices[name] for name in members if name in choices}
            try:
                result.rows[group] = extract_rows(self.client, text, group,
                                                  [name for name in members if name not in options], definitions)
            except Exception as exc:     # the fields still stand on their own
                result.conflicts.append(f"rows of {group} not extracted: {type(exc).__name__}: {exc}")
                continue
            if options and result.rows[group]:
                coded = True
                try:
                    answers, refused = code_rows(self.client, text, group, result.rows[group], options, definitions)
                except Exception as exc:     # the rows still stand as they were found
                    result.conflicts.append(f"rows of {group} not coded: {type(exc).__name__}: {exc}")
                    continue
                for row, answer in zip(result.rows[group], answers):
                    row.update(answer)
                result.conflicts.extend(refused)
        result.model_version = f"{self.model_version}+{ROWS_PROMPT_VERSION}" + (
            f"+{CODING_PROMPT_VERSION}" if coded else "")
