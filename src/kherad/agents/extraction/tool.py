from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from kherad.domain.contracts import Action, Observation
from kherad.domain.grounding import is_grounded, uncorroborated_numbers
from kherad.domain.state.document import ReviewState
from kherad.domain.state.keys import Phase, StateKey
from kherad.infrastructure.documents import extraction_text


@dataclass
class ExtractedField:
    field: str
    value: Any
    evidence_span: str
    location: str | None = None
    units: str | None = None
    normalized_value: Any = None
    confidence: float = 0.0


@dataclass
class ExtractionResult:
    report_id: str
    fields: list[ExtractedField]
    document_hash: str
    conflicts: list[str]
    agent: str = "extraction_agent"
    model_version: str = "extraction-v1"
    #: Arms, outcomes and results, when the review extracts relationally. None
    #: when it does not: the flat fields remain the whole extraction, and every
    #: reader of this record still works.
    structured: dict[str, Any] | None = None
    #: Every instance of each repeating group the protocol declared, one row each:
    #: ``{group: [{field: {value, units, evidence_span}}]}``. None when it declared none.
    rows: dict[str, list[dict[str, Any]]] | None = None


def validate_numeric_field(field: ExtractedField) -> str | None:
    if isinstance(field.value, bool):
        return None
    if isinstance(field.value, (int, float)) and not -1e12 < field.value < 1e12:
        return "numeric value is outside plausible bounds"
    if field.units == "%" and isinstance(field.value, (int, float)) and not 0 <= field.value <= 100:
        return "percentage is outside 0-100"
    name = field.field.lower()
    if isinstance(field.value, (int, float)):
        proportion_like = any(token in name for token in ("auroc", "auc", "c-statistic", "c_statistic", "sensitivity", "specificity", "proportion"))
        if proportion_like and field.units != "%" and not 0 <= field.value <= 1:
            return "proportion-like value is outside 0-1 (percentage without units?)"
        if any(token in name for token in ("sample_size", "n_participants", "participants", "cases")) and field.value < 0:
            return "count cannot be negative"
    return None


class ExtractionTool:
    name = "structured_extraction"

    def __init__(self, extractor, *, model_version: str = "extraction-v1") -> None:
        self.extractor = extractor
        self.model_version = model_version

    def execute(self, state: dict[str, Any], action: Action) -> Observation:
        report_id = action.input["report_id"]
        text = action.input.get("document")
        digest = action.input.get("document_hash") or ""
        visual_from: int | None = None
        if text is None:
            retrieval = ReviewState(state).entry(Phase.RETRIEVAL, report_id)
            path = action.input.get("artifact_path") or (retrieval.artifact_path if retrieval else None)
            if not path or not Path(path).is_file():
                return Observation(False, message=f"full text for {report_id} is not available for extraction", retryable=False)
            read = extraction_text(path)
            text, visual_from = read.text, read.visual_from
            actual = hashlib.sha256(Path(path).read_bytes()).hexdigest()
            if digest and actual != digest:
                return Observation(False, message=f"document hash changed since eligibility assessment for {report_id}", retryable=False)
            digest = actual
        outcomes: dict[str, str] = dict(action.input.get("outcomes") or {})
        # Passed only when the protocol gave any, so an extractor written before them still answers.
        # ``target`` is one analysis group, for the targeted extractor (targeted.py).
        optional: dict[str, Any] = {key: dict(action.input[key]) for key in ("definitions", "groups", "choices", "target")
                                    if action.input.get(key)}
        if action.input.get("targets"):
            # Every analysis group a targeted extraction asks (by_group.py).
            optional["targets"] = [dict(group) for group in action.input["targets"]]
        try:
            result: ExtractionResult = self.extractor(text, action.input.get("schema", []), report_id, digest,
                                                      outcomes=outcomes, **optional)
        except Exception as exc:
            model = getattr(getattr(self.extractor, "settings", None), "ref", None)
            return Observation(False, result={"failed_evaluators": [
                                   {"slot": "evaluator", "model": model, "error": f"{type(exc).__name__}: {exc}"[:500]}]},
                               message=f"extractor failed ({model or 'unknown model'}): {type(exc).__name__}: {exc}",
                               retryable=getattr(exc, "retryable", True))
        conflicts = list(result.conflicts)
        # The text layer alone: a span found only after it was read off a page image.
        layer = text if visual_from is None else text[:visual_from]
        payload_fields, from_vision, vision_only = [], [], []
        for field in result.fields:
            options = optional.get("choices", {}).get(field.field)
            if options:
                from kherad.agents.extraction.verification import option_of
                chosen = option_of(field.value, options)
                if chosen is None:
                    conflicts.append(f"{field.field}: {str(field.value)[:80]!r} is not one of its options")
                else:
                    field.value = chosen
            error = validate_numeric_field(field)
            if error:
                conflicts.append(f"{field.field}: {error}")
            span = field.evidence_span or ""
            # The same check every other phase uses: presentation folded away
            # (a line break the PDF put mid-sentence, Markdown emphasis, table
            # bars), words and their order kept. A raw substring test here
            # rejected faithful quotes the other phases accept.
            grounded = is_grounded(span, text)
            if not grounded:
                conflicts.append(f"{field.field}: evidence span not found in document")
            entry = field.__dict__.copy()
            entry["verification"] = {"valid": grounded}
            if grounded and not is_grounded(span, layer):
                entry["verification"]["source"] = "vision"
                from_vision.append(field.field)
                # Whether the PDF's own text layer prints the numbers this value
                # rests on. A table the layer flattened still carries its digits,
                # so a number it lacks was read from the image alone.
                missing = uncorroborated_numbers(f"{field.value} {field.evidence_span or ''}", text[:visual_from])
                entry["verification"]["numbers_in_text_layer"] = not missing
                if missing:
                    entry["verification"]["image_only_numbers"] = missing[:20]
                    vision_only.append(field.field)
            payload_fields.append(entry)
        payload = result.__dict__.copy()
        payload["fields"] = payload_fields
        if payload.get("rows") is None:
            payload.pop("rows", None)    # a review that declared no groups records what it always did
        # Which form this data was collected against. Editing the extraction
        # schema mid-review would otherwise leave rows that look complete
        # against a form nobody can reconstruct.
        payload["schema_snapshot"] = list(action.input.get("schema", []))
        if outcomes:
            # ... and which outcomes it was asked to look for, which can change after it ran.
            payload["outcomes_sought"] = sorted(outcomes)
        payload["extraction_form"] = "relational" if payload.get("structured") is not None else "fields"
        structured = payload.get("structured")
        if structured:
            # The same two questions asked of a flat field: is the number
            # possible, and is the sentence it came from really in the paper.
            from kherad.agents.extraction.relational import summary, validate
            from kherad.agents.extraction.verification import check_relational_quotes
            conflicts.extend(validate(structured))
            structured["verification"], quote_conflicts = check_relational_quotes(structured, text)
            conflicts.extend(quote_conflicts)
            payload["structured_summary"] = summary(structured)
        if payload.get("rows"):
            from kherad.agents.extraction.verification import check_row_quotes
            conflicts.extend(check_row_quotes(payload["rows"], text))
        payload["conflicts"] = conflicts
        if from_vision:
            # Verified, but against a model's reading of a page image, not the PDF's text.
            payload["evidence_from_vision"] = from_vision
        if vision_only:
            # ... and with a number the PDF's text layer does not print: the model's reading alone.
            payload["evidence_vision_only"] = vision_only
        notes = conflicts + ([f"{len(from_vision)} value(s) rest on a vision transcription of a table or "
                              f"figure: {', '.join(from_vision)}"] if from_vision else []) + (
            [f"{len(vision_only)} of them carry numbers the PDF's text layer does not print (read from the "
             f"image alone): {', '.join(vision_only)}"] if vision_only else [])
        return Observation(True, result={"state_update": {Phase.EXTRACTION.collection: {report_id: payload}},
                                         "needs_human": bool(conflicts), "conflicts": conflicts},
                           uncertainty="; ".join(notes) if notes else None, source_references=[digest])


def simple_extractor(document: str, schema: list[str], report_id: str, document_hash: str, *,
                     outcomes: dict[str, str] | None = None,
                     definitions: dict[str, str] | None = None,
                     groups: dict[str, list[str]] | None = None,
                     choices: dict[str, list[str]] | None = None) -> ExtractionResult:
    fields: list[ExtractedField] = []
    for name in schema:
        match = re.search(rf"{re.escape(name)}\s*:\s*([^\n]+)", document, re.IGNORECASE)
        if match:
            raw = match.group(1).strip()
            value: Any = raw
            number = re.fullmatch(r"(\d+(?:\.\d+)?)\s*(%)?", raw)
            if number:
                value = float(number.group(1))
            fields.append(ExtractedField(name, value, match.group(0), "text", number.group(2) if number else None, confidence=0.8))
    conflicts = [f"{name}: not found in document" for name in schema if not any(field.field == name for field in fields)]
    return ExtractionResult(report_id, fields, document_hash, conflicts)


def link_report_to_study(state: dict[str, Any], report_id: str, study_id: str) -> dict[str, Any]:
    links = {**ReviewState(state).report_study_links(), report_id: study_id}
    return {StateKey.REPORT_STUDY_LINKS: links}
