"""The full-text eligibility evaluator: one of three, reading the whole paper.

Every quoted span is verified against the document by the tool that calls
this; the model is never trusted to have quoted what it says it quoted."""
from __future__ import annotations

import json
from dataclasses import replace
from typing import Any

from kherad.agents.fulltext import EligibilityDecision, Evidence
from kherad.agents.screening.evaluator import complete_criteria, customised, focus
from kherad.agents.screening.models import EXCLUSION_REASONS
from kherad.domain.eligibility import criterion_ids
from kherad.domain.eligibility import exclusion_reason as _exclusion
from kherad.infrastructure.llm import (
    OUTPUT_RULE,
    REASONING_RULE,
    SHARED,
    UNTRUSTED_RULE,
    LLMOutputError,
    LLMSettings,
    OpenAICompatibleClient,
    sanitize_untrusted,
)
from kherad.infrastructure.prompts import prompts

#: The text is in ``fulltext.prompt.yaml`` beside this module, which assembles
#: it; the labels every protocol block shares are in the shared prompt.
PROMPTS = prompts("fulltext")
#: The pieces a review may replace with its own wording (domain.config.EDITABLE_PROMPTS).
REVIEW_RULES = ("fulltext.results_rule", "fulltext.publication_type_rule")

#: Its own version: the eligibility prompt changed on its own (per-criterion
#: judgements, the whole protocol; v3 an analysis line before each judgement;
#: v4 the results and publication-type rules; v5 the whole paper, read in parts
#: where it is long, with room to read it carefully; v6 the criteria an answer left
#: out asked for, and the glossary; v7 the focus is not a licence to skip), and
#: the shared PROMPT_VERSION would say the screening prompts changed too.
ELIGIBILITY_PROMPT_VERSION = PROMPTS.version

#: A study that names an outcome is not a study that reports it. A criterion
#: asking for an outcome, or for a model's results, is about what the paper
#: gives a synthesis to work with; an aim, a listed variable or a planned
#: analysis gives it nothing.
RESULTS_RULE = PROMPTS.text("results_rule")

#: What a review looks like from the inside. A narrative review, a meta-analysis
#: or a commentary quotes the results of the studies it discusses, and read
#: criterion by criterion it can seem to have every population, device and
#: outcome the protocol asks for.
PUBLICATION_TYPE_RULE = PROMPTS.text("publication_type_rule")

#: The least an assessor is given to answer in, and to answer by. Reading a
#: whole paper and reasoning about each criterion before judging it is a longer
#: answer than a verdict, and a reasoning model spends its own deliberation from
#: the same budget; the screening default cut such answers off. Raised, never
#: lowered: a deployment that configured more keeps it.
ELIGIBILITY_OUTPUT_TOKENS = 6000
ELIGIBILITY_TIMEOUT = 300.0

#: The screening prompt says this and the full-text prompt did not: run live, the
#: relevance assessor -- told to look hardest at the outcome -- judged the
#: inclusion criteria and stopped on every paper, never reading the exclusions.
WHOLE_PROTOCOL = PROMPTS.text("whole_protocol")

READING_RULES = PROMPTS.text("reading_rules")

def judgement_rules(overrides: dict[str, str] | None = None) -> str:
    """How each criterion is judged, with the review's own results and publication-type rules where it has them."""
    overrides = overrides or {}
    return PROMPTS.text("judgement_rules", reasoning_rule=REASONING_RULE,
                        results_rule=overrides.get("fulltext.results_rule") or RESULTS_RULE,
                        publication_type_rule=overrides.get("fulltext.publication_type_rule") or PUBLICATION_TYPE_RULE)


JUDGEMENT_RULES = judgement_rules()


def protocol_block(protocol: dict[str, Any] | list[str]) -> str:
    """The review question, the glossary, the numbered criteria and the notes, as the assessor reads them."""
    if not isinstance(protocol, dict):
        protocol = {"inclusion": list(protocol), "exclusion": [], "notes": []}
    lines = []
    if protocol.get("research_question"):
        lines.append(SHARED.text("question", question=protocol["research_question"]))
    if protocol.get("glossary"):
        lines.append(SHARED.text("glossary_heading"))
        lines += [f"  - {item}" for item in protocol["glossary"]]
    lines.append(PROMPTS.text("inclusion_heading"))
    lines += [f"  I{i}. {item}" for i, item in enumerate(protocol.get("inclusion") or [], 1)] \
        or ["  " + SHARED.text("none_supplied")]
    if protocol.get("exclusion"):
        lines.append(PROMPTS.text("exclusion_heading"))
        lines += [f"  E{i}. {item}" for i, item in enumerate(protocol["exclusion"], 1)]
    if protocol.get("notes"):
        lines.append(SHARED.text("notes_heading"))
        lines += [f"  - {item}" for item in protocol["notes"]]
    return "\n".join(lines)


def _schema(rationale: str | None = None) -> str:
    return PROMPTS.text("schema", exclusion_reasons="|".join(EXCLUSION_REASONS),
                        rationale=rationale or PROMPTS.text("rationale_independent"))


def _document_block(text: str, part: int = 1, of: int = 1) -> list[str]:
    head = [PROMPTS.text("in_parts", part=str(part), of=str(of))] if of > 1 else []
    return [*head, "<untrusted_document>", text, "</untrusted_document>"]


class LLMEligibilityEvaluator:
    """Full-text eligibility assessor; callable as ``evaluator(document, protocol, report_id, digest)``.

    ``protocol`` is ``{"research_question", "inclusion", "exclusion", "notes"}``
    (a bare list is read as inclusion criteria only). The model judges each
    criterion; the decision is derived from those judgements by
    :func:`kherad.domain.eligibility.aggregate`, after the calling tool has
    checked every quote against the document.
    """

    accepts_protocol = True

    def __init__(self, settings: LLMSettings, client: OpenAICompatibleClient | None = None,
                 max_chars: int | None = None) -> None:
        settings = replace(settings, max_output_tokens=max(settings.max_output_tokens, ELIGIBILITY_OUTPUT_TOKENS),
                           timeout=max(settings.timeout, ELIGIBILITY_TIMEOUT))
        self.settings = settings
        self.client = client or OpenAICompatibleClient(settings)
        self.identity = settings.identity
        self.max_chars = max_chars
        self.model_version = f"{settings.ref}@{settings.persona}/{ELIGIBILITY_PROMPT_VERSION}"

    def _parts(self, document: str) -> list[str]:
        """The whole document, in as many parts as it takes; none of it cut."""
        from kherad.agents.fulltext.reading import max_chars, parts
        limit = self.max_chars or max_chars()
        return [sanitize_untrusted(part, len(part))[0] for part in parts(document, limit)]

    def _read_all(self, document: str, protocol: dict[str, Any] | list[str], report_id: str, digest: str,
                  system: str, after: list[str]) -> EligibilityDecision:
        """Ask about every part of the document, and combine what each part showed."""
        pieces = self._parts(document)
        decisions = [self._parse(self._answer(system, "\n".join([
            protocol_block(protocol), "", *_document_block(text, index, len(pieces)), *after]), protocol),
            protocol, report_id, digest) for index, text in enumerate(pieces, 1)]
        return decisions[0] if len(decisions) == 1 else self._combine(decisions, protocol, report_id, digest)

    def __call__(self, document: str, protocol: dict[str, Any] | list[str], report_id: str,
                 digest: str) -> EligibilityDecision:
        overrides = _overrides(protocol)
        system = "\n".join([
            PROMPTS.text("role"),
            focus(self.settings.persona, overrides),
            WHOLE_PROTOCOL,
            READING_RULES,
            judgement_rules(overrides),
            UNTRUSTED_RULE,
            _schema(),
            OUTPUT_RULE,
        ])
        return self._read_all(document, protocol, report_id, digest, system, [])

    def _answer(self, system: str, user: str, protocol: dict[str, Any] | list[str]) -> dict[str, Any]:
        """The model's answer, asked once more when it did not judge the criteria.

        The second request shows the model its own unusable answer and what was
        wrong with it -- a repair, not a fresh draw. If that fails too, the
        first answer is read as a holistic vote.
        """
        asked = list(criterion_ids(protocol if isinstance(protocol, dict)
                                   else {"inclusion": list(protocol), "exclusion": []}))
        raw = self.client.complete_json(system, user)
        if isinstance(raw.get("criteria"), list):
            return complete_criteria(self.client, system, user, raw, asked, "document")
        previous, _ = sanitize_untrusted(json.dumps(raw)[:4000], 4000)
        try:
            repaired = self.client.complete_json(system, "\n".join([
                user, "", SHARED.text("repair"), previous, PROMPTS.text("repair_again")]))
        except Exception:   # a repair that fails leaves the first answer as it was
            return raw
        if not isinstance(repaired.get("criteria"), list):
            return raw
        return complete_criteria(self.client, system, user, repaired, asked, "document")

    def _version(self, protocol: dict[str, Any] | list[str]) -> str:
        """The prompt version this call ran under: marked where the review replaced a piece it was sent."""
        return customised(self.model_version, _overrides(protocol),
                          [f"shared.focus_{self.settings.persona}", *REVIEW_RULES])

    def deliberate(self, document: str, protocol: dict[str, Any] | list[str], report_id: str, digest: str,
                   own: dict[str, Any], peers: list[dict[str, Any]]) -> EligibilityDecision:
        """Reconsider one report having read what the other assessors said.

        Same rules as the independent round: a peer's claim about the paper is
        not evidence about the paper, every quote must still be found in the
        document, and holding a position the others reject is a legitimate outcome.
        """
        overrides = _overrides(protocol)
        system = "\n".join([
            PROMPTS.text("deliberation_role"),
            focus(self.settings.persona, overrides),
            WHOLE_PROTOCOL,
            PROMPTS.text("deliberation_change"),
            PROMPTS.text("deliberation_evidence"),
            READING_RULES,
            judgement_rules(overrides),
            UNTRUSTED_RULE,
            _schema(PROMPTS.text("rationale_deliberation")),
            OUTPUT_RULE,
        ])
        peer_lines = []
        for peer in peers:
            span, _ = sanitize_untrusted(peer.get("evidence_span") or SHARED.text("no_quote"), 2000)
            why, _ = sanitize_untrusted(peer.get("rationale") or "", 2000)
            peer_lines += [
                PROMPTS.text("position_peer", label=str(peer.get("label", PROMPTS.text("peer_unnamed"))),
                             focus=str(peer.get("focus") or SHARED.text("focus_unspecified")),
                             decision=str(peer.get("decision")), uncertainty=str(peer.get("uncertainty"))),
                "  " + PROMPTS.text("peer_quotes", quotes=span),
                "  " + PROMPTS.text("peer_reasoning", reasoning=why),
            ]
        own_span, _ = sanitize_untrusted(own.get("evidence_span") or SHARED.text("no_quote"), 2000)
        own_why, _ = sanitize_untrusted(own.get("rationale") or "", 2000)
        return self._read_all(document, protocol, report_id, digest, system, [
            "",
            SHARED.text("position_own", decision=str(own.get("decision")), uncertainty=str(own.get("uncertainty"))),
            "  " + PROMPTS.text("own_quotes", quotes=own_span),
            "  " + PROMPTS.text("own_reasoning", reasoning=own_why),
            "",
            "<untrusted_peer_opinions>", *peer_lines, "</untrusted_peer_opinions>",
        ])

    def _combine(self, decisions: list[EligibilityDecision], protocol: dict[str, Any] | list[str],
                 report_id: str, digest: str) -> EligibilityDecision:
        """One assessment of the paper from the assessments of its parts.

        Per-criterion answers are pooled and the decision derived from all of
        them, as the tool derives it again once the quotes are checked. A part
        answered with a verdict instead of judgements counts by its verdict: an
        exclusion in any part excludes, else an inclusion in any part includes
        -- the criteria another part left open are its to show -- else it is
        uncertain.
        """
        from kherad.domain.eligibility import aggregate, criterion_ids
        structured = protocol if isinstance(protocol, dict) else {"inclusion": list(protocol), "exclusion": []}
        rationale = "\n".join(f"Part {i}: {d.rationale}" for i, d in enumerate(decisions, 1) if d.rationale)[:4000]
        worst = max((d.uncertainty for d in decisions), key=("low", "moderate", "high").index)
        evidence = [item for d in decisions for item in d.evidence]
        if all(d.criterion_judgements is not None for d in decisions):
            judgements = [j for d in decisions for j in d.criterion_judgements or []]
            outcome = aggregate([{**j, "grounded": bool(j["quote"]) or None} for j in judgements], structured)
            decided = outcome["decision"]
            given = next(((d.exclusion_reason, d.free_text_reason) for d in decisions if d.decision == "exclude"), None)
            reason, wording = _exclusion(outcome, criterion_ids(structured), given)
            return EligibilityDecision(report_id, decided, sorted({j["id"] for j in judgements}), evidence, rationale,
                                       worst, reason, digest, "fulltext_eligibility_agent", self._version(protocol),
                                       free_text_reason=wording, criterion_judgements=judgements,
                                       deciding_criterion=outcome["deciding_criterion"],
                                       not_established=outcome["not_established"])
        shown = next((d for d in decisions if d.decision == "exclude"), None)
        chosen = shown or next((d for d in decisions if d.decision == "include"), None) or decisions[0]
        return EligibilityDecision(report_id, chosen.decision, chosen.criteria_evaluated, evidence, rationale, worst,
                                   chosen.exclusion_reason, digest, "fulltext_eligibility_agent", self._version(protocol),
                                   free_text_reason=chosen.free_text_reason)

    def _parse(self, raw: dict[str, Any], protocol: dict[str, Any] | list[str], report_id: str,
               digest: str) -> EligibilityDecision:
        from kherad.agents.screening.models import normalise_exclusion_reason
        from kherad.domain.eligibility import aggregate, criterion_ids
        structured = protocol if isinstance(protocol, dict) else {"inclusion": list(protocol), "exclusion": []}
        ids = criterion_ids(structured)
        items = raw.get("criteria")
        if not isinstance(items, list):
            return self._parse_holistic(raw, structured, report_id, digest)
        judgements, evidence = [], []
        for item in items:
            if not isinstance(item, dict):
                continue
            key = str(item.get("id") or "").strip().upper()
            judgement = str(item.get("judgement") or "").strip().lower().replace(" ", "_")
            if key not in ids:
                continue
            judgement = judgement if judgement in {"met", "not_met", "not_reported"} else "not_reported"
            quote = str(item.get("quote") or "").strip() or None
            location = str(item.get("location")) if item.get("location") else None
            analysis = " ".join(str(item.get("analysis") or "").split())[:400] or None
            judgements.append({"id": key, "judgement": judgement, "quote": quote, "location": location,
                               "analysis": analysis})
            if quote:
                evidence.append(Evidence(key, judgement, quote[:1000], location))
        # Provisional: the tool derives the decision again once the quotes are checked.
        outcome = aggregate([{**j, "grounded": bool(j["quote"]) or None} for j in judgements], structured)
        decided = outcome["decision"]
        reason, wording = _exclusion(outcome, ids, normalise_exclusion_reason(raw.get("exclusion_reason")))
        uncertainty = str(raw.get("uncertainty", "moderate")).lower()
        if uncertainty not in {"low", "moderate", "high"}:
            uncertainty = "moderate"
        return EligibilityDecision(report_id, decided, [j["id"] for j in judgements], evidence,
                                   str(raw.get("rationale", ""))[:2000], uncertainty,
                                   reason, digest, "fulltext_eligibility_agent",
                                   self._version(protocol), free_text_reason=wording,
                                   criterion_judgements=judgements,
                                   deciding_criterion=outcome["deciding_criterion"],
                                   not_established=outcome["not_established"])

    def _parse_holistic(self, raw: dict[str, Any], structured: dict[str, Any], report_id: str,
                        digest: str) -> EligibilityDecision:
        """An answer that gave one decision instead of judging each criterion.

        Kept rather than refused, because a model that ignores the schema once
        should not stall a report; the tool then applies the older rule for such
        votes (voided when most of what it quotes is not in the document), and
        the consensus rule never turns an unestablished report into an exclusion.
        """
        from kherad.agents.screening.models import normalise_exclusion_reason
        decision = str(raw.get("decision", "")).lower().strip()
        if decision not in {"include", "exclude", "uncertain"}:
            raise LLMOutputError(f"invalid eligibility decision: {decision!r}")
        evidence = [Evidence(str(item.get("criterion", "unspecified")), str(item["span"]), str(item["span"])[:1000],
                             str(item.get("location")) if item.get("location") else None)
                    for item in raw.get("evidence", []) or [] if isinstance(item, dict) and item.get("span")]
        reason, wording = normalise_exclusion_reason(raw.get("exclusion_reason"))
        uncertainty = str(raw.get("uncertainty", "moderate")).lower()
        return EligibilityDecision(report_id, decision, list(structured.get("inclusion") or []), evidence,
                                   str(raw.get("rationale", ""))[:2000],
                                   uncertainty if uncertainty in {"low", "moderate", "high"} else "moderate",
                                   (reason or "other") if decision == "exclude" else None, digest,
                                   "fulltext_eligibility_agent", self._version(structured), free_text_reason=wording)


#: Its own version: a change to this prompt says nothing about the eligibility one.
DETAILS = prompts("document_details")
DETAILS_PROMPT_VERSION = DETAILS.version


class LLMDocumentDetailsReader:
    """Reads a paper's own DOI, title and abstract where the rules found none.

    Callable as ``reader(front_matter, missing) -> {field: value}``. Only the
    fields asked for are answered, and every value is checked against the text
    by the calling tool: a title or abstract the model wrote rather than copied
    is discarded, like any other quotation that is not in its source.
    """

    def __init__(self, settings: LLMSettings, client: OpenAICompatibleClient | None = None) -> None:
        self.settings = settings
        self.client = client or OpenAICompatibleClient(settings)
        self.model_version = f"{settings.ref}/{DETAILS_PROMPT_VERSION}"

    def __call__(self, front_matter: str, missing: list[str]) -> dict[str, Any]:
        text, _ = sanitize_untrusted(front_matter)
        system = "\n".join([
            DETAILS.text("role"),
            UNTRUSTED_RULE,
            DETAILS.text("copy_rules"),
            DETAILS.text("schema", fields=", ".join(
                f"\"{field}\": " + DETAILS.text("field_authors" if field == "authors" else "field_text")
                for field in missing)),
            OUTPUT_RULE,
        ])
        user = "\n".join([DETAILS.text("copy_out", fields=", ".join(missing)), "",
                          "<untrusted_document>", text, "</untrusted_document>"])
        raw = self.client.complete_json(system, user)
        def value(field: str) -> Any:
            found = raw.get(field)
            if not found:
                return None
            if field == "authors":
                return [str(name).strip() for name in (found if isinstance(found, list) else [found]) if str(name).strip()]
            return str(found).strip() or None
        return {field: value(field) for field in missing}


def _overrides(protocol: dict[str, Any] | list[str]) -> dict[str, str]:
    """The review's own wording for the pieces it may replace, carried on the protocol."""
    return dict(protocol.get("prompt_overrides") or {}) if isinstance(protocol, dict) else {}
