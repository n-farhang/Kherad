"""The three screeners, and the argument they have when they disagree.

Independent by construction: each is its own call with its own persona,
and the deliberation round happens only after all three have answered, so
no screener can see another's opinion before forming its own.

A screener judges each criterion on its own and does not decide the record:
the decision is derived from its judgements (``domain.eligibility.
aggregate_screening``), after the tool has checked every quote against the
record. It is asked only about the criteria a title and abstract can settle;
the protocol names the rest (``fulltext_only_criteria``) and they wait for the
full text. Asking an abstract whether a paper was peer reviewed made "include"
unreachable, so plausible and implausible records alike came back
"uncertain" -- the design this replaces."""
from __future__ import annotations

import hashlib
import json
from typing import Any

from kherad.agents.screening.models import EXCLUSION_REASONS, ScreeningDecision
from kherad.agents.screening.protocol import screening_protocol
from kherad.infrastructure.llm import (
    OUTPUT_RULE,
    PERSONAS,
    REASONING_RULE,
    SHARED,
    UNTRUSTED_RULE,
    LLMOutputError,
    LLMRefusedError,
    LLMSettings,
    OpenAICompatibleClient,
    sanitize_untrusted,
)
from kherad.infrastructure.prompts import prompts

#: The text is in ``screening.prompt.yaml`` beside this module, which assembles
#: it; the labels every protocol block shares are in the shared prompt.
PROMPTS = prompts("screening")

#: Its own version: the screening prompt changed on its own (per-criterion
#: judgements, criteria left to the full text; v2 an analysis line before each
#: judgement), and the shared PROMPT_VERSION would say every other prompt changed too.
SCREENING_PROMPT_VERSION = PROMPTS.version

#: How each criterion is judged. The asymmetry the old sensitivity rule stated
#: for the whole record now holds per criterion: a false exclusion at title and
#: abstract is unrecoverable -- nothing downstream re-reads a record that was
#: thrown away -- while a false inclusion costs one full-text read. So "not_met"
#: needs the text to show it, and everything an abstract merely leaves out is
#: "unclear" or "absent", which never exclude.
JUDGEMENT_RULES = PROMPTS.text("judgement_rules", reasoning_rule=REASONING_RULE)

#: Given only when the record has no abstract and the protocol allows a
#: decision on the title. A title can settle some criteria outright (a study of
#: mice, a conference abstract, the wrong outcome in the name) and leaves most
#: others unassessable.
TITLE_ONLY_RULE = PROMPTS.text("title_only")


def screening_block(protocol: dict[str, Any]) -> str:
    """The question, the glossary, the criteria to judge now, those left to the full text, and the notes."""
    deferred = set(protocol.get("deferred") or [])
    lines = []
    if protocol.get("research_question"):
        lines.append(SHARED.text("question", question=protocol["research_question"]))
    if protocol.get("glossary"):
        lines.append(SHARED.text("glossary_heading"))
        lines += [f"  - {item}" for item in protocol["glossary"]]
    later: list[str] = []
    for kind, heading in (("inclusion", PROMPTS.text("inclusion_heading")),
                          ("exclusion", PROMPTS.text("exclusion_heading"))):
        now = []
        for number, text in enumerate(protocol.get(kind) or [], 1):
            key = f"{kind[0].upper()}{number}"
            (later if key in deferred else now).append(f"  {key}. {text}")
        if now:
            lines += [PROMPTS.text("judge_now", heading=heading), *now]
        elif kind == "inclusion":
            lines += [PROMPTS.text("judge_now", heading=heading), "  " + SHARED.text("none_supplied")]
    if later:
        lines += [PROMPTS.text("settled_later"), *later]
    if protocol.get("notes"):
        lines.append(SHARED.text("notes_heading"))
        lines += [f"  - {item}" for item in protocol["notes"]]
    return "\n".join(lines)


def _schema(rationale: str | None = None) -> str:
    return PROMPTS.text("schema", exclusion_reasons="|".join(EXCLUSION_REASONS),
                        rationale=rationale or PROMPTS.text("rationale_independent"))


def focus(persona: str, overrides: dict[str, str] | None) -> str:
    """The focus this screener is given: the review's own wording where it has one."""
    return (overrides or {}).get(f"shared.focus_{persona}") or PERSONAS.get(persona, PERSONAS["eligibility"])


def customised(version: str, overrides: dict[str, str] | None, used: list[str]) -> str:
    """``version``, marked with a fingerprint of the review's own wording where any of ``used`` was replaced.

    Provenance names the prompt by version; a review that replaced a piece of
    it was sent different text, and its decisions must say so.
    """
    applied = {key: (overrides or {})[key] for key in used if (overrides or {}).get(key)}
    if not applied:
        return version
    return f"{version}+custom-{hashlib.sha256(json.dumps(applied, sort_keys=True).encode()).hexdigest()[:8]}"


def _record_block(record: dict[str, Any]) -> tuple[list[str], bool]:
    """The record as the screener reads it, and whether it is being read on its title alone."""
    title, _ = sanitize_untrusted(record.get("title"), 2000)
    abstract, truncated = sanitize_untrusted(record.get("abstract"), 12000)
    title_only = not abstract.strip()
    if title_only:
        shown = PROMPTS.text("record_abstract_missing")
    else:
        shown = PROMPTS.text("record_abstract_truncated" if truncated else "record_abstract", abstract=abstract)
    return ["<untrusted_document>", PROMPTS.text("record_title", title=title), shown,
            "</untrusted_document>"], title_only


def _key(record: dict[str, Any]) -> str:
    return record.get("record_key") or record.get("doi") or record.get("pmid") or ""


def _uncertainty(raw: dict[str, Any]) -> str:
    value = str(raw.get("uncertainty", "moderate")).lower()
    return value if value in {"low", "moderate", "high"} else "moderate"


class LLMScreeningEvaluator:
    """One of three title/abstract screeners; callable as ``evaluator(record, state)``."""

    agent_name = "screening_agent"

    def __init__(self, settings: LLMSettings, client: OpenAICompatibleClient | None = None,
                 *, title_only: bool = False) -> None:
        self.settings = settings
        self.client = client or OpenAICompatibleClient(settings)
        self.identity = settings.identity
        self.model_version = f"{settings.ref}@{settings.persona}/{SCREENING_PROMPT_VERSION}"
        #: A record with no abstract is assessed on its title when this is set,
        #: and left "uncertain" without a model call when it is not. The protocol
        #: chooses (screening_policy.title_only_when_no_abstract).
        self.title_only = title_only

    def _usage(self) -> dict[str, Any] | None:
        """What the call this decision came from cost, if it was a model call."""
        return self.client.last_usage.to_dict() if self.client.last_usage else None

    def __call__(self, record: dict[str, Any], state: dict[str, Any]) -> ScreeningDecision:
        document, title_only = _record_block(record)
        if title_only and not self.title_only:
            return ScreeningDecision(_key(record), "uncertain", [], None, "The abstract is missing; eligibility cannot be assessed from the title alone.",
                                     "insufficient evidence", self.agent_name, self.model_version)
        protocol = screening_protocol(state)
        system = "\n".join([
            PROMPTS.text("role"),
            focus(self.settings.persona, protocol.get("prompt_overrides")),
            PROMPTS.text("whole_protocol"),
            JUDGEMENT_RULES,
            *([TITLE_ONLY_RULE] if title_only else []),
            UNTRUSTED_RULE,
            _schema(),
            OUTPUT_RULE,
        ])
        user = "\n".join([screening_block(protocol), "", *document])
        return self._parse(self._answer(system, user, protocol), record, protocol, title_only)

    def _answer(self, system: str, user: str, protocol: dict[str, Any]) -> dict[str, Any]:
        """The model's answer, asked once more when it did not judge the criteria.

        The second request shows the model its own unusable answer and what was
        wrong with it -- a repair, not a fresh draw, as at full text. If that
        fails too, the first answer is read as a holistic vote.
        """
        raw = self.client.complete_json(system, user)
        asked = [key for key in _criterion_keys(protocol) if key not in set(protocol.get("deferred") or [])]
        if isinstance(raw.get("criteria"), list) or not asked:
            return complete_criteria(self.client, system, user, raw, asked, "record")
        previous, _ = sanitize_untrusted(json.dumps(raw)[:4000], 4000)
        try:
            repaired = self.client.complete_json(system, "\n".join([
                user, "", SHARED.text("repair"), previous, PROMPTS.text("repair_again")]))
        except LLMRefusedError:   # a refusal is no answer on the record, not a failed repair
            raise
        except Exception:   # a repair that fails leaves the first answer as it was
            return raw
        if not isinstance(repaired.get("criteria"), list):
            return raw
        return complete_criteria(self.client, system, user, repaired, asked, "record")

    def deliberate(self, record: dict[str, Any], state: dict[str, Any],
                   own: dict[str, Any], peers: list[dict[str, Any]]) -> ScreeningDecision:
        """Reconsider one record having read what the other screeners said.

        The peers' text is other models' output, not the paper. It is wrapped and
        sanitised like any untrusted input, and the prompt says outright that a
        peer's claim about the record is not evidence about the record: a screener
        may only move on a quote it can find in the record itself. Without that,
        a confident fabrication by one screener becomes the shared basis for three.
        """
        document, title_only = _record_block(record)
        protocol = screening_protocol(state)
        system = "\n".join([
            PROMPTS.text("deliberation_role"),
            focus(self.settings.persona, protocol.get("prompt_overrides")),
            PROMPTS.text("deliberation_change"),
            PROMPTS.text("deliberation_evidence"),
            JUDGEMENT_RULES,
            *([TITLE_ONLY_RULE] if title_only else []),
            UNTRUSTED_RULE,
            _schema(PROMPTS.text("rationale_deliberation")),
            OUTPUT_RULE,
        ])
        user = "\n".join([screening_block(protocol), "", *document, "",
                          *_position_lines(own), "",
                          "<untrusted_peer_opinions>",
                          *[line for peer in peers for line in _position_lines(peer, peer=True)],
                          "</untrusted_peer_opinions>"])
        return self._parse(self._answer(system, user, protocol), record, protocol, title_only)

    def _parse(self, raw: dict[str, Any], record: dict[str, Any], protocol: dict[str, Any],
               title_only: bool) -> ScreeningDecision:
        """The decision a per-criterion answer supports, provisionally; else a holistic vote.

        Provisional because the quotes have not been checked yet: the tool checks
        them against the record and derives the decision again
        (``verification.ground_judgements``).
        """
        from kherad.domain.eligibility import SCREENING_JUDGEMENTS, aggregate_screening
        items = raw.get("criteria")
        keys = _criterion_keys(protocol)
        if not isinstance(items, list) or not keys:
            return self._parse_holistic(raw, record, title_only, self._version(protocol))
        judgements: list[dict[str, Any]] = []
        for item in items:
            if not isinstance(item, dict):
                continue
            key = str(item.get("id") or "").strip().upper()
            if key not in keys or any(j["id"] == key for j in judgements):
                continue
            judgement = str(item.get("judgement") or "").strip().lower().replace(" ", "_")
            quote = str(item.get("quote") or "").strip()[:1000] or None
            analysis = " ".join(str(item.get("analysis") or "").split())[:400] or None
            judgements.append({"id": key, "judgement": judgement if judgement in SCREENING_JUDGEMENTS else "unclear",
                               "quote": quote, "analysis": analysis})
        outcome = aggregate_screening([{**j, "grounded": bool(j["quote"]) or None} for j in judgements],
                                      protocol, protocol.get("deferred") or [])
        decided = outcome["decision"]
        reason = raw.get("exclusion_reason")
        reason = str(reason).strip().lower() if reason not in (None, "", "null") and decided == "exclude" else None
        if decided == "exclude" and not reason:
            reason = "other"
        quote = next((j["quote"] for j in judgements if j["id"] == outcome["deciding_criterion"]), None) \
            or next((j["quote"] for j in judgements if j["quote"]), None)
        return ScreeningDecision(_key(record), decided, [j["id"] for j in judgements], quote,
                                 str(raw.get("rationale", "")).strip()[:2000], _uncertainty(raw),
                                 self.agent_name, self._version(protocol),
                                 provenance_references=[f"record://{_key(record)}"],
                                 exclusion_reason=reason, usage=self._usage(), title_only=title_only,
                                 criterion_judgements=judgements, deciding_criterion=outcome["deciding_criterion"],
                                 not_established=outcome["not_established"], absent=outcome["absent"])

    def _version(self, protocol: dict[str, Any]) -> str:
        """The prompt version this call ran under: marked where the review replaced this screener's focus."""
        return customised(self.model_version, protocol.get("prompt_overrides"), [f"shared.focus_{self.settings.persona}"])

    def _parse_holistic(self, raw: dict[str, Any], record: dict[str, Any], title_only: bool,
                        version: str | None = None) -> ScreeningDecision:
        """An answer that gave one decision instead of judging each criterion.

        Kept rather than refused, because a model that ignores the schema once
        should not stall a record; its one quote is checked like any other, and
        an exclusion without a quote found in the record does not stand.
        """
        decision = str(raw.get("decision", "")).lower().strip()
        if decision not in {"include", "exclude", "uncertain"}:
            raise LLMOutputError(f"invalid screening decision: {decision!r}")
        span = raw.get("evidence_span")
        span = str(span).strip() if span not in (None, "", "null") else None
        criteria = [str(item) for item in raw.get("criteria_evaluated", []) if isinstance(item, (str, int))]
        reason = raw.get("exclusion_reason")
        reason = str(reason).strip().lower() if reason not in (None, "", "null") else None
        return ScreeningDecision(_key(record), decision, criteria, span, str(raw.get("rationale", "")).strip()[:2000],
                                 _uncertainty(raw), self.agent_name, version or self.model_version,
                                 provenance_references=[f"record://{_key(record)}"],
                                 exclusion_reason=reason if decision == "exclude" else None,
                                 usage=self._usage(), title_only=title_only)


def complete_criteria(client: Any, system: str, user: str, answer: dict[str, Any], asked: list[str],
                      unit: str) -> dict[str, Any]:
    """``answer``, with the criteria it left out asked for once and added.

    A model that finds an inclusion criterion unmet often stops there and never
    reads the exclusions; its vote is then on less than the protocol, and an
    answer that also leaves an inclusion criterion open reads as uncertain for
    want of a judgement it was never asked to finish. The follow-up names the
    criteria left out and keeps everything already judged.
    """
    from kherad.domain.eligibility import unjudged, with_judgements
    missing = unjudged(answer, asked) if isinstance(answer.get("criteria"), list) else []
    if not missing:
        return answer
    try:
        more = client.complete_json(system, "\n".join([
            user, "", PROMPTS.text("follow_up", missing=", ".join(missing), unit=unit)]))
    except LLMRefusedError:   # as for a repair: no answer on the record
        raise
    except Exception:   # a follow-up that fails leaves the answer as it was
        return answer
    return with_judgements(answer, more, missing)


def _criterion_keys(protocol: dict[str, Any]) -> list[str]:
    from kherad.domain.eligibility import criterion_ids
    return list(criterion_ids(protocol))


def _position_lines(position: dict[str, Any], *, peer: bool = False) -> list[str]:
    """One screener's position as it or another reads it: decision, judgements, quote and reasoning, sanitised."""
    span, _ = sanitize_untrusted(position.get("evidence_span") or SHARED.text("no_quote"), 1000)
    why, _ = sanitize_untrusted(position.get("rationale") or "", 2000)
    stand = {"decision": str(position.get("decision")), "uncertainty": str(position.get("uncertainty"))}
    if peer:
        lines = [PROMPTS.text("position_peer", label=str(position.get("label", PROMPTS.text("peer_unnamed"))),
                              focus=str(position.get("focus") or SHARED.text("focus_unspecified")), **stand)]
    else:
        lines = [SHARED.text("position_own", **stand)]
    judged = [item for item in position.get("criterion_judgements") or [] if isinstance(item, dict)]
    if judged:
        summary, _ = sanitize_untrusted("; ".join(
            f"{item.get('id')} {item.get('judgement')}" + (f" “{item['quote']}”" if item.get("quote") else "")
            + (f" ({item['analysis']})" if item.get("analysis") else "")
            for item in judged), 3000)
        lines.append("  " + PROMPTS.text("position_judgements", judgements=summary))
    return lines + ["  " + PROMPTS.text("position_quote", quote=span),
                    "  " + PROMPTS.text("position_reasoning", reasoning=why)]
