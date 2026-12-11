from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any

#: The one exclusion taxonomy, shared by agents, reviewers and PRISMA. Agents
#: used to give no reason at all, so every automated exclusion reported as
#: "unspecified" and the flow diagram's reason breakdown was empty for any review
#: that ran unattended. Kept here rather than in the workspace so the evaluators
#: can be told the vocabulary without importing the HTTP layer.
from kherad.domain.consensus import EXCLUSION_REASONS  # noqa: F401  (the vocabulary lives with the rules that use it)

#: Words an evaluator may use for a reason, mapped onto the taxonomy. Exact
#: taxonomy terms match first; the older ``*_not_eligible`` names and ordinary
#: phrasing ("preprint", "not peer reviewed") map too, so a named reason is not
#: flattened to "other" for being spelled differently. Each cue is a general word
#: for its category and is matched as a whole word: "age" inside "voltage" made a
#: converter excluded for its voltage range an exclusion for the wrong population,
#: and "device", "sensor", "model" and "method" -- left from a review of wearables
#: and machine learning -- sent another field's ordinary nouns to a category.
REASON_SYNONYMS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("full_text_unavailable", ("full text unavailable", "full-text unavailable", "no full text", "not retrieved")),
    ("duplicate", ("duplicate",)),
    ("wrong_publication_type", ("publication_type", "publication type", "preprint", "peer review", "peer-review",
                                "conference abstract", "abstract only", "editorial", "letter", "protocol", "review article",
                                "not original", "thesis", "book chapter")),
    ("wrong_study_design", ("study_design", "study design", "design", "case report", "qualitative", "simulation only")),
    ("wrong_data_source", ("data_source", "data source", "self-report", "self report", "questionnaire")),
    ("wrong_population", ("population", "participants", "children", "adolescent", "adolescents", "animal", "animals",
                          "age", "age group", "age range")),
    ("wrong_intervention", ("intervention", "exposure", "comparator")),
    ("wrong_outcome", ("outcome", "outcomes", "endpoint")),
    ("insufficient_information", ("insufficient", "not enough information", "cannot be assessed", "unclear")),
)


def normalise_exclusion_reason(raw: object) -> tuple[str | None, str | None]:
    """``(taxonomy term, the evaluator's own wording)`` for a reason it gave.

    ``None`` for the term when nothing was given; ``"other"`` when something was
    given that matches no category — the wording is kept either way.
    """
    text = str(raw or "").strip()
    if not text or text.lower() in {"none", "null"}:
        return None, None
    lowered = text.lower().replace("-", "_").replace(" ", "_")
    if lowered in EXCLUSION_REASONS:
        return lowered, text
    spaced = text.lower().replace("_", " ")
    for term, cues in REASON_SYNONYMS:
        if any(re.search(rf"(?<![a-z]){re.escape(cue.replace('_', ' '))}(?![a-z])", spaced) for cue in cues):
            return term, text
    return "other", text


@dataclass
class ScreeningDecision:
    record_key: str
    decision: str
    criteria_evaluated: list[str]
    evidence_span: str | None
    rationale: str
    uncertainty: str
    agent: str
    model_version: str
    timestamp: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    provenance_references: list[str] = field(default_factory=list)
    human_decision: dict[str, Any] | None = None
    #: What the model call cost: tokens, latency, how many attempts it took.
    #: None for a heuristic evaluator, which costs nothing and calls nothing.
    usage: dict[str, Any] | None = None
    #: From EXCLUSION_REASONS, for an exclusion. Optional because a screener may
    #: not be able to name one; an unnamed reason becomes "other" downstream
    #: rather than an invented one.
    exclusion_reason: str | None = None
    free_text_reason: str | None = None   #: the evaluator's own wording for an exclusion
    #: The record had no abstract and the decision was made on the title alone.
    #: Carried so every reader can weigh it as the thinner evidence it is, and
    #: so the report can say how many records were decided this way.
    title_only: bool = False
    #: One ``{"id", "judgement", "quote", "grounded"}`` per criterion asked, when
    #: the screener judged the criteria one at a time; the decision is then
    #: derived from them (``domain.eligibility.aggregate_screening``). None for
    #: a holistic decision.
    criterion_judgements: list[dict[str, Any]] | None = None
    deciding_criterion: str | None = None      #: the criterion an exclusion rests on
    not_established: list[str] | None = None   #: inclusion criteria left open by an uncertain vote
    #: Criteria the record says nothing about at all, as against ones it
    #: touches without settling. Excludes only for a core criterion, and only
    #: when a search of the abstract for its terms confirms it (absence_exclusion).
    absent: list[str] | None = None
    #: The exclusion rests on a core criterion the abstract never mentions,
    #: confirmed by searching it for the concept's terms, rather than on a quote.
    absence_exclusion: bool = False

    def __post_init__(self) -> None:
        if self.decision not in {"include", "exclude", "uncertain"}:
            raise ValueError("screening decision must be include, exclude, or uncertain")
        if self.exclusion_reason and self.exclusion_reason not in EXCLUSION_REASONS:
            term, wording = normalise_exclusion_reason(self.exclusion_reason)
            self.free_text_reason = self.free_text_reason or wording
            self.exclusion_reason = term or "other"
        if self.decision != "exclude" and not self.evidence_span:
            self.uncertainty = "insufficient evidence"
