from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from kherad.domain.state.keys import Phase, StateKey

#: Human reviewers beside the agents: Reviewer 1 and Reviewer 2.
MAX_REVIEWERS = 2


def normalise_reviewers(value: Any, limit: int | None = MAX_REVIEWERS) -> list[str]:
    """The protocol's reviewer names: at most two, distinct, non-empty.

    Accepts plain names or ``{"name": ...}`` objects; returns names. ``limit``
    is checked when names are set. Reading a stored review passes None: one
    saved when three were allowed must still open, and keeps its three.
    """
    if value in (None, ""):
        return []
    if not isinstance(value, list):
        raise ValueError("reviewers must be a list of names")
    names: list[str] = []
    for item in value:
        name = item.get("name") if isinstance(item, dict) else item
        name = str(name or "").strip()
        if not name:
            raise ValueError("a reviewer needs a name")
        if name.lower() in {n.lower() for n in names}:
            raise ValueError(f"reviewer named twice: {name}")
        names.append(name)
    if limit is not None and len(names) > limit:
        raise ValueError(f"at most {limit} reviewers can be named")
    return names


#: A glossary is reading aid, not a second protocol: bounded so it cannot
#: crowd the criteria out of a model's context.
MAX_GLOSSARY_ENTRIES = 40
MAX_GLOSSARY_ENTRY = 400


def normalise_glossary(value: Any) -> list[str]:
    """The protocol's glossary: one term and its meaning per line, as the review uses it.

    Accepts a list of lines or one block of text. Blank lines go; a line too long
    or a list too long is refused rather than cut, since a cut definition says
    something the reviewer did not write.
    """
    if value in (None, ""):
        return []
    items = value.splitlines() if isinstance(value, str) else value
    if not isinstance(items, list):
        raise ValueError("glossary must be a list of lines, one term and its meaning per line")
    lines = [" ".join(str(item or "").split()) for item in items]
    lines = [line for line in lines if line]
    if len(lines) > MAX_GLOSSARY_ENTRIES:
        raise ValueError(f"a glossary holds at most {MAX_GLOSSARY_ENTRIES} entries")
    long = next((line for line in lines if len(line) > MAX_GLOSSARY_ENTRY), None)
    if long:
        raise ValueError(f"a glossary entry is at most {MAX_GLOSSARY_ENTRY} characters: {long[:60]}…")
    return lines


#: The prompt pieces a review may word for itself: what to look for in an
#: abstract and in a full text. Everything else in a prompt -- the answer
#: format, the quoting rules, untrusted text, reading a paper in parts,
#: deliberation -- is how the system works, and the same for every review.
#: Named ``<prompt>.<piece>``, after the ``<prompt>.prompt.yaml`` file the piece is in.
EDITABLE_PROMPTS = {
    "shared.focus_eligibility": "Screener A's viewpoint: eligibility as written",
    "shared.focus_methodology": "Screener B's viewpoint: methodological rigour",
    "shared.focus_relevance": "Screener C's viewpoint: relevance to the question",
    "fulltext.results_rule": "Full text: when an outcome counts as reported",
    "fulltext.publication_type_rule": "Full text: what counts as original research",
}
MAX_PROMPT_OVERRIDE = 2000


def normalise_prompt_overrides(value: Any) -> dict[str, str]:
    """A review's own wording for the pieces it may replace; an empty one goes back to the default.

    Refused rather than trimmed: a piece that is not editable, or one longer
    than a prompt piece should be, says something the system did not agree to.
    """
    if value in (None, ""):
        return {}
    if not isinstance(value, dict):
        raise ValueError("prompt_overrides must map a prompt piece to its wording")
    kept: dict[str, str] = {}
    for key, text in value.items():
        if key not in EDITABLE_PROMPTS:
            raise ValueError(f"{key!r} is not a prompt a review may change; these are: {', '.join(EDITABLE_PROMPTS)}")
        text = " ".join(str(text or "").split())
        if not text:
            continue
        if len(text) > MAX_PROMPT_OVERRIDE:
            raise ValueError(f"{key} is at most {MAX_PROMPT_OVERRIDE} characters")
        if "{{" in text:
            raise ValueError(f"{key} cannot contain '{{{{': it marks a placeholder")
        kept[key] = text
    return kept


@dataclass
class ReviewConfig:
    """Versioned, domain-neutral protocol for one systematic review."""

    review_id: str
    version: int
    research_question: str
    title: str = ""
    inclusion_criteria: list[str] = field(default_factory=list)
    exclusion_criteria: list[str] = field(default_factory=list)
    study_designs: list[str] = field(default_factory=list)
    population: str | None = None
    intervention: str | None = None
    comparator: str | None = None
    outcomes: list[str] = field(default_factory=list)
    #: How this review uses its terms: definitions, synonyms, borderline cases,
    #: one per line. Every screener and full-text assessor reads the criteria
    #: with it. Part of the protocol: it freezes with the criteria it explains.
    glossary: list[str] = field(default_factory=list)
    #: The review's own wording for the prompt pieces it may replace
    #: (EDITABLE_PROMPTS). Part of the protocol, frozen with the criteria, and
    #: every decision made with it records that it was.
    prompt_overrides: dict[str, str] = field(default_factory=dict)
    search_sources: list[str] = field(default_factory=list)
    search_strategy: dict[str, Any] = field(default_factory=dict)
    #: How the search is run rather than what it asks. ``max_records_per_source``
    #: caps what one database may contribute, which is how the whole workflow is
    #: run over a corpus small enough to finish; the cap is recorded on each search
    #: so a deliberately shortened search is never read as a database with nothing
    #: more to give.
    search_policy: dict[str, Any] = field(default_factory=dict)
    screening_policy: dict[str, Any] = field(default_factory=dict)
    #: The people who screen, by name: none, one, or two (Reviewer 1, then
    #: Reviewer 2). Two means every record is decided independently by each of
    #: them where a person decides; none or one means one reviewer of record.
    #: Where the workspace has accounts these are account usernames.
    reviewers: list[Any] = field(default_factory=list)
    extraction_schema: dict[str, Any] = field(default_factory=dict)
    risk_of_bias_framework: str | None = None
    synthesis_strategy: dict[str, Any] = field(default_factory=dict)
    human_approval_gates: list[str] = field(default_factory=list)
    completion_criteria: dict[str, Any] = field(default_factory=dict)
    #: ``known_relevant``: records already known to belong in this review, declared
    #: before screening and traced through it afterwards. Without them the review
    #: can measure agreement but not accuracy — see ``src/kherad/recall.py``.
    validation: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.review_id.strip():
            raise ValueError("review_id must not be empty")
        if self.version < 1:
            raise ValueError("version must be at least 1")
        if not self.research_question.strip():
            raise ValueError("research_question must not be empty")
        if not self.search_sources:
            raise ValueError("at least one search source is required")
        if not self.human_approval_gates:
            raise ValueError("human_approval_gates must be explicit")
        self.reviewers = normalise_reviewers(self.reviewers)
        self.glossary = normalise_glossary(self.glossary)
        self.prompt_overrides = normalise_prompt_overrides(self.prompt_overrides)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def save(self, path: str | Path) -> None:
        destination = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(json.dumps(self.to_dict(), indent=2, sort_keys=True) + "\n", encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "ReviewConfig":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            raise ValueError("review configuration must contain a JSON object")
        return cls(**data)


def initial_state(config: ReviewConfig, review_id: str) -> dict[str, Any]:
    """The state a review starts in.

    Lived in the CLI script, which meant creating a review required code outside
    the package: the workspace could serve a review and never make one. It is a
    property of what a review *is*, so it belongs with the protocol that defines it.
    """
    return {
        "status": "running", "review_id": review_id, StateKey.WORKFLOW_VERSION: config.version,
        "criteria": {"inclusion": config.inclusion_criteria, "exclusion": config.exclusion_criteria},
        "inclusion_criteria": config.inclusion_criteria,
        "exclusion_criteria": config.exclusion_criteria,
        StateKey.REVIEW_CONFIG: config.to_dict(), StateKey.RECORDS: {}, Phase.SCREENING.collection: {},
        Phase.ELIGIBILITY.collection: {}, Phase.RETRIEVAL.collection: {}, Phase.EXTRACTION.collection: {},
        Phase.RISK_OF_BIAS.collection: {}, StateKey.PRISMA: {}, StateKey.CRITERIA_APPROVED: False,
    }
