"""The search agent's reasoning step, exposed as an auditable tool.

`SearchStrategyTool` looks at what the search has actually produced and decides
one of three things: keep searching, propose a revised query for one database,
or conclude that searching further is not worthwhile. It is a tool rather than
hidden planner logic so that every judgement is a provenance event carrying the
model version, the observation it reasoned over, and its rationale.

Two boundaries are deliberate:

* A proposal is never executed on the agent's own authority. Changing a query
  changes the protocol, so it goes to a human gate. The agent decides *when* to
  search and *what to suggest*; the reviewer decides what the search *is*.
* Proposals are mechanically validated before a reviewer ever sees them, so a
  malformed or silently broadening query is rejected rather than argued about.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

from kherad.agents.search.diagnostics import build_diagnostics, validate_query
from kherad.domain.contracts import Action, Observation
from kherad.infrastructure.llm import OUTPUT_RULE
from kherad.infrastructure.prompts import prompts

MAX_RATIONALE = 1200


@dataclass
class SearchProposal:
    action: str  # "revise" | "conclude"
    rationale: str
    source: str | None = None
    proposed_query: str | None = None
    concept_block: str | None = None
    change: str | None = None  # broaden | narrow | fix_syntax
    expected_effect: str | None = None
    model_version: str | None = None
    #: The prompt the proposal was reasoned under; ``None`` for one no model reasoned about.
    prompt_version: str | None = None
    validation: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


#: What the strategist is told, from ``search_strategy.prompt.yaml`` beside this module.
PROMPTS = prompts("search_strategy")
SYSTEM = "\n".join([PROMPTS.text("system"), OUTPUT_RULE])


class SearchStrategyTool:
    """Reason over observed search progress and propose the next strategic move."""

    name = "search_strategy"

    def __init__(self, client: Any | None = None, *, sources: list[str] | None = None,
                 max_revisions: int = 3, model_version: str = "deterministic") -> None:
        self.client = client
        self.sources = sources or []
        self.max_revisions = max_revisions
        self.model_version = model_version

    # ------------------------------------------------------------------ tool
    def execute(self, state: dict[str, Any], action: Action) -> Observation:
        sources = action.input.get("sources") or self.sources
        queries: dict[str, str] = action.input.get("queries") or {}
        diagnostics = build_diagnostics(state, sources)
        if diagnostics.revisions_applied >= self.max_revisions:
            proposal = SearchProposal("conclude", "The agreed limit on query revisions has been reached.",
                                      model_version=self.model_version)
        elif self.client is None:
            # No model configured. Say so rather than pretending to have reasoned.
            proposal = SearchProposal(
                "conclude",
                "No language model is configured, so no query revision was reasoned about. "
                "Every database in the protocol has been searched.",
                model_version="deterministic")
        else:
            try:
                proposal = self._reason(diagnostics, queries, sources)
            except Exception as exc:
                return Observation(False, message=f"search strategist failed: {type(exc).__name__}: {exc}",
                                   retryable=True)

        rejected = {item.get("source") for item in diagnostics.rejected_revisions}
        if proposal.action == "revise" and proposal.source in rejected:
            proposal = SearchProposal(
                "conclude",
                f"A revision for {proposal.source} was already rejected by the reviewer; not proposing another.",
                model_version=proposal.model_version, prompt_version=proposal.prompt_version)

        if proposal.action == "revise":
            problems = validate_query(proposal.source or "", proposal.proposed_query or "",
                                      previous=queries.get(proposal.source or ""))
            proposal.validation = problems
            if problems:
                # A malformed proposal is recorded and dropped, never shown as a usable option.
                proposal = SearchProposal(
                    "conclude",
                    "The proposed revision failed validation and was discarded: " + "; ".join(problems),
                    model_version=proposal.model_version, prompt_version=proposal.prompt_version,
                    validation=problems)

        update: dict[str, Any] = {
            "search_diagnostics": diagnostics.to_dict(),
            "pending_revision": proposal.to_dict() if proposal.action == "revise" else None,
            "search_strategy_conclusion": proposal.rationale if proposal.action == "conclude" else None,
        }
        return Observation(
            True,
            result={"state_update": update, "proposal": proposal.to_dict()},
            uncertainty="; ".join(proposal.validation) if proposal.validation else None,
            source_references=[f"database://{name}" for name in sources],
        )

    # ------------------------------------------------------------- reasoning
    def _reason(self, diagnostics, queries: dict[str, str], sources: list[str]) -> SearchProposal:
        user = "\n".join([
            PROMPTS.text("databases", sources=", ".join(sources)),
            "",
            PROMPTS.text("approved_heading"),
            *[f"--- {name} ---\n{queries.get(name, PROMPTS.text('no_query'))}" for name in sources],
            "",
            PROMPTS.text("returned_heading"),
            diagnostics.summary(),
        ])
        raw = self.client.complete_json(SYSTEM, user)
        action = str(raw.get("action", "")).lower().strip()
        if action not in {"revise", "conclude"}:
            raise ValueError(f"invalid strategist action: {action!r}")
        source = raw.get("source")
        if action == "revise":
            if source not in sources:
                raise ValueError(f"strategist named a database that is not in the review: {source!r}")
            if not str(raw.get("proposed_query") or "").strip():
                raise ValueError("a revision must include the complete replacement query")
        change = str(raw.get("change") or "").lower() or None
        if change not in {"broaden", "narrow", "fix_syntax", None}:
            change = None
        return SearchProposal(
            action=action,
            rationale=str(raw.get("rationale", ""))[:MAX_RATIONALE],
            source=source if action == "revise" else None,
            proposed_query=str(raw["proposed_query"]).strip() if action == "revise" else None,
            concept_block=str(raw.get("concept_block") or "") or None,
            change=change,
            expected_effect=str(raw.get("expected_effect") or "") or None,
            model_version=self.model_version,
            prompt_version=PROMPTS.version,
        )
