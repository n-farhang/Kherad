"""The model at the planning seam.

``LLMReviewPlanner`` implements ``Agent``, so it drops into the orchestrator
where the hand-written planner sits today. It does not replace that planner: it
wraps it.

The action space is deliberately narrow in this first increment, and the reason
is structural rather than cautious. PRISMA fixes the phase order and each phase
delegate already owns the choice *within* its phase, so at the top of the system
there is almost always exactly one legal next action. A planner that "picks the
next action" would therefore be picking from a set of one. The judgment that is
actually missing is supervisory: looking at where the review stands and saying
whether carrying on is sound. So the model gets three moves:

* ``proceed``  — the baseline action is sound; take it.
* ``flag``     — take it, but record a concern against it in provenance.
* ``escalate`` — do not take it; open a checkpoint and put the concern to a human.

It can therefore stop the pipeline and involve a person, which is real authority.
It cannot invent an action, reorder a phase, or skip a checkpoint the baseline
planner opened — when the baseline returns a human gate the model is not even
consulted, because a gate the model could argue with is not a gate.

If the endpoint is missing, slow, or answering with nonsense, the baseline action
is taken unchanged and the review continues. The model is an improvement to the
planner, never a dependency of it.
"""
from __future__ import annotations

import hashlib
import json
import logging
from dataclasses import dataclass, field, replace
from typing import Any

from kherad.agents.planning.digest import DigestLimits, render_digest, state_digest
from kherad.domain.contracts import Action, Agent
from kherad.domain.state.keys import Gate, StateKey
from kherad.infrastructure.config import planner_endpoint
from kherad.infrastructure.llm import NO_KEY, OUTPUT_RULE, LLMSettings, OpenAICompatibleClient
from kherad.infrastructure.prompts import prompts

logger = logging.getLogger(__name__)

PLANNER_DECISIONS = ("proceed", "flag", "escalate")
MAX_RATIONALE = 600
MAX_CONCERN = 400

#: What the planner is told, from ``planner.prompt.yaml`` beside this module.
PROMPTS = prompts("planner")
SYSTEM_PROMPT = "\n".join([
    PROMPTS.text("role"), "",
    PROMPTS.text("decisions"), "",
    PROMPTS.text("escalate_only"), "",
    PROMPTS.text("state_not_subject"), "",
    PROMPTS.text("schema"),
    OUTPUT_RULE,
])


@dataclass(frozen=True)
class PlannerVerdict:
    """What the model said, and whether it was usable."""

    decision: str
    rationale: str = ""
    concern: str | None = None
    model_version: str | None = None
    valid: bool = True
    invalid_reason: str = ""

    def as_provenance(self) -> dict[str, Any]:
        """What is recorded of a judgement: what was said, by which model, under which prompt."""
        return {"decision": self.decision, "rationale": self.rationale, "concern": self.concern,
                "model_version": self.model_version, "prompt_version": PROMPTS.version}


def planner_settings_from_env(prefix: str = "KHERAD_PLANNER") -> LLMSettings | None:
    """Planner credentials, kept separate from the evaluators' on purpose.

    Muse-Glimmer degrades under greedy decoding, so the planner samples; the
    screening evaluators must stay reproducible and keep their own models, since
    one model behind all three collapses the consensus into a single opinion.
    """
    chosen = planner_endpoint(prefix)
    if not chosen.model:
        return None
    return LLMSettings(
        model=chosen.model,
        base_url=chosen.base_url,
        api_key=chosen.api_key or NO_KEY,
        temperature=chosen.temperature,
        timeout=chosen.timeout,
        persona="planner",
        extra={"top_p": chosen.top_p} if chosen.top_p is not None else {},
    )


def evidence_stamp(state: dict[str, Any]) -> str:
    """What identifies the evidence base as it stands: the records, the searches and the configuration.

    A reviewer who approves an escalation accepts the planner's concern about
    the review as it now is, not about one step of it. Screening is one step
    per record, so an approval keyed to the step was asked again for the next
    record -- thousands of times. Progress through a phase does not change
    this stamp; new records, a new search or a new configuration does.
    """
    body = json.dumps({"record_count": len(state.get(StateKey.RECORDS) or {}),
                       "searches": len(state.get(StateKey.SEARCH_HISTORY) or []),
                       "configuration": state.get(StateKey.WORKFLOW_VERSION)}, sort_keys=True)
    return hashlib.sha256(body.encode("utf-8")).hexdigest()[:16]


def accepted_concerns(state: dict[str, Any]) -> list[dict[str, Any]]:
    """Concerns the reviewer approved over, each with the evidence base it was accepted on."""
    return [entry for entry in (state.get(StateKey.PLANNER_OVERRIDES) or {}).values()
            if isinstance(entry, dict) and entry.get("stamp")]


def _clip(text: Any, limit: int) -> str:
    value = " ".join(str(text or "").split())
    return value if len(value) <= limit else value[: limit - 1].rstrip() + "…"


def validate_verdict(payload: Any, model_version: str | None) -> PlannerVerdict:
    """Reject anything that is not one of the three moves, with its reasoning."""
    if not isinstance(payload, dict):
        return PlannerVerdict("proceed", model_version=model_version, valid=False,
                              invalid_reason="the model did not return a JSON object")
    decision = str(payload.get("decision", "")).strip().lower()
    if decision not in PLANNER_DECISIONS:
        return PlannerVerdict("proceed", model_version=model_version, valid=False,
                              invalid_reason=f"unknown decision: {decision or '(empty)'}")
    rationale = _clip(payload.get("rationale"), MAX_RATIONALE)
    if not rationale:
        return PlannerVerdict("proceed", model_version=model_version, valid=False,
                              invalid_reason="no rationale was given")
    concern = _clip(payload.get("concern"), MAX_CONCERN) or None
    if decision in {"flag", "escalate"} and not concern:
        return PlannerVerdict("proceed", model_version=model_version, valid=False,
                              invalid_reason=f"'{decision}' without a concern")
    return PlannerVerdict(decision, rationale, concern, model_version)


@dataclass
class LLMReviewPlanner:
    """Wrap a deterministic planner with a supervisory judgment."""

    baseline: Agent
    client: OpenAICompatibleClient | None = None
    store: Any = None
    review_id: str | None = None
    limits: DigestLimits = field(default_factory=DigestLimits)
    max_consecutive_failures: int = 3
    name: str = "llm_review_planner"
    _failures: int = field(default=0, init=False, repr=False)
    _degraded: bool = field(default=False, init=False, repr=False)

    def __getattr__(self, item: str) -> Any:
        """Forward to the wrapped planner, so wrapping changes no behaviour but judgment."""
        if item.startswith("_"):
            raise AttributeError(item)
        return getattr(self.baseline, item)

    @property
    def degraded(self) -> bool:
        """True once the model has been taken out of the loop for this session."""
        return self._degraded

    @property
    def model_version(self) -> str | None:
        return self.client.settings.ref if self.client else None

    # ----------------------------------------------------------------- prompt
    def _events(self) -> list[dict[str, Any]]:
        if self.store is None or self.review_id is None:
            return []
        try:
            # The digest only renders the most recent handful; reading the tail
            # keeps the planner call independent of how long the review has run.
            return self.store.events(self.review_id, limit=max(self.limits.max_recent_events * 8, 50))
        except Exception:  # provenance is not required to form a judgment
            return []

    def brief(self, state: dict[str, Any], action: Action) -> str:
        digest = state_digest(state, events=self._events(), limits=self.limits)
        accepted = accepted_concerns(state)[-5:]
        return "\n".join([
            render_digest(digest, self.limits),
            "",
            *([PROMPTS.text("accepted_heading"),
               *[f"  - {_clip(entry.get('concern'), 300)}" for entry in accepted],
               "  " + PROMPTS.text("accepted_rule"), ""] if accepted else []),
            PROMPTS.text("action_heading"),
            "  " + PROMPTS.text("action_name", name=action.name),
            "  " + PROMPTS.text("action_tool", tool=action.tool or PROMPTS.text("no_tool")),
            "  " + PROMPTS.text("action_rationale",
                                rationale=_clip(action.rationale, 300) or PROMPTS.text("no_rationale")),
            "",
            PROMPTS.text("ask"),
        ])

    # ----------------------------------------------------------------- judging
    def judge(self, state: dict[str, Any], action: Action) -> PlannerVerdict | None:
        """Ask the model. ``None`` means it was not consulted or could not answer."""
        if self.client is None or self._degraded:
            return None
        try:
            payload = self.client.complete_json(SYSTEM_PROMPT, self.brief(state, action))
        except Exception as exc:
            self._record_failure(f"{type(exc).__name__}: {exc}")
            return None
        verdict = validate_verdict(payload, self.model_version)
        if not verdict.valid:
            self._record_failure(verdict.invalid_reason)
            return None
        self._failures = 0
        return verdict

    def _record_failure(self, reason: str) -> None:
        self._failures += 1
        logger.warning("planner call failed (%d/%d): %s", self._failures, self.max_consecutive_failures, reason)
        if self._failures >= self.max_consecutive_failures:
            self._degraded = True
            logger.error("planner disabled after %d consecutive failures; the deterministic planner continues",
                         self._failures)

    # ------------------------------------------------------------------ agent
    def choose_action(self, state: dict[str, Any]) -> Action | None:
        action = self.baseline.choose_action(state)
        if action is None:
            return None
        if action.requires_human:
            # A checkpoint the model could argue with is not a checkpoint.
            return action
        stamp = evidence_stamp(state)
        accepted_here = [entry for entry in accepted_concerns(state) if entry["stamp"] == stamp]
        verdict = self.judge(state, action)
        if verdict is None:
            return action
        if verdict.decision == "escalate" and accepted_here:
            # The reviewer already accepted a concern on this evidence base and chose
            # to proceed. Another stop before every step of it is the loop they were
            # caught in; the concern is kept, as a flag, and the step is taken.
            payload = dict(action.input)
            payload["planner"] = {**verdict.as_provenance(), "decision": "flag",
                                  "downgraded_from": "escalate",
                                  "downgrade_reason": "the reviewer accepted an escalation on this evidence base"}
            return replace(action, input=payload, rationale=verdict.rationale or action.rationale)
        if verdict.decision == "escalate":
            return Action(
                Gate.PLANNER_ESCALATION,
                requires_human=True,
                input={
                    "gate": "planner_escalation",
                    "deferred_action": action.name,
                    "concern": verdict.concern,
                    "planner": verdict.as_provenance(),
                    # Approving means "I have seen this; proceed": recorded in the state
                    # with the evidence base it was accepted on. A rejection applies
                    # none of it and blocks, as before.
                    "human_state_update": {StateKey.PLANNER_OVERRIDES: {
                        hashlib.sha256(f"{stamp}|{verdict.concern}".encode("utf-8")).hexdigest()[:16]: {
                            "stamp": stamp, "concern": _clip(verdict.concern, 500), "deferred_action": action.name}}},
                },
                rationale=verdict.rationale,
            )
        payload = dict(action.input)
        payload["planner"] = verdict.as_provenance()
        return replace(action, input=payload, rationale=verdict.rationale or action.rationale)
