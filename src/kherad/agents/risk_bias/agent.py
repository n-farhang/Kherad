from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from kherad.agents.fulltext.agent import human_included
from kherad.agents.risk_bias.tool import applicable_frameworks, review_checklist
from kherad.domain.contracts import Action
from kherad.domain.state.document import ReviewState
from kherad.domain.state.keys import Gate, Phase


@dataclass
class RiskBiasAgent:
    """Assess each human-eligible report under every selected framework its design fits, each separately.

    ``reports`` may be ``None`` to use the reports a human included at the
    full-text stage.  Study designs come from the supplied mapping, then from
    extracted ``study_design`` fields, then from the configured framework.
    Reviewer framework choices persisted under ``risk_framework_overrides``
    take precedence.
    """

    reports: list[str] | None
    study_designs: dict[str, str | None] = field(default_factory=dict)
    configured_framework: str | None = None
    #: What the protocol declared: the instruments this review may use, and its
    #: answer for a design they do not decide between. Empty means every
    #: instrument is available and an ambiguous design is a reviewer's question.
    allowed_frameworks: tuple[str, ...] = ()
    fallback_framework: str | None = None
    #: The protocol's reason for assessing no report, where it gives one
    #: (``risk_of_bias_policy.not_assessed``); the phase then goes straight to its sign-off.
    not_assessed: str | None = None
    #: The review's own appraisal checklist, as its protocol wrote it
    #: (``risk_of_bias_policy.checklist``): applied to every report, whatever its design.
    checklist: dict[str, Any] | None = None
    name: str = "risk_of_bias_agent"

    def _design(self, state: dict[str, Any], report_id: str) -> str | None:
        if report_id in self.study_designs:
            return self.study_designs[report_id]
        extraction = ReviewState(state).entry(Phase.EXTRACTION, report_id)
        for item in extraction.fields if extraction else []:
            if str(item.get("field", "")).lower() in {"study_design", "design"} and item.get("value"):
                return str(item["value"])
        return None

    def choose_action(self, state: dict[str, Any]) -> Action | None:
        if state.get("status") in {"completed", "blocked"} or str(state.get("status", "")).startswith("awaiting_human"):
            return None
        if self.not_assessed:
            return Action(Gate.RISK_OF_BIAS_COMPLETE, requires_human=True,
                          input={"gate": "risk_of_bias_approval", "not_assessed": self.not_assessed})
        assessments = ReviewState(state).entries(Phase.RISK_OF_BIAS)
        overrides = state.get("risk_framework_overrides", {}) or {}
        reports = self.reports if self.reports is not None else human_included(state, Phase.ELIGIBILITY.collection)
        for report_id in reports:
            done = assessments.get(report_id)
            if done and done.live:
                continue   # a withdrawn assessment — reset, or superseded — is not one
            design = self._design(state, report_id)
            configured = overrides.get(report_id) or self.configured_framework
            # Every selected instrument that fits the design, each assessed on its
            # own; a reviewer is asked only when none fits.
            frameworks = applicable_frameworks(design, configured, allowed=self.allowed_frameworks,
                                               fallback=self.fallback_framework, checklist=review_checklist(self.checklist))
            if not frameworks:
                return Action(Gate.SELECT_RISK_FRAMEWORK, requires_human=True,
                              input={"report_id": report_id, "target_id": report_id, "study_design": design,
                                     "allowed": list(self.allowed_frameworks), "gate": "framework_selection"})
            return Action("assess_risk_of_bias", "risk_of_bias_assessment",
                          {"report_id": report_id, "study_design": design, "configured_framework": configured,
                           "frameworks": [framework.name for framework in frameworks],
                           "allowed_frameworks": list(self.allowed_frameworks),
                           "fallback_framework": self.fallback_framework,
                           **({"checklist": self.checklist} if self.checklist else {})})
        return Action(Gate.RISK_OF_BIAS_COMPLETE, requires_human=True, input={"gate": "risk_of_bias_approval"})
