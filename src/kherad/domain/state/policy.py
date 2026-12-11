"""Who decides what, in this review: the execution policy.

A pure function of the protocol. Three modes, the checkpoints a person
answers in each, and the one rule everything downstream stands on -- whose
decision on a record is the decision of record. It lives beside the state
document because the document needs it to answer that question, and nothing
here needs anything above the state package.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterable

from kherad.domain.state.keys import Gate, Phase, StateKey, evidence_gate

MODES = ("automated", "human_in_loop", "step_by_step")

#: The points at which a review can wait for a person, in workflow order.
#: ``screening`` and ``eligibility`` are the per-record include/exclude calls;
#: ``screening_approval`` is the separate act of confirming the screening phase
#: is finished. They are distinct because they were always resolved by different
#: parties in a human-in-the-loop review — the person makes each call, the runner
#: confirms the phase — and folding them together stopped every such review at a
#: confirmation the reviewer never used to see.
CHECKPOINTS = ("criteria", "search", "screening", "screening_approval", "eligibility", "extraction",
               "risk_bias", "synthesis", "reporting", "final")

#: Gate name (as the orchestrator raises it) -> checkpoint it belongs to.
#: ``evidence_human_review`` is split by target because screening and eligibility
#: are separately configurable.
#: Where a person decides when a human-in-the-loop review names no checkpoints:
#: every include/exclude call, every risk-of-bias adjudication, and sign-off.
#: Protocol and form both read this one set; when they kept their own copies the
#: form's lacked ``risk_bias``, and a reviewer who chose human-in-the-loop without
#: ticking boxes had the runner adjudicate risk of bias for them.
DEFAULT_HUMAN_CHECKPOINTS = frozenset({"screening", "eligibility", "risk_bias", "final"})

#: What the run-settings form pre-ticked for a human-in-the-loop review until
#: 2026-09-28. The form always saves an explicit list, so a review saved then
#: without touching the boxes stores exactly this, and it cannot be told from a
#: reviewer who unticked risk of bias on purpose.
LEGACY_FORM_CHECKPOINTS = (Phase.SCREENING.checkpoint, Phase.ELIGIBILITY.checkpoint, "final")


def risk_of_bias_not_assessed(config: dict[str, Any] | None) -> str | None:
    """The protocol's reason for not assessing risk of bias, or ``None`` where it is assessed.

    Every instrument here was built for a kind of health study. A review of hardware
    prototypes or of benchmark evaluations has no report any of them fits, and was
    stopped at each one to have a person name an instrument that did not apply. A
    protocol may say instead that risk of bias is not assessed and why
    (``risk_of_bias_policy.not_assessed``): the phase then asks nothing of any report,
    and the review says so wherever it would have reported the assessments.
    """
    reason = ((config or {}).get("risk_of_bias_policy") or {}).get("not_assessed")
    return reason.strip() if isinstance(reason, str) and reason.strip() else None


def risk_bias_left_by_old_form_default(config: dict[str, Any] | None) -> bool:
    """Whether risk of bias goes to the runner only because of what the form once pre-ticked.

    True when the review keeps a person in the loop, its stored checkpoints are
    exactly the old pre-ticked list, and nothing else in the protocol says who
    settles an uncertain risk-of-bias domain. A protocol that answers that
    question itself (``risk_of_bias_policy.human_adjudication``) chose.
    """
    config = config or {}
    explicit = config.get("execution_policy") or {}
    listed = explicit.get("human_checkpoints")
    if str(explicit.get("mode") or "") not in {"human_in_loop", "step_by_step"} or not isinstance(listed, list):
        return False
    if (config.get("risk_of_bias_policy") or {}).get("human_adjudication") is not None:
        return False
    return _normalise(listed) == frozenset(LEGACY_FORM_CHECKPOINTS)

#: Who calls a possible title duplicate. It is a record-level call -- whether a
#: record is screened at all -- so it waits for whoever makes the record-level
#: calls in screening. The deduplication tool (which settles candidates by rule
#: when nobody will) and the completion audit (which blocks on candidates a
#: person has yet to call) both read it; when the tool asked ``automated`` and
#: the audit asked nothing, a human-in-the-loop review that had handed screening
#: to the runner was left with candidates nobody would answer, blocking it.
DUPLICATE_CHECKPOINT = Phase.SCREENING.checkpoint

GATE_CHECKPOINT: dict[str, str] = {
    Gate.APPROVE_CRITERIA: "criteria",
    Gate.SEARCH_COMPLETE: "search",
    Gate.SEARCH_SUFFICIENCY_ESCALATION: "search",
    Gate.APPROVE_SEARCH_REVISION: "search",
    evidence_gate(Phase.SCREENING): "screening",
    Gate.SCREENING_COMPLETE: "screening_approval",
    evidence_gate(Phase.ELIGIBILITY): "eligibility",
    Gate.FULLTEXT_EXTRACTION_COMPLETE: "extraction",
    Gate.SELECT_RISK_FRAMEWORK: "risk_bias",
    Gate.RISK_BIAS_HUMAN_REVIEW: "risk_bias",
    Gate.RISK_OF_BIAS_COMPLETE: "risk_bias",
    Gate.SYNTHESIS_COMPLETE: "synthesis",
    Gate.REPORT_COMPLETE: "reporting",
    Gate.COMPLETE_REVIEW: "final",
    Gate.PLANNER_ESCALATION: "final",
}

#: Names accepted in configuration for each checkpoint, so a protocol written
#: against the old gate vocabulary keeps meaning what it meant.
_ALIASES: dict[str, str] = {
    "protocol": "criteria", "approve_criteria": "criteria",
    "search_complete": "search",
    "title_abstract": "screening", StateKey.SCREENING_COMPLETE: "screening_approval",
    "screening_approval": "screening_approval",
    "fulltext": "eligibility", "full_text": "eligibility", "fulltext_eligibility": "eligibility",
    "fulltext_extraction_complete": "extraction",
    "risk_of_bias": "risk_bias", "risk_of_bias_complete": "risk_bias", "rob": "risk_bias",
    "synthesis_complete": "synthesis",
    "report": "reporting", "report_complete": "reporting", "prisma": "reporting",
    "complete_review": "final", "completion": "final", "final_approval": "final",
}


def _normalise(names: Iterable[Any]) -> frozenset[str]:
    out = set()
    for name in names or ():
        key = str(name).strip().lower()
        key = _ALIASES.get(key, key)
        if key in CHECKPOINTS:
            out.add(key)
    return frozenset(out)


@dataclass(frozen=True)
class ExecutionPolicy:
    mode: str
    human_checkpoints: frozenset[str]
    #: ``per_record`` stops after every screened record; ``after_screening`` puts
    #: the reviewer in front of a full queue. Only meaningful when screening is a
    #: human checkpoint.
    review_mode: str = "after_screening"
    #: A review is allowed to be screened, assessed and extracted by the heuristic
    #: placeholders only if it says so. A real review never falls back to them
    #: silently; the audit refuses to complete one that did.
    allow_heuristic_evaluators: bool = False

    # ------------------------------------------------------------ construction
    @classmethod
    def from_config(cls, config: dict[str, Any] | None) -> "ExecutionPolicy":
        """Read the policy, deriving it from the older settings where absent.

        Precedence: ``execution_policy`` when present. Otherwise
        ``screening_policy.human_required: false`` means ``automated`` and anything
        else means ``human_in_loop`` with the protocol's ``human_approval_gates``
        as the human checkpoints — which is what every existing review meant.
        """
        config = config or {}
        explicit = config.get("execution_policy") or {}
        screening = config.get("screening_policy") or {}
        mode = str(explicit.get("mode") or "").strip().lower()
        if mode not in MODES:
            mode = "automated" if screening.get("human_required", True) is False else "human_in_loop"
        listed = explicit.get("human_checkpoints")
        if listed is not None:
            checkpoints = _normalise(listed)
        elif mode == "automated":
            checkpoints = frozenset()
        else:
            # The legacy meaning of human-in-the-loop, as the system actually
            # behaved: a person makes each include/exclude call and signs the
            # review off; the runner resolves the process checkpoints between.
            # ``human_approval_gates`` was required by the protocol and consulted
            # by nothing, so it is deliberately not read here — treating its nine
            # entries as stopping points would turn every existing review into one
            # that stops at the protocol gate and waits. A protocol that wants
            # more human checkpoints names them in execution_policy.
            # ``risk_bias`` belongs here because the assessment tool already
            # behaved as though it did: it raised the adjudication gate whenever
            # the review was not fully automated, and the runner then answered
            # it, deriving the overall judgment from the worst assessed domain
            # and recording it as automated. The two halves disagreed, and the
            # reviewer lost. A review that says human-in-the-loop gets the
            # adjudication it asked for; one that says automated gets none.
            checkpoints = DEFAULT_HUMAN_CHECKPOINTS
        # The protocol's answer to "who settles an uncertain risk-of-bias domain"
        # has to reach the runner, and the runner reads this list. Without this
        # the setting was decoration: the tool would raise the gate and the
        # runner would resolve it in the same breath, taking the overall
        # judgment from the worst assessed domain and recording it as
        # automated -- which is precisely the reviewer being cut out.
        adjudication = (config.get("risk_of_bias_policy") or {}).get("human_adjudication")
        if adjudication is True:
            checkpoints = frozenset(checkpoints | {"risk_bias"})
        elif adjudication is False:
            checkpoints = frozenset(checkpoints - {"risk_bias"})
        if mode == "automated" and screening.get("human_required", True) is not False:
            # ``human_required`` is the older switch and some readers still consult it;
            # keep the two in agreement so nothing downstream sees a contradiction.
            pass
        return cls(
            mode=mode,
            human_checkpoints=checkpoints,
            review_mode=str(screening.get("review_mode") or explicit.get("review_mode") or "after_screening"),
            allow_heuristic_evaluators=bool(explicit.get("allow_heuristic_evaluators")
                                            or screening.get("allow_heuristic_evaluators")),
        )

    @classmethod
    def from_state(cls, state: dict[str, Any] | None) -> "ExecutionPolicy":
        return cls.from_config((state or {}).get(StateKey.REVIEW_CONFIG) or {})

    # ------------------------------------------------------------ questions
    def requires_human(self, checkpoint: str) -> bool:
        return _ALIASES.get(checkpoint, checkpoint) in self.human_checkpoints

    def gate_requires_human(self, gate: str, target: str | None = None) -> bool:
        """Whether a raised gate must wait for a person under this policy."""
        key = f"{gate}:{target}" if gate == Gate.EVIDENCE_HUMAN_REVIEW else gate
        checkpoint = GATE_CHECKPOINT.get(key) or GATE_CHECKPOINT.get(gate)
        if checkpoint is None:
            # An unknown gate is treated as a human one: the safe failure is to
            # wait, never to resolve something nobody has classified.
            return True
        return self.requires_human(checkpoint)

    @property
    def automated(self) -> bool:
        return self.mode == "automated"

    @property
    def step_by_step(self) -> bool:
        return self.mode == "step_by_step"

    def decides_records(self, phase: str) -> str:
        """``"human"`` or ``"automated"``: who makes include/exclude calls in ``phase``."""
        checkpoint = "screening" if phase in {"screening", "records"} else "eligibility"
        return "human" if self.requires_human(checkpoint) else "automated"

    def to_dict(self) -> dict[str, Any]:
        return {"mode": self.mode,
                "human_checkpoints": [c for c in CHECKPOINTS if c in self.human_checkpoints],
                "review_mode": self.review_mode,
                "allow_heuristic_evaluators": self.allow_heuristic_evaluators}
