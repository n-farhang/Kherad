"""Unattended driver for the agentic review.

The orchestrator stops at every checkpoint that ``requires_human``. This driver
resolves the *process* checkpoints — protocol, search, phase completion,
extraction, risk of bias, synthesis, reporting, final — so a review advances on
its own between the decisions that are the reviewer's to make.

It never decides whether a record enters the evidence base, and never signs the
review off: ``evidence_human_review`` is the include / exclude call on one record
and ``complete_review`` is the reviewer's attestation that the finished review is
sound. The driver stops at both and hands the review back. Everything it does resolve is recorded in provenance under the
reviewer identity it was given, with a note saying it was resolved automatically,
so no automated approval can later be mistaken for a human one.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Callable

from kherad.application.policy import RISK_JUDGMENTS
from kherad.domain.derivations.summary import gate_title, status_label
from kherad.domain.risk_judgement import worst
from kherad.domain.state.keys import Gate, Phase, StateKey

if TYPE_CHECKING:
    from kherad.application.service import HumanReviewService

#: Checkpoints the driver will not decide.
#:
#: ``evidence_human_review`` is the include / exclude call on one record: the
#: reviewer is the authority on what enters the evidence base.
#:
#: ``complete_review`` is the reviewer's attestation that the review is sound and
#: finished. A runner can verify the mechanics — and the completion audit still
#: does — but signing off a systematic review is a claim about scholarship, and a
#: claim nobody made is not a claim. Leaving it open is also what keeps the
#: review's own status honest: an unattended run ends "awaiting your approval",
#: not "completed".
HUMAN_ONLY_GATES = frozenset({Gate.EVIDENCE_HUMAN_REVIEW, Gate.COMPLETE_REVIEW})
#: ``evidence_human_review`` can never be resolved by a runner in any mode: where
#: record decisions are automated the tools write them and the gate is not raised.
#: ``complete_review`` is a human checkpoint unless the execution policy says the
#: review runs fully automated, in which case the runner completes it and the
#: completion is recorded as automated — a fact the audit reports, never hides.


AUTO_NOTE = "resolved automatically by the unattended runner; not a human judgment"


@dataclass
class AutoRunResult:
    """What the driver did, and why it stopped."""

    status: str = ""
    stopped_at: str | None = None
    reason: str = ""
    resolved: list[str] = field(default_factory=list)

    @property
    def needs_human(self) -> bool:
        return self.stopped_at is not None


def overall_risk_judgment(state: dict[str, Any], report_id: str,
                          framework: str | None = None) -> tuple[str | None, dict[str, str]]:
    """Derive an overall judgment from the assessed domains, worst domain first.

    The assessor records a judgment per domain and no overall one — that is the
    adjudication a reviewer makes. Taking the most serious domain is the
    conservative reading of the evidence the assessor actually produced.
    ``framework`` names one instrument of a report assessed under several;
    without it, the entry's own (first) instrument is read.
    """
    from kherad.domain.state.document import assessments_by_framework
    entry = (state.get(Phase.RISK_OF_BIAS.collection) or {}).get(report_id) or {}
    assessment = assessments_by_framework(entry).get(framework, {}) if framework else entry
    domains = {
        str(item.get("domain")): str(item.get("judgment"))
        for item in assessment.get("items", []) or []
        if item.get("domain") and item.get("judgment") in RISK_JUDGMENTS
    }
    if not domains:
        return None, {}
    # The most serious domain, by the order every reader shares, so it never understates bias.
    return worst(domains.values()), domains


def open_gate_input(state: dict[str, Any], gate: str) -> dict[str, Any]:
    """The input of the open checkpoint, read the way the orchestrator restores it."""
    entry = next(
        (item for item in reversed(state.get(StateKey.HUMAN_REVIEW_QUEUE, []) or [])
         if item.get("status") == "open" and item.get("gate") == gate),
        None,
    )
    return (entry or {}).get("input", {}) or {}


def _resolve(service: HumanReviewService, gate: str, state: dict[str, Any]) -> str:
    """Resolve one process checkpoint. Returns the note recorded against it."""
    if gate == Gate.SEARCH_COMPLETE and not (state.get(StateKey.RECORDS) or {}):
        # Approving a search that found nothing would carry an empty evidence base
        # through every later checkpoint and end at a PRISMA flow of zeroes.
        raise RuntimeError("no records have been identified; run or import a search first")
    if gate == Gate.RISK_BIAS_HUMAN_REVIEW:
        from kherad.domain.state.document import assessments_by_framework
        report_id = str(open_gate_input(state, gate).get("target_id") or "")
        judgment, domains = overall_risk_judgment(state, report_id)
        if judgment is None:
            raise RuntimeError(f"no assessed domains for {report_id or 'the pending report'}")
        # Each instrument the report was assessed under is judged by the same
        # rule, on its own domains.
        entry = (state.get(Phase.RISK_OF_BIAS.collection) or {}).get(report_id) or {}
        by_framework = {}
        for name in assessments_by_framework(entry):
            overall, judged = overall_risk_judgment(state, report_id, name)
            by_framework[name] = {"overall_judgment": overall, "domain_judgments": judged}
        note = f"{AUTO_NOTE}; overall judgment taken from the most serious assessed domain"
        service.resolve_gate(True, note, decision=judgment,
                             payload={"domain_judgments": domains, "by_framework": by_framework}, automated=True)
        summary = ", ".join(f"{name}: {judged['overall_judgment']}" for name, judged in by_framework.items())
        return f"{note} ({summary or judgment})"
    service.resolve_gate(True, AUTO_NOTE, automated=True)
    return AUTO_NOTE


def run_unattended(service: HumanReviewService, *, max_gates: int = 200,
                   on_event: Callable[[str], None] | None = None) -> AutoRunResult:
    """Advance the review, resolving process checkpoints, until a human is needed.

    Stops when the review completes, blocks, reaches a record decision, or hits a
    checkpoint it cannot resolve without inventing a judgment.
    """
    say = on_event or (lambda message: None)
    result = AutoRunResult()
    from kherad.domain.execution import ExecutionPolicy
    policy = ExecutionPolicy.from_state(service.store.get_state(service.review_id))
    # Orchestrator.run() pauses at its step bound and hands back "running". That
    # is a pause, not an outcome: treating it as one ended every review with more
    # than max_steps actions between two gates as "review is running". Keep going
    # while it is running; stop on anything that is not.
    rounds = 0

    def controlled(state: dict[str, Any]) -> bool:
        return (state.get(StateKey.EXECUTION_CONTROL) or {}).get("state") in {"pause_requested", "stop_requested", "paused", "stopped"}

    for _ in range(max_gates):
        state = service.run()
        result.status = str(state.get("status", ""))
        while result.status == "running" and rounds < max_gates * 50 and not controlled(state):
            rounds += 1
            state = service.run()
            result.status = str(state.get("status", ""))
        if controlled(state):
            # The reviewer asked the phase to pause or stop: the loop ends here
            # and the service records which. Not an outcome of the review.
            result.stopped_at = "execution_control"
            result.reason = f"the phase was {(state.get('execution_control') or {}).get('state', '').replace('_', ' ')} by the reviewer"
            say(f"stopped: {result.reason}")
            return result
        if not result.status.startswith("awaiting_human"):
            result.reason = f"the review is {status_label(result.status).lower()}"
            say(f"stopped: {result.reason}")
            return result
        gate = str(state.get(StateKey.PENDING_GATE) or "")
        target = str(open_gate_input(state, gate).get("target") or "") if gate else ""
        # Whether this checkpoint waits for a person is the review's policy, not a
        # rule of the runner. An evidence decision is the one thing a runner can
        # never resolve by approval — where the policy makes those automated the
        # tools never raise the gate — so meeting one here always stops.
        if gate == Gate.EVIDENCE_HUMAN_REVIEW or (gate and policy.gate_requires_human(gate, target or None)):
            result.stopped_at = gate
            result.reason = ("the review is ready and needs your final approval"
                             if gate == Gate.COMPLETE_REVIEW
                             else "a record needs an include / exclude decision"
                             if gate == Gate.EVIDENCE_HUMAN_REVIEW
                             else f"\"{gate_title(gate)}\" is an approval point for a reviewer in this review")
            say(f"stopped: {result.reason}")
            return result
        if not gate:
            result.stopped_at, result.reason = "unknown", "the review is waiting for a reviewer but names no approval point"
            say(f"stopped: {result.reason}")
            return result
        try:
            note = _resolve(service, gate, state)
        except Exception as exc:  # a checkpoint the driver must not guess at
            result.stopped_at = gate
            result.reason = f"\"{gate_title(gate)}\" needs a reviewer: {exc}"
            say(f"stopped: {result.reason}")
            return result
        result.resolved.append(gate)
        say(f"resolved \"{gate_title(gate)}\" — {note}")
    result.stopped_at = "max_gates"
    result.reason = f"stopped after resolving {max_gates} approval points without reaching an end state"
    say(f"stopped: {result.reason}")
    return result
