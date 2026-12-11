"""How long each agent phase has taken, and roughly how long it has left.

Read from the ledger's timestamps alone. The orchestrator runs one action at a
time, so an automated event's duration is the time since the event before it:
that is when the action started. Three things are not work and are left out:

* time after a person's event or an opened checkpoint -- that is a reviewer
  thinking, or nobody at all, and the next action starts when they return;
* a gap longer than ``IDLE_GAP`` -- the workspace was stopped, or waiting;
* anything before the phase's last reset, which withdrew that work -- or the
  last reset of an earlier phase that cascaded to it.

A phase works through items -- records, reports -- and an item can take several
events (one per full-text chunk, a retry). Consecutive events on one item are
one *visit*, and the estimate is the median visit over the recent ones times
the items still pending. The median, because one stubborn paper should not
move the forecast for all the rest. Full-text work retrieves every report and
then assesses and extracts each; every event is charged to the phase its
action belongs to, so the three forecasts do not double-count.

An estimate is a forecast from the review's own pace, never a promise, and it
is withheld until ``MIN_VISITS`` items have been timed.
"""
from __future__ import annotations

from datetime import datetime
from statistics import median
from typing import Any

from kherad.domain.execution import downstream_of

#: The item-wise agent phases, and the actions whose time is charged to each.
PHASE_ACTIONS: dict[str, frozenset[str]] = {
    "ai_screening": frozenset({"screen_title_abstract"}),
    "retrieval": frozenset({"retrieve_full_text", "read_document_details"}),
    "ai_eligibility": frozenset({"assess_fulltext_eligibility"}),
    "extraction": frozenset({"extract_evidence"}),
    "risk_bias": frozenset({"assess_risk_of_bias"}),
}
_PHASE_OF = {action: phase for phase, actions in PHASE_ACTIONS.items() for action in actions}

#: Longer than this between two automated events is not one action's work.
IDLE_GAP = 30 * 60
#: Items timed before a forecast is given, and how many recent ones it uses.
MIN_VISITS = 3
RECENT_VISITS = 15
#: Events after which the next action waits for a person, not for work.
_WAITING = frozenset({"human_review_requested"})


def _seconds(timestamp: Any) -> float | None:
    try:
        return datetime.fromisoformat(str(timestamp)).timestamp()
    except (TypeError, ValueError):
        return None


def _durations(timeline: list[dict[str, Any]]) -> list[tuple[dict[str, Any], float | None]]:
    """Each event with the work it took, or None where the time before it was not work."""
    out: list[tuple[dict[str, Any], float | None]] = []
    previous: dict[str, Any] | None = None
    for event in timeline:
        duration = None
        now, then = _seconds(event.get("timestamp")), _seconds((previous or {}).get("timestamp"))
        if (previous is not None and now is not None and then is not None
                and previous.get("agent") != "human" and previous.get("action") not in _WAITING
                and 0 <= now - then <= IDLE_GAP):
            duration = now - then
        out.append((event, duration))
        previous = event
    return out


def _visits(timeline: list[dict[str, Any]]) -> dict[str, list[list[Any]]]:
    """Per phase, the visits since its last reset: ``[record_key, seconds, last_timestamp]``."""
    visits: dict[str, list[list[Any]]] = {phase: [] for phase in PHASE_ACTIONS}
    for event, duration in _durations(timeline):
        if event.get("action") == "phase_reset":
            reset = str(event.get("phase") or "")
            for phase in [reset] + (downstream_of(reset) if event.get("cascades") else []):
                if phase in visits:
                    visits[phase] = []
            continue
        phase = _PHASE_OF.get(str(event.get("action")))
        if phase is None or event.get("agent") == "human":
            continue
        key = event.get("record_key")
        current = visits[phase][-1] if visits[phase] else None
        if current is None or current[0] != key:
            current = [key, 0.0, None]
            visits[phase].append(current)
        current[1] += duration or 0.0
        current[2] = event.get("timestamp")
    return visits


def phase_timing(timeline: list[dict[str, Any]], pending: dict[str, int | None]) -> dict[str, dict[str, Any]]:
    """Time spent on each agent phase since its last reset, and a forecast of what is left.

    ``timeline`` is the ledger oldest first (``ReviewStateStore.timeline``);
    ``pending`` is each phase's items still to do, from the control panel.
    ``remaining_s`` is None when there is nothing yet to forecast from.
    """
    out: dict[str, dict[str, Any]] = {}
    for phase, visits in _visits(timeline).items():
        timed = [v[1] for v in visits if v[1] > 0]
        left = pending.get(phase)
        per_item = median(timed[-RECENT_VISITS:]) if len(timed) >= MIN_VISITS else None
        remaining = (0.0 if left == 0 else per_item * left if per_item is not None and left else None)
        out[phase] = {"spent_s": round(sum(v[1] for v in visits)),
                      "remaining_s": None if remaining is None else round(remaining),
                      "per_item_s": None if per_item is None else round(per_item, 1),
                      "items_timed": len(timed),
                      "needed": max(0, MIN_VISITS - len(timed)),
                      "last_at": visits[-1][2] if visits else None}
    return out


def review_timing(phases: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """The phases together: all the work so far, and what the forecast phases still need."""
    forecasts = [t["remaining_s"] for t in phases.values() if t.get("remaining_s")]
    return {"spent_s": sum(t.get("spent_s") or 0 for t in phases.values()),
            "remaining_s": sum(forecasts) if forecasts else None}
