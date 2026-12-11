"""Completion: the sign-off, and what it is waiting on."""
from __future__ import annotations

from typing import Any

from kherad.domain.derivations.context import StageContext, stage
from kherad.domain.state.keys import StateKey


def build(context: StageContext) -> dict[str, Any]:
    if context.status == "completed":
        completion_status = "completed"
    elif "completion" in context.pending_stages:
        completion_status = "awaiting_human"
    else:
        completion_status = "pending"
    return stage("completion", "Final approval", completion_status, metrics={
        StateKey.FINAL_APPROVAL: bool(context.state.get(StateKey.FINAL_APPROVAL)),
    })
