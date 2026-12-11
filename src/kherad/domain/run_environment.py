"""Whether a run's environment is new, and what a report says about the ones a review used.

Pure rules over the state document and the ledger. The environment itself is
read by ``infrastructure/environment.py``; here it is only data.
"""
from __future__ import annotations

import hashlib
import json
from typing import Any

from kherad.domain.model_slots import LOCAL
from kherad.domain.state.keys import StateKey

#: The ledger action that records an environment. Its state update is the
#: environment, so the ledger alone reconstructs which build ran when.
RECORDED = "run_environment_recorded"


def fingerprint(environment: dict[str, Any]) -> str:
    return hashlib.sha256(json.dumps(environment, sort_keys=True, default=str).encode("utf-8")).hexdigest()[:16]


def environment_update(state: dict[str, Any], environment: dict[str, Any] | None) -> dict[str, Any] | None:
    """The state update that records ``environment``, or ``None`` when it is already the current one.

    A closed review is left alone: nothing more runs in it, and an event written
    after completion would read as though something had.
    """
    if not environment or state.get(StateKey.STATUS) == "completed":
        return None
    current = state.get(StateKey.RUN_ENVIRONMENT) or {}
    stamp = fingerprint(environment)
    if current.get("fingerprint") == stamp:
        return None
    return {StateKey.RUN_ENVIRONMENT: {"fingerprint": stamp, "environment": environment}}


def _automated(event: dict[str, Any]) -> bool:
    """A step automation took: the rule the report's automation table counts by."""
    return bool(event.get("tool")) and event.get("agent") != "human"


def environments_used(events: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Each environment an automated step ran under, in ledger order, with how many steps it ran.

    Read from the ledger rather than the state, which holds only the latest: a
    review whose screening ran on one build and whose extraction ran on another
    has to be able to say so. An environment recorded with no step after it --
    as a review waiting on a person once recorded one on every restart -- ran
    nothing, and is not one the review used.
    """
    used: list[dict[str, Any]] = []
    current: dict[str, Any] | None = None
    for event in events:
        if event.get("action") == RECORDED:
            # A ledger row carries its output as JSON text; a decoded event, as a dict.
            output = event.get("output_json", event.get("output")) or {}
            if isinstance(output, str):
                output = json.loads(output or "{}")
            recorded = (output.get("state_update") or {}).get(StateKey.RUN_ENVIRONMENT) or {}
            if recorded.get("environment"):
                current = {"from": event.get("timestamp"), "fingerprint": recorded.get("fingerprint"),
                           "environment": _current_names(recorded["environment"]), "automated_steps": 0}
        elif current is not None and _automated(event):
            if not current["automated_steps"]:
                used.append(current)
            current["automated_steps"] += 1
    return used


#: What the code version was called in environments recorded before the
#: project was renamed. The ledger is not rewritten, so it is read here.
_FORMER_VERSION_KEY = "agentslr_version"


def _current_names(environment: dict[str, Any]) -> dict[str, Any]:
    code = environment.get("code")
    if not isinstance(code, dict) or _FORMER_VERSION_KEY not in code:
        return environment
    renamed = {("kherad_version" if key == _FORMER_VERSION_KEY else key): value for key, value in code.items()}
    return {**environment, "code": renamed}


def _unpinned(model: dict[str, Any]) -> bool:
    """A local model named by a tag that can point at different weights tomorrow, with no digest to pin it."""
    ref = str(model.get("ref") or "")
    return model.get("provider", LOCAL) == LOCAL and not model.get("digest") \
        and (":" not in ref or ref.endswith(":latest"))


def disclosure_gaps(events: list[dict[str, Any]]) -> list[str]:
    """What the report cannot yet say about the environments behind its automated steps.

    Decided by ledger order, not by timestamps: the ledger's timestamps have a
    resolution of one second, and a step in the same second as the first
    recorded environment would read as having run under it.
    """
    automated = [i for i, event in enumerate(events) if _automated(event)]
    if not automated:
        return []
    used = environments_used(events)
    if not used:
        return ["software and models used: the code and model settings behind the automated steps were not recorded "
                "(the review ran before they were recorded); state the build and models in the methods"]
    first = next(i for i, event in enumerate(events) if event.get("action") == RECORDED)
    gaps = []
    before = sum(1 for i in automated if i < first)
    if before:
        gaps.append(f"software and models used: {before} automated step(s) ran before these were recorded; "
                    "state the build and models they used in the methods")
    if len(used) > 1:
        gaps.append(f"software and models used: automated steps ran under {len(used)} different setups; report which "
                    "phases ran under which")
    codes = [entry["environment"].get("code") or {} for entry in used]
    if any(not code.get("git_commit") for code in codes):
        gaps.append("software and models used: at least one run's code is not identified by a commit (an installed "
                    "package, or a copy outside its repository); state the exact build in the methods")
    if any(code.get("git_dirty") for code in codes):
        gaps.append("software and models used: at least one run used code with uncommitted changes, so its commit "
                    "does not identify the code that ran")
    unpinned = sorted({str(m.get("ref")) for entry in used for m in entry["environment"].get("models") or []
                       if _unpinned(m)})
    if unpinned:
        gaps.append(f"software and models used: {', '.join(unpinned)} is named by a tag that can change which weights "
                    "it means and the model server gave no model version ID; record each model's version ID in the methods")
    return gaps
