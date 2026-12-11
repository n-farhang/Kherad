"""Where the review is, and what is happening to it right now.

Two different questions, answered from the same stages and easy to confuse.
*Working* is where an agent is executing; nothing is working while a
checkpoint waits on a person. *Active* is where the review has got to, which
must include the stage a reviewer is being asked about -- it used to be null
whenever a human decision was pending, which is most of a review's life.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from kherad.domain.derivations.stages import STAGES


@dataclass(frozen=True)
class Activity:
    last_event: dict[str, Any] | None
    last_agent_event: dict[str, Any] | None
    #: Where an agent is executing, if one is.
    working_stage: str | None
    #: Where the review has got to, waiting reviewers included.
    active_stage: str | None
    #: One sentence for the reviewer.
    sentence: str


def current_activity(summaries: list[dict[str, Any]], stages: list[dict[str, Any]],
                     status: str, last_error: str | None) -> Activity:
    last_agent_event = next((s for s in reversed(summaries) if s["kind"] in {"agent", "failure", "checkpoint"}), None)
    last_event = summaries[-1] if summaries else None
    # Where an agent is working right now, which is what the activity sentence
    # describes.  Nothing is "working" while a checkpoint waits on a human.
    working_stage = next((s["key"] for s in stages if s["status"] in {"active", "retrying"}), None)
    # Where the review *is*: the first stage that has not been put to bed. This
    # is what marks the current step in the pipeline, so it has to include the
    # stage a reviewer is being asked about — previously it was null whenever a
    # human decision was pending, which is most of a review's life.
    active_stage = next(
        (s["key"] for s in stages
         if s["status"] in {"active", "retrying", "awaiting_human", "needs_verification", "blocked", "failed"}),
        None,
    ) or next(
        (s["key"] for s in stages if s["status"] not in {"completed", "completed_with_warnings"}), None
    )
    if status.startswith("awaiting_human"):
        sentence = "Agents are paused: a human decision is required before the review can continue."
    elif status == "blocked":
        sentence = f"The review is on hold: {last_error or 'a reviewer rejected an approval point or a step failed permanently'}."
    elif status == "completed":
        sentence = "Review is complete and approved."
    elif working_stage:
        sentence = f"Agents are working on {dict(STAGES)[working_stage].lower()}."
    else:
        sentence = "Idle. Press Run to continue from where it stopped."
    return Activity(last_event=last_event, last_agent_event=last_agent_event,
                    working_stage=working_stage, active_stage=active_stage, sentence=sentence)
