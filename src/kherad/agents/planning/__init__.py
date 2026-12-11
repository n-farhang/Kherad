"""Choosing what the review does next.

Two planners and what they are allowed to see.

``baseline`` is a fixed methodological sequence: PRISMA phases happen in
order, so the top-level planner is a state machine over persisted phase
flags rather than a free-form planner. ``llm_planner`` is the supervisory
model at the planning seam, which may reorder or escalate within what the
sequence allows. ``digest`` is the bounded projection of state either of
them is given -- a planner that could see everything could be steered by
anything in the review.
"""
from kherad.agents.planning.baseline import ProductionReviewAgent
from kherad.agents.planning.digest import LENS_TOOLS, DigestLimits, ReviewLens, render_digest, state_digest
from kherad.agents.planning.llm_planner import (
    LLMReviewPlanner,
    PlannerVerdict,
    planner_settings_from_env,
    validate_verdict,
)

__all__ = ["LENS_TOOLS", "DigestLimits", "LLMReviewPlanner", "PlannerVerdict", "ProductionReviewAgent",
           "ReviewLens", "planner_settings_from_env", "render_digest", "state_digest", "validate_verdict"]
