"""Opt-in composition of bounded phase agents around existing tools."""
from __future__ import annotations

from dataclasses import replace
from typing import Any

from kherad.application.agentic.runner import PROMPT_VERSION, PhaseAgentTool
from kherad.application.agentic.scope import TOOL_PHASES
from kherad.application.agentic.settings import AgentLimits
from kherad.infrastructure.config import settings as runtime_settings
from kherad.infrastructure.tool_chat import ToolCallingClient


def enable_phase_agents(orchestrator: Any, llm: Any, model_options: dict[Any, list[str]] | None = None) -> Any:
    """Wrap the phase tools in agent controllers; return the controller's settings, or ``None`` when off.

    The settings returned are the ones the controller is actually called with,
    for the run's recorded environment: its temperature and output limit are
    not the deployment's. ``model_options`` holds, per phase, the models a
    failing evaluator slot of that phase may be moved to.
    """
    chosen = runtime_settings().agentic
    if not chosen.enabled:
        return None
    if llm is None:
        raise ValueError("KHERAD_AGENTIC=1 requires an LLM deployment")
    settings = replace(llm, temperature=chosen.temperature,
                       max_retries=0, max_output_tokens=min(llm.max_output_tokens, 4000))
    limits = AgentLimits.from_env()
    from kherad.infrastructure.providers import settings_for

    def rebuild(ref: str, old: Any) -> Any:
        # The slot's own persona and temperature, on the other model.
        return settings_for(ref, llm, persona=getattr(old, "persona", "eligibility"),
                            temperature=getattr(old, "temperature", None))
    for name in TOOL_PHASES:
        if name in orchestrator.tools:
            # The search agent probes candidate queries through the same adapters the search runs on.
            adapters = getattr(orchestrator.tools.get("scholarly_search"), "adapters", None) \
                if name == "search_strategy" else None
            orchestrator.tools[name] = PhaseAgentTool(
                orchestrator.tools[name], orchestrator.planner, ToolCallingClient(settings), limits,
                adapters=adapters, model_options=(model_options or {}).get(TOOL_PHASES[name]),
                settings_for=rebuild)
    orchestrator.prompt_version += "+" + PROMPT_VERSION
    return settings
