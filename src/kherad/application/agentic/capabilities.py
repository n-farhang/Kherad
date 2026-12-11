"""Strict schemas and server-side validation for the capabilities of one phase."""
from __future__ import annotations

import json
import re
from typing import Any

from kherad.application.agentic.scope import DOCUMENT_PHASES
from kherad.domain.services import RetrievalRoute, RouteAccess
from kherad.domain.state.keys import Phase
from kherad.infrastructure.config import config
from kherad.infrastructure.prompts import prompts

#: Each tool's description is the piece ``tool_<name>`` of the prompt its schema is built from.
PROMPTS = prompts("phase_agent")

#: The routes a phase agent may be offered: the reviewer's own file and the open-access
#: ones. A licensed publisher API is never the model's to choose (config: ``access``).
OA_ROUTES = frozenset(name.value for name in config().fulltext.names(RouteAccess.SUPPLIED, RouteAccess.OPEN))
#: The reviewer's own file: tried by the runner before the model is asked
#: (``retrieval.supplied_first``), so it is not among the model's choices.
SUPPLIED = RetrievalRoute.SUPPLIED_ARTIFACT.value


def schema(name: str, properties: dict | None = None, required: list[str] | None = None, *,
           described_in: Any = PROMPTS) -> dict[str, Any]:
    """One tool as the model is offered it; what it is told the tool does is the piece ``tool_<name>``."""
    return {"type": "function", "function": {"name": name, "description": described_in.text(f"tool_{name}"),
            "parameters": {"type": "object", "properties": properties or {},
                           "required": required or [], "additionalProperties": False}}}


def capabilities(phase: Phase, tool: Any) -> list[dict[str, Any]]:
    result = [schema("finish_unresolved", {"reason": {"type": "string", "minLength": 1, "maxLength": 800}}, ["reason"])]
    if phase == Phase.RETRIEVAL:
        names = [r.name for r in tool.routes if r.name in OA_ROUTES and r.name != SUPPLIED]
        if names:
            result.append(schema("try_retrieval_route", {"route": {"type": "string", "enum": names}}, ["route"]))
    else:
        result.append(schema("run_assessment"))
    if phase in DOCUMENT_PHASES or phase == Phase.SCREENING:
        result.append(schema("inspect_evidence", {"start": {"type": "integer", "minimum": 0, "maximum": 100000000},
                                                  "query": {"type": "string", "maxLength": 200}}))
    if phase == Phase.SEARCH:
        result.append(schema("search_diagnostics"))
    if phase == Phase.REPORTING:
        result.append(schema("draft_reporting_note",
                             {"text": {"type": "string", "minLength": 1, "maxLength": 3000},
                              "references": {"type": "array", "items": {"type": "string"},
                                             "minItems": 1, "maxItems": 10}}, ["text", "references"]))
        result.append(schema("finish_report"))
    return result


#: The phases whose tool asks evaluators for an assessment, where a failing model can be replaced.
ASSESSMENT_PHASES = (Phase.SCREENING, Phase.ELIGIBILITY, Phase.EXTRACTION, Phase.RISK_OF_BIAS)


def recovery_slots(tool: Any) -> list[str]:
    """The evaluator slots a recovery can aim at: a panel's three, or a phase's one evaluator."""
    return ["a", "b", "c"] if getattr(tool, "evaluators", None) else ["evaluator"]


def recovery_capabilities(phase: Phase, tool: Any, models: list[str]) -> list[dict[str, Any]]:
    """What the agent may do when an evaluator's model keeps failing: another model, or a reviewer.

    Only models this review already has -- its configured roles, its fallbacks,
    the deployment's own -- so a recovery never reaches a provider or a model
    the reviewer did not choose. Setting a report aside judges nothing; a
    person decides it.
    """
    if phase not in ASSESSMENT_PHASES:
        return []
    result = []
    if models:
        slots = recovery_slots(tool)
        result.append(schema("retry_with_model",
                             {"slots": {"type": "array", "items": {"type": "string", "enum": slots},
                                        "minItems": 1, "maxItems": len(slots), "uniqueItems": True},
                              "model": {"type": "string", "enum": models},
                              "reason": {"type": "string", "minLength": 1, "maxLength": 400}},
                             ["slots", "model", "reason"]))
    if hasattr(tool, "set_aside"):
        result.append(schema("set_aside_for_reviewer",
                             {"reason": {"type": "string", "minLength": 1, "maxLength": 800}}, ["reason"]))
    return result


def parse_call(message: dict[str, Any], allowed: list[dict[str, Any]]) -> tuple[str, str, dict]:
    calls = message.get("tool_calls") or []
    if len(calls) != 1:
        raise ValueError("exactly one tool call is required per persisted turn")
    call = calls[0]
    if call.get("type") != "function" or not isinstance(call.get("id"), str) or not call["id"]:
        raise ValueError("a function call with an ID is required")
    function = call.get("function") or {}
    name = function.get("name")
    if not isinstance(name, str):
        raise ValueError("tool name must be a string")
    spec = next((s["function"] for s in allowed if s["function"]["name"] == name), None)
    if spec is None:
        raise PermissionError(f"{_quoted(name)} is not a tool in this phase")
    try:
        args = json.loads(function.get("arguments") or "{}")
    except json.JSONDecodeError as exc:
        raise ValueError(f"the arguments of {name} were not valid JSON") from exc
    validate_args(args, spec["parameters"])
    return call["id"], name, args


def validate_args(args: Any, spec: dict[str, Any]) -> None:
    if not isinstance(args, dict):
        raise ValueError("the arguments must be a JSON object")
    if unknown := sorted(set(args) - set(spec["properties"])):
        raise ValueError(f"unknown arguments {', '.join(_quoted(a) for a in unknown[:5])}; "
                         f"this tool takes {', '.join(spec['properties']) or 'no arguments'}")
    if missing := [r for r in spec["required"] if r not in args]:
        raise ValueError(f"missing required arguments {', '.join(missing)}")
    for name, value in args.items():
        rule = spec["properties"][name]
        kind = rule["type"]
        if kind == "string" and (not isinstance(value, str)
                                or not rule.get("minLength", 0) <= len(value) <= rule.get("maxLength", 10000)):
            raise ValueError(f"invalid {name}: {_rule(rule)}")
        if kind == "integer" and (type(value) is not int or not rule["minimum"] <= value <= rule["maximum"]):
            raise ValueError(f"invalid {name}: {_rule(rule)}")
        if kind == "array" and (not isinstance(value, list)
                               or not rule["minItems"] <= len(value) <= rule["maxItems"]
                               or any(not isinstance(v, str) or len(v) > 100 for v in value)):
            raise ValueError(f"invalid {name}: {_rule(rule)}")
        if "enum" in rule and value not in rule["enum"]:
            raise ValueError(f"invalid {name}: {_rule(rule)}")


def _rule(rule: dict[str, Any]) -> str:
    """What a valid value looks like, in the words the model needs to send one."""
    if "enum" in rule:
        return "one of " + ", ".join(map(str, rule["enum"]))
    kind = rule["type"]
    if kind == "string":
        return f"a string of {rule.get('minLength', 0)} to {rule.get('maxLength', 10000)} characters"
    if kind == "integer":
        return f"an integer from {rule['minimum']} to {rule['maximum']}"
    return f"a list of {rule['minItems']} to {rule['maxItems']} strings of at most 100 characters"


def _quoted(name: str) -> str:
    """A model-chosen name as it may be repeated back to the model.

    The correction goes back in a user-role turn, which carries more authority
    than a tool result, so whatever the model wrote there must not be able to
    read as an instruction. Only the characters a function or argument name may
    use survive; a name that was a sentence comes back as a run of underscores.
    """
    return repr(re.sub(r"[^A-Za-z0-9_-]", "_", str(name))[:40])
