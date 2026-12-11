"""Evidence capabilities come from the scheduled action, never model arguments."""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any

from kherad.domain.contracts import Action
from kherad.domain.state.keys import Phase, StateKey
from kherad.infrastructure.documents import read_document, read_for_extraction
from kherad.infrastructure.prompts import prompts

PROMPTS = prompts("phase_agent")

TOOL_PHASES = {
    "title_abstract_screening": Phase.SCREENING,
    "fulltext_retriever": Phase.RETRIEVAL,
    Phase.ELIGIBILITY.collection: Phase.ELIGIBILITY,
    "structured_extraction": Phase.EXTRACTION,
    "risk_of_bias_assessment": Phase.RISK_OF_BIAS,
    "search_strategy": Phase.SEARCH,
    "prisma_reporting": Phase.REPORTING,
}
DOCUMENT_PHASES = {Phase.ELIGIBILITY, Phase.EXTRACTION, Phase.RISK_OF_BIAS}


def canonical(action: Action) -> dict[str, Any]:
    return {"name": action.name, "tool": action.tool,
            "input": {k: v for k, v in action.input.items() if k != "planner"}}


def authorize(state: dict[str, Any], action: Action, planner: Any) -> Action:
    expected = planner.choose_action(state)
    if (expected is None or expected.requires_human or action.requires_human
            or canonical(expected) != canonical(action)):
        raise PermissionError("action is not the task currently authorized by the review workflow")
    control = state.get(StateKey.EXECUTION_CONTROL) or {}
    if control.get("state") in {"paused", "stopped", "pause_requested", "stop_requested"}:
        raise PermissionError("review execution is paused or stopped")
    return expected


def record_id(action: Action) -> str:
    return str(action.input.get("report_id") or action.input.get("record_key") or "review")


def artifact(state: dict[str, Any], action: Action) -> Path | None:
    entry = (state.get(Phase.RETRIEVAL.collection) or {}).get(record_id(action)) or {}
    path = entry.get("artifact_path")
    return Path(path) if path else None


def session_key(state: dict[str, Any], action: Action) -> str:
    """Invalidate unfinished work when inputs, decisions, files or configuration change."""
    target = record_id(action)
    path = artifact(state, action) if TOOL_PHASES[action.tool] in DOCUMENT_PHASES else None
    stamp = None
    if path and path.is_file():
        stat = path.stat()
        stamp = [str(path), stat.st_size, stat.st_mtime_ns]
    basis = {"action": canonical(action), "version": state.get(StateKey.WORKFLOW_VERSION),
             "config": state.get(StateKey.REVIEW_CONFIG), "file": stamp,
             "criteria": [state.get("inclusion_criteria"), state.get("exclusion_criteria")],
             "entries": {p.stage: (state.get(p.collection) or {}).get(target)
                         for p in (Phase.SCREENING, Phase.ELIGIBILITY, Phase.EXTRACTION, Phase.RISK_OF_BIAS)},
             "record": (state.get(StateKey.RECORDS) or {}).get(target)}
    if TOOL_PHASES[action.tool] in {Phase.SEARCH, Phase.REPORTING}:
        keys = [p.collection for p in Phase if p.collection] + [
            StateKey.SEARCH_HISTORY, StateKey.SEARCHED_SOURCES, StateKey.SYNTHESIS,
            StateKey.PRISMA, StateKey.REPORT_STUDY_LINKS]
        basis["review_inputs"] = {key: state.get(key) for key in keys}
    return hashlib.sha256(json.dumps(basis, sort_keys=True, default=str).encode()).hexdigest()


def brief(state: dict[str, Any], action: Action) -> dict[str, Any]:
    phase = TOOL_PHASES[action.tool]
    record = (state.get(StateKey.RECORDS) or {}).get(record_id(action)) or action.input.get("record") or {}
    return {"phase": phase.stage, "task": action.name, "record_id": record_id(action),
            "record": {k: record[k] for k in ("title", "abstract", "doi", "pmid", "year") if k in record},
            "inclusion_criteria": state.get("inclusion_criteria", []),
            "exclusion_criteria": state.get("exclusion_criteria", []),
            "schema": action.input.get("schema"), "framework": action.input.get("configured_framework") or action.input.get("framework"),
            "evidence_scope": PROMPTS.text("evidence_scope_screening") if phase == Phase.SCREENING else phase.label}


def evidence(state: dict[str, Any], action: Action, *, start: int = 0, query: str = "") -> dict[str, Any]:
    phase = TOOL_PHASES[action.tool]
    if phase == Phase.SCREENING:
        item = brief(state, action)["record"]
        text = str(item.get("title", "")) + "\n" + str(item.get("abstract", ""))
    elif phase in DOCUMENT_PHASES:
        path = artifact(state, action)
        if not path or not path.is_file():
            return {"error": "no readable artifact is available for this record"}
        text = read_for_extraction(path) if phase == Phase.EXTRACTION else read_document(path)
    else:
        raise PermissionError("document inspection is unavailable in this phase")
    extra: dict[str, Any] = {}
    if phase == Phase.SCREENING:
        # The title and abstract are short and are all screening may use, so the
        # whole of them comes back whatever was asked: a search that matched
        # nothing left the agent rephrasing its query until the budget ran out.
        start, extra["note"] = 0, PROMPTS.text("screening_evidence_note")
    elif query:
        match = locate(text, query, start)
        if match is None:
            return {"found": False, "query": query, "start": start,
                    "hint": PROMPTS.text("no_match_hint")}
        start, extra["matched_terms"] = max(start, match[0] - 300), match[1]
    end = min(len(text), start + 6000)
    return {"start": start, "end": end, "total_chars": len(text), "text": text[start:end],
            "source": record_id(action), "phase": phase.stage,
            "document_sha256": hashlib.sha256(text.encode()).hexdigest(), **extra}


def locate(text: str, query: str, start: int) -> tuple[int, list[str]] | None:
    """The first place after ``start`` the phrase, or failing that any of its words, occurs."""
    lower = text.lower()
    phrase = lower.find(query.lower().strip(), start)
    if phrase >= 0:
        return phrase, [query.strip()]
    hits = {term: lower.find(term, start) for term in dict.fromkeys(re.findall(r"\w{3,}", query.lower()))}
    found = {term: at for term, at in hits.items() if at >= 0}
    return (min(found.values()), sorted(found)) if found else None
