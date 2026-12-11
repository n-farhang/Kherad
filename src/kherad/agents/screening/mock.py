from __future__ import annotations

from typing import Any

from kherad.agents.screening.models import ScreeningDecision


def conservative_mock_evaluator(record: dict[str, Any], state: dict[str, Any]) -> ScreeningDecision:
    title = record.get("title", "")
    abstract = record.get("abstract")
    key = record["record_key"]
    if not abstract:
        return ScreeningDecision(key, "uncertain", ["population", "outcome"], None, "abstract is missing", "insufficient evidence", "screening_agent", "mock-v1")
    if "animal" in f"{title} {abstract}".lower():
        return ScreeningDecision(key, "exclude", ["population"], "animal model", "population is not human", "low", "screening_agent", "mock-v1")
    return ScreeningDecision(key, "include", ["population", "outcome"], abstract[:120], "abstract describes the target population and outcome", "low", "screening_agent", "mock-v1")
