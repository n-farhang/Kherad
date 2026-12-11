"""A review's extraction asked one analysis group at a time.

The relational extractor reads a report once and names each outcome as the report
does; the synthesis then decides which of them a declared outcome is. This asks
the targeted question (``targeted.py``) once per group the protocol declares --
an outcome with its data type, under a comparison (``domain.declared_outcomes.
asked_groups``) -- and keeps the answers together as one relational extraction.
Each answer's outcome carries the group it was asked for, so the synthesis places
it there without reading its name again. A group the report does not give is an
empty answer, listed under ``groups_asked``, and not a conflict: most reports give
few of a review's groups.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from typing import Any

from kherad.agents.extraction.targeted import LLMTargetedExtractor
from kherad.agents.extraction.tool import ExtractionResult
from kherad.infrastructure.config import settings as runtime_settings
from kherad.infrastructure.llm import LLMSettings, OpenAICompatibleClient

#: The longest comparison line asked, its meaning included (as the per-pair benchmark asked it).
COMPARISON_MAX = 600
#: The targeted extractor's note on an empty answer, which here is a finding and not a conflict.
NOT_GIVEN = "the report gives no result for the group asked"
#: The keys of a relational extraction that describe the study, not one result: kept from the first answer giving them.
STUDY_KEYS = ("design", "setting", "country", "data_source", "participants")


def question(group: dict[str, str]) -> dict[str, str]:
    """One group as the targeted extractor is asked it: the comparison's meaning travels with its name."""
    comparison, meaning = group["comparison"], group.get("comparison_meaning") or ""
    return {"outcome": group["outcome"], "meaning": group.get("meaning") or "", "subgroup": group.get("subgroup") or "",
            "comparison": f"{comparison}. {meaning}"[:COMPARISON_MAX] if meaning else comparison, "kind": group["kind"]}


def merged(answers: list[tuple[dict[str, str], ExtractionResult]]) -> tuple[dict[str, Any], list[str]]:
    """The answers as one relational extraction, each answer's ids prefixed by its group's place."""
    structured: dict[str, Any] = {"arms": [], "outcomes": [], "results": [], "groups_asked": []}
    conflicts: list[str] = []
    for place, (group, result) in enumerate(answers, 1):
        answer = result.structured or {}
        prefix = f"g{place}-"
        for key in STUDY_KEYS:
            if answer.get(key) is not None and key not in structured:
                structured[key] = answer[key]
        structured["arms"] += [{**arm, "arm_id": prefix + str(arm.get("arm_id"))}
                               for arm in answer.get("arms") or [] if isinstance(arm, dict)]
        structured["outcomes"] += [{**outcome, "outcome_id": prefix + str(outcome.get("outcome_id")),
                                    "asked_outcome": group["outcome"], "asked_comparison": group["comparison"]}
                                   for outcome in answer.get("outcomes") or [] if isinstance(outcome, dict)]
        structured["results"] += [{**row, "outcome_id": prefix + str(row.get("outcome_id")),
                                   **({"arm_id": prefix + str(row["arm_id"])} if row.get("arm_id") is not None else {})}
                                  for row in answer.get("results") or [] if isinstance(row, dict)]
        if answer.get("requoted"):
            structured.setdefault("requoted", []).extend(f"group {place}: {item}" for item in answer["requoted"])
        structured["groups_asked"].append({"outcome": group["outcome"], "comparison": group["comparison"],
                                           "kind": group["kind"], "results": len(answer.get("results") or [])})
        conflicts += [f"{group['outcome']} / {group['comparison']}: {note}" for note in result.conflicts if note != NOT_GIVEN]
    return structured, conflicts


class LLMGroupExtractor:
    """Callable as an extractor, with ``targets``: the groups to ask, as ``asked_groups`` gives them."""

    def __init__(self, settings: LLMSettings, client: OpenAICompatibleClient | None = None) -> None:
        self.one = LLMTargetedExtractor(settings, client)
        self.settings = self.one.settings
        self.identity = self.one.identity
        self.model_version = self.one.model_version

    def __call__(self, document: str, schema: list[str], report_id: str, digest: str, *,
                 targets: list[dict[str, str]] | None = None, **_: Any) -> ExtractionResult:
        if not targets:
            raise ValueError("a targeted extraction was given no analysis group to ask")

        def ask(group: dict[str, str]) -> ExtractionResult:
            return self.one(document, schema, report_id, digest, target=question(group))

        with ThreadPoolExecutor(max_workers=runtime_settings().panel.parallel_groups,
                                thread_name_prefix="group") as pool:
            answers = list(zip(targets, pool.map(ask, targets)))
        structured, conflicts = merged(answers)
        return ExtractionResult(report_id, [], digest, conflicts, model_version=self.model_version,
                                structured=structured)
