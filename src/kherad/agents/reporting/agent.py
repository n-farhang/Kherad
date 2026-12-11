"""The agent that decides when the PRISMA report can be written.

It asks whether the flow reconciles; the tool builds the document. Where the
review has agents write its narrative, it then asks for each writable paragraph
that has not been written from the facts it has now, one at a time, before the
report goes to a person."""
from __future__ import annotations

from typing import Any

from kherad.agents.reporting.narrative import report_paragraphs
from kherad.agents.reporting.paragraphs import standing
from kherad.domain.contracts import Action
from kherad.domain.state.keys import Gate, StateKey


class ReportingAgent:
    name = "prisma_reporting_agent"

    def __init__(self, write_narrative: bool = False) -> None:
        self.write_narrative = write_narrative

    def choose_action(self, state: dict[str, Any]) -> Action | None:
        if state.get("status") in {"completed", "blocked"} or str(state.get("status", "")).startswith("awaiting_human"):
            return None
        if not state.get(StateKey.PRISMA_REPORT):   # absent, or cleared by a reset or reopen
            return Action("generate_prisma_report", "prisma_reporting", {})
        if self.write_narrative:
            written = standing(state.get(StateKey.REPORT_NARRATIVE))
            for paragraph in report_paragraphs(state):
                # Written once per set of facts, whoever's text stands: a paragraph left
                # as the code's is not asked for again until its facts change or the phase is reset.
                if (written.get(paragraph.key) or {}).get("fingerprint") != paragraph.fingerprint:
                    return Action("write_report_paragraph", "report_writing", {"paragraph": paragraph.key})
        return Action(Gate.REPORT_COMPLETE, requires_human=True, input={"gate": "report_approval"})
