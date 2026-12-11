"""The ledger of one review: every fact its report may state, read from the state document.

The rules for what a fact is are the domain's (`domain/report_facts`); this is
the reading. It is what a writer is given, and what its sentences are checked
against: the same facts the results narrative prints.
"""
from __future__ import annotations

from typing import Any

from kherad.agents.reporting.narrative import Studies, judged
from kherad.domain.report_facts import (
    Ledger,
    bias_facts,
    characteristics_facts,
    group_facts,
    selection_facts,
    study_facts,
)
from kherad.domain.state.keys import StateKey


def review_ledger(state: dict[str, Any], counts: dict[str, Any] | None = None,
                  prisma: dict[str, Any] | None = None) -> Ledger:
    """Study selection, study characteristics, risk of bias and each synthesis group, as facts.

    A synthesis group with no number -- a study that contributes narratively --
    states none.
    """
    studies = Studies(state)
    ledger = Ledger(selection_facts(counts or state.get(StateKey.PRISMA) or {},
                                    (prisma or {}).get("full_text_exclusion_reasons")))
    read = {s: studies.read(s) for s in sorted(studies.reports, key=lambda s: (studies.year(s) or "9999", s))}
    ledger.extend(characteristics_facts(read))
    for study, characteristics in read.items():
        ledger.extend(study_facts(study, characteristics))
    ledger.extend(bias_facts(judged(state, studies)))
    synthesis = state.get("synthesis") if isinstance(state.get("synthesis"), dict) else {}
    for group in (synthesis or {}).get("groups") or []:
        if isinstance(group, dict) and (group.get("analysis") or {}).get("status") != "narrative":
            ledger.extend(group_facts(group, studies.study_of))
    return ledger
