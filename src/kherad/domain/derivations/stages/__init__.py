"""One builder per stage of the workflow, and the order they run in.

Each takes a :class:`~kherad.domain.derivations.context.StageContext` and returns
one stage dictionary. Extracted from ``derive_workflow`` one at a time, with
the golden fixtures asserting after each that the answer did not change.

:data:`STAGES` is the order the UI's rail shows and the order they are built
in -- one ordering, not two. :func:`build_all` checks that every stage has a
builder and that each builder returns the stage it was asked for, so a
renamed key cannot leave the rail showing a stage nobody built.
"""
from __future__ import annotations

from typing import Any, Callable

from kherad.domain.derivations.context import StageContext
from kherad.domain.derivations.stages import (
    completion,
    deduplication,
    eligibility,
    extraction,
    planning,
    reporting,
    retrieval,
    risk_of_bias,
    screening,
    search,
    synthesis,
)

#: (key, label) in the order a review goes through them.
STAGES: tuple[tuple[str, str], ...] = (
    ("planning", "Protocol & criteria"),
    ("search", "Search"),
    ("deduplication", "Deduplication"),
    ("screening", "Title/abstract screening"),
    ("retrieval", "Full-text retrieval"),
    ("eligibility", "Full-text eligibility"),
    ("extraction", "Data extraction"),
    ("risk_of_bias", "Risk of bias"),
    ("synthesis", "Synthesis"),
    ("reporting", "PRISMA report"),
    ("completion", "Final approval"),
)

BUILDERS: dict[str, Callable[[StageContext], dict[str, Any]]] = {
    "planning": planning.build,
    "search": search.build,
    "deduplication": deduplication.build,
    "screening": screening.build,
    "retrieval": retrieval.build,
    "eligibility": eligibility.build,
    "extraction": extraction.build,
    "risk_of_bias": risk_of_bias.build,
    "synthesis": synthesis.build,
    "reporting": reporting.build,
    "completion": completion.build,
}


def build_all(context: StageContext) -> list[dict[str, Any]]:
    """Every stage, in rail order.

    The key check is not ceremony: the builders were extracted one at a time
    from a function that appended them by hand, and the rail is rendered from
    whatever comes back. A builder returning the wrong key would show the
    reviewer a stage in the wrong place rather than fail.
    """
    stages: list[dict[str, Any]] = []
    for key, _label in STAGES:
        built = BUILDERS[key](context)
        if built["key"] != key:
            raise RuntimeError(f"the {key} builder returned a {built['key']} stage")
        stages.append(built)
    return stages
