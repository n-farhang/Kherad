"""Builders for the state updates a tool emits.

A tool does not write to the store. It returns an ``Observation`` whose
result carries a ``state_update``, and :func:`~kherad.domain.state.merge_state_update`
folds that into the document inside the write lock. The shape of that update
is therefore a contract, and until now every tool spelled it out by hand:

    {Phase.SCREENING.collection: {record_key: payload},
     StateKey.NEXT_RECORD_INDEX: ...}

which is three facts -- which phase, which record, what merges one level deep
-- stated in punctuation. These builders say them instead.

Nothing here changes what is written. Every builder produces exactly the
dictionary the call site produced before, and ``tests/domain/test_state_updates.py``
asserts that byte for byte against the literal forms.
"""
from __future__ import annotations

from typing import Any, Mapping

from kherad.domain.state import merge_state_update
from kherad.domain.state.keys import Phase, StateKey

#: What a tool returns under ``state_update``. A plain dictionary, because
#: that is what goes through the ledger as JSON.
StateUpdate = dict[str, Any]


def record_entry(phase: Phase, record_id: str, payload: Mapping[str, Any]) -> StateUpdate:
    """One record's entry in one phase.

    The nesting is what makes a per-record write cheap: ``merge_state_update``
    merges one level deep, so a tool sends the record it just decided rather
    than re-serialising every previous decision into its event.
    """
    if not phase.collection:
        raise ValueError(f"{phase.name} keeps no per-record decisions")
    # The payload is placed, not copied. Callers build the entry and then keep
    # adding to it -- the eligibility tool sets the automated decision after
    # the update exists -- and copying here would silently drop whatever was
    # added last. The update is a view of the payload until the store folds it.
    return {phase.collection: {record_id: payload}}


def record_entries(phase: Phase, entries: Mapping[str, Mapping[str, Any]]) -> StateUpdate:
    """Several records' entries in one phase, in one update."""
    if not phase.collection:
        raise ValueError(f"{phase.name} keeps no per-record decisions")
    return {phase.collection: dict(entries)}   # the entries themselves, not copies


def prisma(counters: Mapping[str, Any]) -> StateUpdate:
    """The PRISMA flow counters.

    Named because ``prisma`` is also a phase row, and this is the other one.
    """
    return {StateKey.PRISMA: counters}


def advance_record_index(state: Mapping[str, Any]) -> StateUpdate:
    """Move the screening cursor on by one.

    ``or 0`` rather than a default, because a phase reset writes ``None``
    here and ``int(None)`` is not 0.
    """
    return {StateKey.NEXT_RECORD_INDEX: int(state.get(StateKey.NEXT_RECORD_INDEX) or 0) + 1}


def flags(**values: Any) -> StateUpdate:
    """Set review-level flags by their constant names.

        flags(screening_complete=True)   ->   {StateKey.SCREENING_COMPLETE: True}
    """
    update: StateUpdate = {}
    for name, value in values.items():
        key = getattr(StateKey, name.upper(), None)
        if not isinstance(key, str):
            raise ValueError(f"no state key named {name!r}")
        update[key] = value
    return update


def combine(*updates: Mapping[str, Any]) -> StateUpdate:
    """Fold several updates into one, the way the store will fold them.

    One level deep, so two updates that each carry an entry for the same
    phase keep both entries rather than the later one replacing the
    collection. This is ``merge_state_update``'s rule, and a test asserts the
    two agree rather than trusting that they do.
    """
    combined: StateUpdate = {}
    for update in updates:
        merge_state_update(combined, dict(update))
    return combined
