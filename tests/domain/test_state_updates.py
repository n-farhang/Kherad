"""A builder writes exactly what the hand-written dictionary wrote.

These builders replace literal state_update dictionaries inside tools. The
only thing that would make that a bad trade is if one of them wrote
something subtly different, so each is compared against the literal form it
replaced -- as JSON, so a difference in nesting or key order shows up.
"""
from __future__ import annotations

import json
import unittest

from kherad.domain.state import merge_state_update, updates
from kherad.domain.state.keys import Phase, StateKey


def blob(value) -> str:
    return json.dumps(value, sort_keys=True)


class BuildersMatchTheLiterals(unittest.TestCase):
    def test_a_record_entry(self) -> None:
        payload = {"decision": "include", "agents": []}
        self.assertEqual(blob(updates.record_entry(Phase.SCREENING, "r1", payload)),
                         blob({"screening": {"r1": payload}}))
        self.assertEqual(blob(updates.record_entry(Phase.ELIGIBILITY, "r1", payload)),
                         blob({"fulltext_eligibility": {"r1": payload}}))

    def test_several_record_entries(self) -> None:
        entries = {"r2": {"d": 2}, "r1": {"d": 1}}
        self.assertEqual(blob(updates.record_entries(Phase.RISK_OF_BIAS, entries)),
                         blob({"risk_of_bias": entries}))

    def test_the_prisma_counters(self) -> None:
        counters = {"records_screened": 4, "title_abstract_excluded": 1}
        self.assertEqual(blob(updates.prisma(counters)), blob({"prisma": counters}))

    def test_the_screening_cursor(self) -> None:
        self.assertEqual(blob(updates.advance_record_index({StateKey.NEXT_RECORD_INDEX: 7})),
                         blob({"next_record_index": 8}))

    def test_the_cursor_survives_a_reset_that_wrote_none(self) -> None:
        """A phase reset writes None here, and int(None) is not 0."""
        self.assertEqual(updates.advance_record_index({StateKey.NEXT_RECORD_INDEX: None}),
                         {"next_record_index": 1})
        self.assertEqual(updates.advance_record_index({}), {"next_record_index": 1})

    def test_flags_by_name(self) -> None:
        self.assertEqual(blob(updates.flags(screening_complete=True, fulltext_complete=None)),
                         blob({"screening_complete": True, "fulltext_complete": None}))

    def test_a_flag_that_is_not_a_state_key_is_refused(self) -> None:
        with self.assertRaises(ValueError):
            updates.flags(not_a_key=True)

    def test_a_phase_with_no_collection_is_refused(self) -> None:
        for build in (lambda: updates.record_entry(Phase.SYNTHESIS, "r1", {}),
                      lambda: updates.record_entries(Phase.REPORTING, {})):
            with self.assertRaises(ValueError):
                build()


class CombineFoldsTheWayTheStoreWill(unittest.TestCase):
    """combine() must be merge_state_update's rule, not dict-update's."""

    def test_two_entries_in_one_phase_both_survive(self) -> None:
        a = updates.record_entry(Phase.SCREENING, "r1", {"d": 1})
        b = updates.record_entry(Phase.SCREENING, "r2", {"d": 2})
        self.assertEqual(updates.combine(a, b),
                         {"screening": {"r1": {"d": 1}, "r2": {"d": 2}}})
        self.assertNotEqual(updates.combine(a, b), {**a, **b})

    def test_combine_agrees_with_merge_state_update(self) -> None:
        cases = [
            (updates.record_entry(Phase.SCREENING, "r1", {"d": 1}),
             updates.record_entry(Phase.SCREENING, "r2", {"d": 2})),
            (updates.record_entry(Phase.SCREENING, "r1", {"d": 1}),
             updates.prisma({"records_screened": 1})),
            (updates.prisma({"a": 1}), updates.prisma({"b": 2})),
            (updates.flags(screening_complete=True), updates.advance_record_index({})),
        ]
        for first, second in cases:
            with self.subTest(first=sorted(first), second=sorted(second)):
                self.assertEqual(updates.combine(first, second),
                                 merge_state_update(dict(first), dict(second)))


class TheEntryIsPlacedNotCopied(unittest.TestCase):
    def test_a_payload_filled_in_afterwards_still_reaches_the_update(self) -> None:
        """The eligibility tool builds the update, then sets the decision on it."""
        payload: dict = {"decision": "include"}
        update = updates.record_entry(Phase.ELIGIBILITY, "r1", payload)
        payload[StateKey.AUTOMATED_FINAL_DECISION] = {"decision": "include"}
        self.assertIn(StateKey.AUTOMATED_FINAL_DECISION,
                      update["fulltext_eligibility"]["r1"])


if __name__ == "__main__":
    unittest.main()
