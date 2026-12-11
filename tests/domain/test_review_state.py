"""ReviewState answers, once, what twenty modules used to work out for themselves.

One test per accessor, plus the two that matter most: that a person's
decision always beats an agent's, and that the functions now delegating to
this wrapper still give the answers they gave before.
"""
from __future__ import annotations

import unittest

from kherad.domain.execution import decision_of_record, included_keys
from kherad.domain.state.document import (
    DEFAULT_DECISION_PHASE,
    EligibilityEntry,
    ExtractionEntry,
    RetrievalEntry,
    ReviewState,
    RiskOfBiasEntry,
    ScreeningEntry,
)
from kherad.domain.state.keys import Phase, StateKey

AUTOMATED = {"execution_policy": {"mode": "automated"}}
HUMAN = {"execution_policy": {"mode": "human_in_loop",
                             "human_checkpoints": ["screening", "eligibility"]}}


def state(*, mode: dict | None = None, **collections) -> ReviewState:
    raw: dict = {StateKey.REVIEW_CONFIG: dict(mode or AUTOMATED)}
    raw.update(collections)
    return ReviewState(raw)


class Entries(unittest.TestCase):
    def test_entries_are_typed_by_their_phase(self) -> None:
        pairs = [(Phase.SCREENING, ScreeningEntry), (Phase.ELIGIBILITY, EligibilityEntry),
                 (Phase.RETRIEVAL, RetrievalEntry), (Phase.EXTRACTION, ExtractionEntry),
                 (Phase.RISK_OF_BIAS, RiskOfBiasEntry)]
        for phase, expected in pairs:
            with self.subTest(phase=phase.stage):
                doc = ReviewState({phase.collection: {"r1": {}}})
                self.assertIsInstance(doc.entry(phase, "r1"), expected)

    def test_a_phase_with_no_collection_has_no_entries(self) -> None:
        self.assertEqual(ReviewState({}).entries(Phase.SYNTHESIS), {})

    def test_entries_come_back_in_a_stable_order(self) -> None:
        doc = ReviewState({Phase.SCREENING.collection: {"c": {}, "a": {}, "b": {}}})
        self.assertEqual(list(doc.entries(Phase.SCREENING)), ["a", "b", "c"])

    def test_a_missing_record_is_none_not_an_empty_entry(self) -> None:
        self.assertIsNone(ReviewState({}).entry(Phase.SCREENING, "nobody"))

    def test_screening_entry_is_the_screening_one(self) -> None:
        doc = ReviewState({Phase.SCREENING.collection: {"r1": {"consensus": {"agreement": "3/3"}}}})
        entry = doc.screening_entry("r1")
        self.assertEqual(entry.consensus["agreement"], "3/3")
        self.assertEqual(entry.agents, [])

    def test_withdrawn_and_reset_entries_are_not_live(self) -> None:
        doc = ReviewState({Phase.SCREENING.collection: {
            "kept": {}, "gone": {"withdrawn": True}, "redo": {"reset": True}}})
        self.assertEqual(sorted(doc.live_entries(Phase.SCREENING)), ["kept"])
        self.assertTrue(doc.entry(Phase.SCREENING, "gone").withdrawn)
        self.assertTrue(doc.entry(Phase.SCREENING, "redo").reset)

    def test_an_entry_still_reaches_what_is_not_modelled(self) -> None:
        doc = ReviewState({Phase.RETRIEVAL.collection: {"r1": {"available": True, "route": "unpaywall"}}})
        entry = doc.entry(Phase.RETRIEVAL, "r1")
        self.assertTrue(entry.available)
        self.assertEqual(entry.get("route"), "unpaywall")


class TheFallbackPhaseIsEligibility(unittest.TestCase):
    def test_the_constant_is_eligibility_s_checkpoint(self) -> None:
        """document.py spells it out because .checkpoint is typed optional."""
        self.assertEqual(DEFAULT_DECISION_PHASE, Phase.ELIGIBILITY.checkpoint)

    def test_a_phase_with_no_checkpoint_falls_back_to_it(self) -> None:
        self.assertIsNone(Phase.RETRIEVAL.checkpoint)
        self.assertEqual(ReviewState({})._decision_phase(Phase.RETRIEVAL), DEFAULT_DECISION_PHASE)


class Decisions(unittest.TestCase):
    def test_a_person_s_decision_wins_even_where_the_phase_is_automated(self) -> None:
        doc = state(**{Phase.SCREENING.collection: {"r1": {
            StateKey.HUMAN_FINAL_DECISION: {"decision": "exclude"},
            StateKey.AUTOMATED_FINAL_DECISION: {"decision": "include"}}}})
        self.assertEqual(doc.final_decision("r1", Phase.SCREENING)["decision"], "exclude")

    def test_an_agent_s_decision_counts_only_where_the_policy_is_automated(self) -> None:
        entry = {StateKey.AUTOMATED_FINAL_DECISION: {"decision": "include"}}
        automated = state(**{Phase.SCREENING.collection: {"r1": entry}})
        supervised = state(mode=HUMAN, **{Phase.SCREENING.collection: {"r1": entry}})
        self.assertEqual(automated.final_decision("r1", Phase.SCREENING)["decision"], "include")
        self.assertEqual(supervised.final_decision("r1", Phase.SCREENING), {})

    def test_an_undecided_record_has_no_decision_of_record(self) -> None:
        doc = state(**{Phase.SCREENING.collection: {"r1": {}}})
        self.assertEqual(doc.final_decision("r1", Phase.SCREENING), {})
        self.assertEqual(doc.final_decision("absent", Phase.SCREENING), {})

    def test_the_phase_is_inferred_from_the_entry_when_not_given(self) -> None:
        """A report_id means the entry is an eligibility one."""
        doc = state(mode=HUMAN)
        self.assertEqual(doc.decision_for({"report_id": "r1"}), {})
        self.assertEqual(doc.decision_for({}), {})

    def test_included_skips_withdrawn_and_excluded(self) -> None:
        doc = state(**{Phase.SCREENING.collection: {
            "in": {StateKey.HUMAN_FINAL_DECISION: {"decision": "include"}},
            "out": {StateKey.HUMAN_FINAL_DECISION: {"decision": "exclude"}},
            "gone": {"withdrawn": True, StateKey.HUMAN_FINAL_DECISION: {"decision": "include"}},
            "open": {}}})
        self.assertEqual(doc.included(Phase.SCREENING), ["in"])


class ReviewLevel(unittest.TestCase):
    def test_the_open_checkpoint_is_the_newest_matching_the_pending_gate(self) -> None:
        doc = ReviewState({StateKey.PENDING_GATE: "screening_complete", StateKey.HUMAN_REVIEW_QUEUE: [
            {"gate": "screening_complete", "status": "resolved", "id": "old"},
            {"gate": "search_complete", "status": "open", "id": "other"},
            {"gate": "screening_complete", "status": "open", "id": "live"}]})
        self.assertEqual(doc.open_checkpoint()["id"], "live")

    def test_there_is_no_open_checkpoint_without_a_pending_gate(self) -> None:
        doc = ReviewState({StateKey.HUMAN_REVIEW_QUEUE: [{"gate": "g", "status": "open"}]})
        self.assertIsNone(doc.open_checkpoint())

    def test_execution_control_and_study_links_default_to_empty(self) -> None:
        self.assertEqual(ReviewState({}).execution_control(), {})
        self.assertEqual(ReviewState({}).report_study_links(), {})
        doc = ReviewState({StateKey.EXECUTION_CONTROL: {"state": "paused"},
                           StateKey.REPORT_STUDY_LINKS: {"r2": "r1"}})
        self.assertEqual(doc.execution_control()["state"], "paused")
        self.assertEqual(doc.report_study_links(), {"r2": "r1"})

    def test_flags_are_booleans_whatever_the_state_holds(self) -> None:
        flags = ReviewState({StateKey.SCREENING_COMPLETE: True,
                             StateKey.FULLTEXT_COMPLETE: None}).flags
        self.assertIs(flags.screening_complete, True)
        self.assertIs(flags.fulltext_complete, False)
        self.assertIs(flags.final_approval, False)


class TheFunctionsThatDelegateStillAgree(unittest.TestCase):
    """decision_of_record and included_keys are this wrapper now."""

    def setUp(self) -> None:
        self.raw = {
            StateKey.REVIEW_CONFIG: dict(AUTOMATED),
            Phase.SCREENING.collection: {
                "a": {StateKey.HUMAN_FINAL_DECISION: {"decision": "include"}},
                "b": {StateKey.AUTOMATED_FINAL_DECISION: {"decision": "include"}},
                "c": {StateKey.HUMAN_FINAL_DECISION: {"decision": "exclude"}},
                "d": {"withdrawn": True, StateKey.HUMAN_FINAL_DECISION: {"decision": "include"}}},
            Phase.ELIGIBILITY.collection: {
                "a": {"report_id": "a", StateKey.HUMAN_FINAL_DECISION: {"decision": "include"}}},
        }
        self.doc = ReviewState(self.raw)

    def test_included_keys_agrees_with_included(self) -> None:
        for phase in (Phase.SCREENING, Phase.ELIGIBILITY):
            with self.subTest(phase=phase.stage):
                self.assertEqual(included_keys(self.raw, phase.collection), self.doc.included(phase))

    def test_decision_of_record_agrees_with_decision_for(self) -> None:
        for key, item in self.raw[Phase.SCREENING.collection].items():
            with self.subTest(record=key):
                self.assertEqual(decision_of_record(item, self.raw, "screening"),
                                 self.doc.decision_for(item, "screening"))


if __name__ == "__main__":
    unittest.main()
