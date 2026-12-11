"""The two phases a reviewer decides record by record, read by one name.

"screening" and "eligibility" are the stage keys the queue, the CLI and the
decision routes use. Each used to be turned into its collection and its
decision-of-record phase by a conditional written out at every call site,
and every one of them read any other string as eligibility. These pin what
each name reads, and that a name that is neither is refused.
"""
from __future__ import annotations

import unittest

from kherad.application.policy import pending_screening_items
from kherad.application.service import reviewers
from kherad.domain.execution import included_keys
from kherad.domain.state.keys import DECISION_PHASES, Phase, decision_phase


def _state() -> dict:
    """One undecided record in each phase's collection, and its retrieval."""
    return {
        "records": {"r1": {"title": "One"}, "r2": {"title": "Two"}},
        "screening": {"r1": {"ai_decision": {"decision": "include"}}},
        "fulltext_eligibility": {"r2": {"ai_decision": {"decision": "include"}}},
        "retrieval": {"r2": {"available": True, "verified": True, "source": "file"}},
    }


class TheNameIsThePhase(unittest.TestCase):
    def test_each_stage_key_is_its_phase(self) -> None:
        self.assertIs(decision_phase("screening"), Phase.SCREENING)
        self.assertIs(decision_phase("eligibility"), Phase.ELIGIBILITY)

    def test_the_decision_phases_are_screening_then_eligibility(self) -> None:
        self.assertEqual(DECISION_PHASES, (Phase.SCREENING, Phase.ELIGIBILITY))

    def test_any_other_name_is_refused_not_read_as_eligibility(self) -> None:
        for name in ("", "fulltext_eligibility", "Screening", "extraction", "risk_of_bias"):
            with self.subTest(name=name), self.assertRaisesRegex(
                    ValueError, "^phase must be screening or eligibility$"):
                decision_phase(name)


class EachNameReadsItsCollection(unittest.TestCase):
    def test_screening_lists_the_screening_collection(self) -> None:
        items = pending_screening_items(_state(), "screening")
        self.assertEqual([item["record_id"] for item in items], ["r1"])
        self.assertNotIn("retrieval", items[0])

    def test_eligibility_lists_the_full_text_collection_with_its_retrieval(self) -> None:
        items = pending_screening_items(_state(), "eligibility")
        self.assertEqual([item["record_id"] for item in items], ["r2"])
        self.assertEqual(items[0]["retrieval"],
                         {"available": True, "verified": True, "verification": None, "source": "file"})

    def test_screening_is_the_default(self) -> None:
        self.assertEqual(pending_screening_items(_state()), pending_screening_items(_state(), "screening"))

    def test_an_unknown_name_is_refused(self) -> None:
        with self.assertRaises(ValueError):
            pending_screening_items(_state(), "extraction")

    def test_the_included_keys_are_read_with_each_collection_s_own_phase(self) -> None:
        state = {"screening": {"r1": {"human_final_decision": {"decision": "include"}},
                               "r2": {"human_final_decision": {"decision": "exclude"}}},
                 "fulltext_eligibility": {"r1": {"human_final_decision": {"decision": "include"}},
                                          "r3": {"withdrawn": True,
                                                 "human_final_decision": {"decision": "include"}}}}
        self.assertEqual(included_keys(state, "screening"), ["r1"])
        self.assertEqual(included_keys(state, "fulltext_eligibility"), ["r1"])

    def test_included_keys_refuses_a_collection_with_no_include_decisions(self) -> None:
        # Retrieval and extraction used to be read as if they were eligibility.
        for collection in ("retrieval", "extraction", "risk_of_bias", "eligibility", ""):
            with self.subTest(collection=collection), self.assertRaises(ValueError):
                included_keys({collection: {"r1": {"human_final_decision": {"decision": "include"}}}}, collection)

    def test_a_vote_targets_the_phase_collection(self) -> None:
        self.assertEqual(reviewers._target("screening"), "screening")
        self.assertEqual(reviewers._target("eligibility"), "fulltext_eligibility")
        with self.assertRaises(ValueError):
            reviewers._target("extraction")


if __name__ == "__main__":
    unittest.main()
