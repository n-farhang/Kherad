"""A report nobody read is not retrieved: never included, never excluded, at full text."""
import unittest

from kherad.application.policy import validate_full_text_decision, validate_screening_decision
from kherad.domain.derivations import derive_prisma_counts
from kherad.domain.derivations.summary import screening_summary as decision_summary
from kherad.domain.execution import decision_of_record, included_keys
from kherad.domain.state.keys import Phase, StateKey

AUTOMATED = {"execution_policy": {"mode": "automated", "human_checkpoints": []}}


def state_with(entry, policy=AUTOMATED):
    return {"review_config": policy, Phase.ELIGIBILITY.collection: {"r": {"report_id": "r", **entry}},
            Phase.RETRIEVAL.collection: {"r": {"available": entry.get("full_text_available") is not False}}}


class StoredEntriesReadAsNotRetrieved(unittest.TestCase):
    """What older versions wrote, read the way PRISMA always counted it."""

    def test_an_automated_exclusion_of_an_unread_report(self):
        entry = {"full_text_available": False, StateKey.AUTOMATED_FINAL_DECISION: {
            "decision": "exclude", "automated": True, "source": "retrieval_failure",
            "standardized_reason": "full_text_unavailable"}}
        state = state_with(entry)
        made = decision_of_record(state[Phase.ELIGIBILITY.collection]["r"], state, "eligibility")
        self.assertEqual((made["decision"], made["recorded_as"]), ("not_retrieved", "exclude"))
        self.assertTrue(made["automated"])

    def test_a_reviewers_exclusion_or_inclusion_of_an_unread_report(self):
        for recorded in ("exclude", "include", "uncertain"):
            with self.subTest(recorded=recorded):
                entry = {"full_text_available": False,
                         StateKey.HUMAN_FINAL_DECISION: {"decision": recorded, "reviewer": "me"}}
                state = state_with(entry, {"execution_policy": {"mode": "human_in_loop"}})
                made = decision_of_record(state[Phase.ELIGIBILITY.collection]["r"], state, "eligibility")
                self.assertEqual(made["decision"], "not_retrieved")
                self.assertEqual(included_keys(state, Phase.ELIGIBILITY.collection), [])

    def test_a_read_report_keeps_its_decision(self):
        entry = {"full_text_available": True, StateKey.HUMAN_FINAL_DECISION: {"decision": "exclude"}}
        state = state_with(entry)
        self.assertEqual(decision_of_record(state[Phase.ELIGIBILITY.collection]["r"], state,
                                            "eligibility")["decision"], "exclude")

    def test_counts_and_summary_put_it_under_not_retrieved(self):
        entry = {"full_text_available": False, StateKey.AUTOMATED_FINAL_DECISION: {"decision": "exclude"}}
        state = state_with(entry)
        counts = derive_prisma_counts(state)
        self.assertEqual((counts["reports_not_retrieved"], counts["reports_excluded"]), (1, 0))
        summary = decision_summary(state, Phase.ELIGIBILITY.collection)
        self.assertEqual((summary["not_retrieved"], summary["excluded"]), (1, 0))


class OnlyNotRetrievedMayBeRecorded(unittest.TestCase):
    def test_an_unread_report_takes_only_not_retrieved(self):
        unread = {"full_text_available": False}
        validate_full_text_decision("not_retrieved", unread)
        for decision in ("include", "exclude", "uncertain"):
            with self.subTest(decision=decision), self.assertRaisesRegex(ValueError, "not retrieved"):
                validate_full_text_decision(decision, unread)

    def test_a_read_report_cannot_be_called_not_retrieved(self):
        with self.assertRaisesRegex(ValueError, "was retrieved"):
            validate_full_text_decision("not_retrieved", {"full_text_available": True})

    def test_not_retrieved_is_no_screening_decision(self):
        validate_screening_decision("not_retrieved", None, phase="eligibility")
        with self.assertRaises(ValueError):
            validate_screening_decision("not_retrieved", None, phase="screening")


if __name__ == "__main__":
    unittest.main()
