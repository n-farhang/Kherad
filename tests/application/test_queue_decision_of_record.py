"""The queue hands the page the decision of record and its counts; the page reads, never derives.

The screening page once fell back to ``human_final_decision ||
automated_final_decision`` when an item came without the server's reading,
and counted includes and excludes itself. The raw fields say "exclude" for a
report nobody read, and name an automated call in a review where only a
person's counts.
"""
from __future__ import annotations

import unittest

from kherad.application import HumanReviewService
from kherad.domain.execution import decision_of_record
from kherad.infrastructure.store import ReviewStateStore

HUMAN = "human_final_decision"
AUTOMATED = "automated_final_decision"


def _state() -> dict:
    return {
        "status": "awaiting_human_eligibility", "screening_complete": True,
        "records": {k: {"title": k} for k in ("inc", "auto", "unread", "unsure", "none")},
        "fulltext_eligibility": {
            "inc": {"full_text_available": True, HUMAN: {"decision": "include", "reviewer": "me"}},
            # Human-in-the-loop: the agents' call is not the decision of record.
            "auto": {"full_text_available": True, AUTOMATED: {"decision": "exclude", "automated": True}},
            "unread": {"full_text_available": False, HUMAN: {"decision": "exclude", "reviewer": "me"}},
            "unsure": {"full_text_available": True, HUMAN: {"decision": "uncertain", "reviewer": "me"}},
            "none": {"full_text_available": True},
        },
    }


class QueueCarriesTheDecisionOfRecord(unittest.TestCase):
    def setUp(self):
        store = ReviewStateStore(":memory:")
        self.addCleanup(store.close)
        store.create("d", 1, _state())
        self.queue = HumanReviewService(store, "d", "me").queue("eligibility")

    def test_every_item_says_what_its_decision_of_record_is(self):
        state = _state()
        for listing in ("items", "all_items"):
            for item in self.queue[listing]:
                with self.subTest(listing=listing, record=item["record_id"]):
                    self.assertIn("decision_of_record", item)
                    expected = decision_of_record(state["fulltext_eligibility"][item["record_id"]], state,
                                                  "eligibility") or None
                    self.assertEqual(item["decision_of_record"], expected)

    def test_an_automated_call_in_a_human_review_is_not_a_decision(self):
        auto = next(i for i in self.queue["all_items"] if i["record_id"] == "auto")
        self.assertIsNone(auto["decision_of_record"])

    def test_the_counts_are_the_servers_and_read_the_decision_of_record(self):
        self.assertEqual(self.queue["decision_counts"],
                         {"include": 1, "exclude": 0, "not_retrieved": 1, "awaiting": 3})


if __name__ == "__main__":
    unittest.main()
