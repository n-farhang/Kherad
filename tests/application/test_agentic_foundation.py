"""The offline composition (application/mock.py) builds a review that runs end to end without a model."""
import unittest

from kherad.application.mock import run_mock_review
from kherad.domain.config import ReviewConfig


class AgenticFoundationTests(unittest.TestCase):
    def test_config_round_trip(self):
        config = ReviewConfig("r", 1, "question", search_sources=["pubmed"], human_approval_gates=["criteria"])
        self.assertEqual(config.to_dict()["version"], 1)

    def test_mock_review_recovers_replans_and_reconstructs(self):
        state, store = run_mock_review()
        self.assertEqual(state["status"], "completed")
        self.assertTrue(state["search_sufficient"])
        actions = [event["action"] for event in store.events("mock-review")]
        self.assertIn("tool_failed", actions)
        self.assertIn("revise_search", actions)
        self.assertEqual(store.reconstruct_state("mock-review"), state)


if __name__ == "__main__":
    unittest.main()
