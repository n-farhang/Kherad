"""What a review is doing right now is not its stored status.

``status: running`` means the workflow is under way: not waiting for a person,
not blocked, not finished. The dashboard printed it as it stood, so every
review nobody had started that day -- and one a reviewer had stopped -- carried
a "running" tag. Whether anything is executing is the process's to say.
"""
import tempfile
import threading
import unittest
from pathlib import Path

from kherad.application.registry import ReviewRegistry
from kherad.domain.derivations import STATUS_LABELS, run_state
from kherad.domain.state.keys import StateKey

PROTOCOL = {"research_question": "q", "inclusion_criteria": ["adults"], "exclusion_criteria": [],
            "search_sources": ["pubmed"], "version": 1,
            "human_approval_gates": ["criteria", "search", "screening", "final"]}


class TheRule(unittest.TestCase):
    def test_a_review_under_way_with_nothing_executing_is_not_running(self):
        self.assertEqual(run_state("running", None, working=False), {"key": "idle", "label": "Not running"})

    def test_it_is_running_only_while_the_agents_are(self):
        self.assertEqual(run_state("running", None, working=True), {"key": "active", "label": "Agents working"})

    def test_a_pause_or_a_stop_is_said_and_outlives_the_run_that_honoured_it(self):
        self.assertEqual(run_state("running", "paused", working=False), {"key": "paused", "label": "Paused"})
        self.assertEqual(run_state("running", "stopped", working=False), {"key": "stopped", "label": "Stopped"})
        # Asked for, and the process that would have settled it is gone.
        self.assertEqual(run_state("running", "pause_requested", working=False)["key"], "paused")
        self.assertEqual(run_state("running", "stop_requested", working=False)["key"], "stopped")

    def test_a_request_still_being_honoured_says_the_item_in_flight_finishes(self):
        self.assertEqual(run_state("running", "pause_requested", working=True),
                         {"key": "active", "label": "Pausing after the current item"})
        self.assertEqual(run_state("running", "stop_requested", working=True),
                         {"key": "active", "label": "Stopping after the current item"})

    def test_every_other_status_keeps_its_own_words(self):
        for status, label in STATUS_LABELS.items():
            if status == "running":
                continue
            with self.subTest(status=status):
                shown = run_state(status, "stopped", working=False)
                self.assertEqual(shown["label"], label)
                self.assertEqual(shown["key"], "awaiting_human" if status.startswith("awaiting") else status)
        self.assertEqual(run_state(None, None, working=False), {"key": "unknown", "label": "unknown"})


class TheDashboardAndTheReview(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.reg = ReviewRegistry(data_dir=Path(self.tmp.name), reviewer="me")
        self.reg.create({**PROTOCOL, "title": "First"}, "one")
        self.service = self.reg.service("one")

    def under_way(self, control=None):
        update = {"status": "running", StateKey.PENDING_GATE: None,
                  StateKey.EXECUTION_CONTROL: {"state": control, "scope": "review"} if control else None}
        self.service.store.record_event("one", event_id=f"seed-{control}", action="seed", state_update=update)

    def test_a_review_nobody_is_running_does_not_say_running(self):
        self.under_way()
        row = self.reg.summary("one")
        self.assertEqual(row["status"], "running", "the stored status is unchanged; it is what the workflow reads")
        self.assertEqual(row["run_state"], {"key": "idle", "label": "Not running"})
        self.assertEqual(self.service.overview()["run_state"], row["run_state"], "the list and the review agree")

    def test_a_stopped_review_says_stopped_in_the_list_and_in_the_review(self):
        self.under_way("stopped")
        self.assertEqual(self.reg.summary("one")["run_state"], {"key": "stopped", "label": "Stopped"})
        self.assertEqual(self.service.overview()["run_state"]["label"], "Stopped")

    def test_it_says_the_agents_are_working_while_a_run_is_alive(self):
        self.under_way()
        release = threading.Event()
        self.service._run_thread = threading.Thread(target=release.wait, daemon=True)
        self.service._run_thread.start()
        try:
            self.assertEqual(self.reg.summary("one")["run_state"], {"key": "active", "label": "Agents working"})
        finally:
            release.set()
            self.service._run_thread.join(timeout=5)
        self.assertEqual(self.reg.summary("one")["run_state"]["key"], "idle", "and stops saying so when the run ends")


if __name__ == "__main__":
    unittest.main()
