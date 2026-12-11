"""The supervisor runs the review on its own clock, not the reviewer's."""
from __future__ import annotations

import tempfile
import threading
import unittest
from pathlib import Path

from examples.research_demo_review import RECORDS, OfflineAdapter, build_review
from kherad.application import HumanReviewService
from kherad.application.composition import build_default_orchestrator
from kherad.application.supervisor import ReviewSupervisor, SupervisorConfig

REVIEW_ID = "demo-readmission-review"
FAST = SupervisorConfig(active_poll_seconds=0, waiting_poll_seconds=0, max_ticks=6)


class SupervisorTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.store, _ = build_review(Path(self.tmp.name))
        self.service = HumanReviewService(self.store, REVIEW_ID, "supervisor",
                                          build_default_orchestrator(REVIEW_ID, self.store),
                                          adapters={"pubmed": OfflineAdapter(RECORDS)})
        self.service.search_metadata({"query": "machine learning AND readmission", "sources": ["pubmed"]})
        self.supervisor = ReviewSupervisor(self.service, config=FAST)

    def _open_record(self) -> str:
        pending = self.service.orchestrator.pending_human
        return str(pending.input["target_id"])

    def test_it_advances_without_being_asked(self):
        tick = self.supervisor.tick()
        self.assertGreater(tick.advanced, 0)
        self.assertFalse(tick.finished)
        self.assertEqual(tick.waiting_for, "evidence_human_review")

    def test_the_reviewer_is_a_participant_not_the_clock(self):
        """The point of the whole thing: a decision recorded elsewhere is picked up."""
        self.supervisor.tick()
        first = self._open_record()
        # The reviewer decides in the UI. Nobody tells the supervisor.
        self.service.submit(first, "include")
        # Its next scheduled look finds the decision and carries on by itself.
        tick = self.supervisor.tick()
        self.assertNotEqual(self._open_record(), first,
                            "the supervisor did not move on after the decision was recorded")
        self.assertFalse(tick.finished)

    def test_idle_ticks_do_not_write_to_the_ledger(self):
        self.supervisor.tick()
        before = self.store.event_count(REVIEW_ID)
        for _ in range(3):
            tick = self.supervisor.tick()
            self.assertTrue(tick.idle)
        self.assertEqual(self.store.event_count(REVIEW_ID), before,
                         "polling wrote events; the ledger is for what happened, not for looking")

    def test_it_reports_a_transition_once_not_every_poll(self):
        seen: list[str] = []
        self.supervisor.on_change = lambda tick: seen.append(tick.reason)
        self.supervisor.tick()
        for _ in range(3):
            self.supervisor.tick()
        self.assertEqual(len(seen), 1, f"announced a transition on every poll: {seen}")

    def test_the_workspace_beside_it_says_the_supervisor_is_working(self):
        """The server knows only its own run; the heartbeat is how it learns of this one."""
        from kherad.infrastructure.heartbeat import Heartbeat

        self.assertIsNone(self.service.overview()["supervisor"])
        self.assertEqual(self.service.overview()["run_state"]["key"], "idle")
        seen: list[bool] = []
        beat = Heartbeat(Path(self.store.path).parent, "unattended-runner")
        self.supervisor.on_work = lambda working: (seen.append(working), beat.set_working(working))
        beat.set_working(True)
        overview = self.service.overview()
        self.assertTrue(overview["supervisor"]["working"])
        self.assertEqual(overview["run_state"]["key"], "active")
        self.assertFalse(overview["agent_running"], "a supervisor elsewhere must not make this server refuse writes")
        self.assertTrue(self.service.phases()["supervisor"]["working"])
        self.supervisor.tick()
        self.assertEqual(seen, [True, False], "a pass says when it starts work and when it hands back")
        self.assertFalse(self.service.overview()["supervisor"]["working"])

    def test_run_forever_stops_when_told(self):
        stop = threading.Event()
        stop.set()
        tick = self.supervisor.run_forever(stop)
        self.assertEqual(tick.reason, "not started")

    def test_run_forever_gives_up_the_loop_at_max_ticks(self):
        tick = self.supervisor.run_forever()
        self.assertFalse(tick.finished)
        self.assertEqual(tick.waiting_for, "evidence_human_review")

    def test_a_failing_tick_does_not_kill_the_supervisor(self):
        def explode(*_args, **_kwargs):
            raise RuntimeError("planner exploded")

        self.service.run = explode
        tick = self.supervisor.tick()
        self.assertEqual(tick.waiting_for, "error")
        self.assertIn("planner exploded", tick.reason)


if __name__ == "__main__":
    unittest.main()
