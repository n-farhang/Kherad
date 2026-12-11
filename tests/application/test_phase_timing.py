"""Time spent on each agent phase, and the forecast of what is left, from the ledger's timestamps."""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from kherad.domain.derivations.timing import IDLE_GAP, phase_timing, review_timing
from kherad.infrastructure.store import ReviewStateStore

AGENT = "production_review_orchestrator"


def at(seconds: int) -> str:
    return f"2026-09-29T10:{seconds // 60:02d}:{seconds % 60:02d}+00:00"


def event(seconds, action, key=None, agent=AGENT, **extra):
    return {"timestamp": at(seconds), "action": action, "agent": agent, "record_key": key, **extra}


def screening(*gaps, start=0):
    """A run start, then one screening event per record, each ``gap`` seconds after the last."""
    out, t = [event(start, "run_environment_recorded", agent="system")], start
    for i, gap in enumerate(gaps):
        t += gap
        out.append(event(t, "screen_title_abstract", f"r{i}"))
    return out


class PhaseTiming(unittest.TestCase):
    def test_spent_is_the_work_and_the_forecast_is_the_median_item_times_what_is_left(self):
        timing = phase_timing(screening(10, 20, 30, 1000), {"ai_screening": 4})["ai_screening"]
        self.assertEqual(timing["spent_s"], 1060)
        self.assertEqual(timing["per_item_s"], 25.0, "the median: one slow record does not move it")
        self.assertEqual(timing["remaining_s"], 100)
        self.assertEqual(timing["items_timed"], 4)

    def test_no_forecast_until_enough_items_are_timed_and_none_needed_when_nothing_is_left(self):
        early = phase_timing(screening(10, 20), {"ai_screening": 9})["ai_screening"]
        self.assertIsNone(early["remaining_s"])
        self.assertEqual(early["needed"], 1)
        self.assertEqual(phase_timing(screening(10, 20), {"ai_screening": 0})["ai_screening"]["remaining_s"], 0)

    def test_waiting_for_a_person_and_idle_gaps_are_not_work(self):
        timeline = screening(10, 10, 10)
        timeline.append(event(100, "human_review_requested"))
        timeline.append(event(900, "human_decision_applied", agent="human"))
        timeline.append(event(910, "screen_title_abstract", "r9"))            # 10 s after the person: counted
        timeline.append(event(910 + IDLE_GAP + 1, "screen_title_abstract", "r10"))  # the workspace was off
        timing = phase_timing(timeline, {"ai_screening": 1})["ai_screening"]
        self.assertEqual(timing["spent_s"], 30, "time after a checkpoint opened waits for a person")

    def test_consecutive_events_on_one_item_are_one_visit(self):
        timeline = [event(0, "run_environment_recorded", agent="system")]
        for i, t in enumerate((5, 10, 15)):                           # three chunks of one report
            timeline.append(event(t, "assess_fulltext_eligibility", "a", chunk=i))
        timeline += [event(35, "extract_evidence", "a"), event(40, "retrieve_full_text", "b"),
                     event(50, "assess_fulltext_eligibility", "b"), event(60, "assess_fulltext_eligibility", "c")]
        timing = phase_timing(timeline, {})
        self.assertEqual(timing["ai_eligibility"]["items_timed"], 3)
        self.assertEqual(timing["ai_eligibility"]["spent_s"], 15 + 10 + 10)
        self.assertEqual(timing["extraction"]["spent_s"], 20, "each event is charged to its own phase")
        self.assertEqual(timing["retrieval"]["spent_s"], 5)

    def test_a_reset_restarts_the_clock_and_a_cascading_one_restarts_the_later_phases_too(self):
        timeline = screening(10, 10, 10) + [event(40, "extract_evidence", "a")]
        reset = phase_timing(timeline + [event(50, "phase_reset", agent="human", phase="ai_screening", cascades=0)], {})
        self.assertEqual(reset["ai_screening"]["spent_s"], 0)
        self.assertEqual(reset["extraction"]["spent_s"], 10, "a reset that does not cascade leaves later phases")
        cascade = phase_timing(timeline + [event(50, "phase_reset", agent="human", phase="ai_screening", cascades=1)], {})
        self.assertEqual(cascade["extraction"]["spent_s"], 0)

    def test_the_review_adds_the_phases_up(self):
        phases = {"a": {"spent_s": 60, "remaining_s": 120}, "b": {"spent_s": 30, "remaining_s": None},
                  "c": {"spent_s": 10, "remaining_s": 0}}
        self.assertEqual(review_timing(phases), {"spent_s": 100, "remaining_s": 120})
        self.assertIsNone(review_timing({"a": {"spent_s": 5, "remaining_s": None}})["remaining_s"])


class Timeline(unittest.TestCase):
    def test_the_store_reads_times_actions_and_the_item_without_decoding_payloads(self):
        with tempfile.TemporaryDirectory() as tmp:
            store = ReviewStateStore(Path(tmp) / "review.sqlite3")
            store.create("r", 1, {})
            store.record_event("r", event_id="e1", action="screen_title_abstract", agent=AGENT,
                               tool="title_abstract_screening", input={"record_key": "10.1/a", "record": {"title": "x"}})
            store.record_event("r", event_id="e2", action="assess_fulltext_eligibility", agent=AGENT,
                               tool="fulltext_eligibility", input={"report_id": "10.1/b"})
            store.record_event("r", event_id="e3", action="phase_reset", agent="human",
                               input={"phase": "ai_screening", "downstream_invalidated": True})
            rows = store.timeline("r")[-3:]   # after the event that created the review
            store.close()
        self.assertEqual([r["record_key"] for r in rows], ["10.1/a", "10.1/b", None],
                         "screening names a record_key, full text a report_id")
        self.assertEqual((rows[2]["phase"], rows[2]["cascades"]), ("ai_screening", 1))
        self.assertTrue(all(r["timestamp"] and r["action"] for r in rows))


class TheControlPanelCarriesIt(unittest.TestCase):
    def test_each_agent_phase_row_and_the_review_get_timing(self):
        from kherad.application.service.running import _attach_timing
        timeline = screening(10, 20, 30)
        service = SimpleNamespace(review_id="r", store=SimpleNamespace(timeline=lambda _rid: timeline))
        table = {"phases": [{"key": "ai_screening", "status": "RUNNING", "counts": {"pending": 2}},
                            {"key": "human_screening", "status": "SKIPPED", "counts": {}}]}
        _attach_timing(service, table)
        row = table["phases"][0]
        self.assertEqual((row["timing"]["spent_s"], row["timing"]["remaining_s"], row["timing"]["live"]), (60, 40, True))
        self.assertNotIn("timing", table["phases"][1], "a person's phase is not timed")
        self.assertEqual(table["timing"], {"spent_s": 60, "remaining_s": 40})

    def test_a_store_without_a_timeline_gets_no_timing_rather_than_a_guess(self):
        from kherad.application.service.running import _attach_timing
        table = {"phases": [{"key": "ai_screening", "status": "RUNNING", "counts": {"pending": 2}}]}
        _attach_timing(SimpleNamespace(review_id="r", store=SimpleNamespace()), table)
        self.assertNotIn("timing", table)


if __name__ == "__main__":
    unittest.main()
