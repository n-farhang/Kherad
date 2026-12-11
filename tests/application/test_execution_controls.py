"""Execution controls: pause, stop, resume, re-run, reset — on the phase, enforced by the backend.

Item-wise phases commit each item before the next, so a control request is
honoured between items: the item in flight completes and is kept, nothing
after it starts. These tests hold the run inside one item with a gate so the
moment of the request is exact, not a sleep.
"""
from __future__ import annotations

import json
import tempfile
import threading
import unittest
from pathlib import Path

from kherad.domain.execution import MULTI_AGENT_PHASES, PHASE_CONTROLS
from tests.support.demo_review import DECISIONS, REVIEW_ID, demo_service, statuses


class Gate:
    """Wraps a tool: after ``after`` executions it blocks until released."""

    def __init__(self, inner, after=1):
        self.inner, self.after, self.n = inner, after, 0
        self.reached, self.release = threading.Event(), threading.Event()

    def execute(self, state, action):
        obs = self.inner.execute(state, action)
        self.n += 1
        if self.n == self.after:
            self.reached.set()
            self.release.wait(10)
        return obs

    def __getattr__(self, name):
        return getattr(self.inner, name)


def screening_events(store):
    return [e for e in store.events(REVIEW_ID) if e["action"] == "screen_title_abstract"]


def live(state, coll="screening"):
    return {k: v for k, v in (state.get(coll) or {}).items() if not v.get("withdrawn")}


def join(service, timeout=30):
    service._run_thread.join(timeout)
    assert not service.agent_running, "run did not finish"


class Base(unittest.TestCase):
    mode = "automated"; checkpoints: list = []

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(); self.addCleanup(self.tmp.cleanup)
        self.store, self.service = demo_service(Path(self.tmp.name), self.checkpoints)
        if self.mode != "step_by_step":
            self.service.update_configuration({"execution_policy": {"mode": self.mode, "human_checkpoints": self.checkpoints}})
        tools = self.service.orchestrator.tools
        key = next(k for k in tools if "screen" in k.lower())
        self.gate = Gate(tools[key]); tools[key] = self.gate

    def to_screening(self):
        """In step mode, bring the review to the screening phase; other modes run there on their own."""
        if self.mode == "step_by_step":
            for ph in ("criteria", "search", "deduplication"):
                self.service.run_phase(ph)

    def start(self):
        self.to_screening()
        started = self.service.start_run(); self.assertTrue(started.get("started"), started)
        self.assertTrue(self.gate.reached.wait(10), "screening never reached the gate")

    def row(self, key="ai_screening"):
        return next(r for r in self.service.phases()["phases"] if r["key"] == key)


class PauseStopResume(Base):
    def test_pause_keeps_the_item_in_flight_and_resume_finishes_without_duplicates(self):
        self.start()
        self.assertEqual(self.row()["status"], "RUNNING")
        self.assertEqual(self.row()["actions"], ["PAUSE", "STOP"])
        self.service.pause_phase("ai_screening")
        self.assertEqual(self.row()["status"], "RUNNING"); self.assertIn("pausing", self.row()["note"])
        self.gate.release.set(); join(self.service)
        state = self.store.get_state(REVIEW_ID)
        self.assertEqual(len(live(state)), 1, "the item in flight was kept, nothing after it started")
        self.assertEqual(state["status"], "running", "the review's own status is untouched")
        self.assertEqual(self.row()["status"], "PAUSED")
        self.assertEqual(self.row()["actions"], ["RESUME", "STOP", "RERUN", "RESET"])
        self.assertIsNone(self.service._run_error)
        actions = [e["action"] for e in self.store.events(REVIEW_ID)]
        self.assertIn("phase_pause_requested", actions); self.assertIn("phase_paused", actions)
        # a run request while paused is refused; resume is the way on
        with self.assertRaises(RuntimeError):
            self.service.start_run()
        self.gate.release.set()
        self.service.resume_phase("ai_screening"); join(self.service)
        state = self.store.get_state(REVIEW_ID)
        self.assertEqual(len(live(state)), 4)
        self.assertEqual(len(screening_events(self.store)), 4, "no record was screened twice")
        self.assertIsNone(state.get("execution_control"))

    def test_stop_then_resume_and_stop_from_paused(self):
        self.start()
        self.service.stop_phase("ai_screening")
        self.assertEqual(self.row()["status"], "STOPPING"); self.assertEqual(self.row()["actions"], [])
        self.gate.release.set(); join(self.service)
        self.assertEqual(self.row()["status"], "STOPPED")
        self.assertEqual(len(live(self.store.get_state(REVIEW_ID))), 1)
        self.assertEqual(self.row()["actions"], ["RESUME", "RERUN", "RESET"])
        self.service.resume_phase("ai_screening"); join(self.service)
        self.assertEqual(len(live(self.store.get_state(REVIEW_ID))), 4)
        self.assertEqual(len(screening_events(self.store)), 4)

    def test_stop_from_paused_is_immediate(self):
        self.start(); self.service.pause_phase("ai_screening"); self.gate.release.set(); join(self.service)
        self.assertEqual(self.row()["status"], "PAUSED")
        self.service.stop_phase("ai_screening")
        self.assertEqual(self.row()["status"], "STOPPED")
        self.assertIn("phase_stopped", [e["action"] for e in self.store.events(REVIEW_ID)])


class Concurrency(Base):
    def test_repeated_pause_is_one_request_and_stop_supersedes_pause(self):
        self.start()
        self.service.pause_phase("ai_screening"); self.service.pause_phase("ai_screening")
        requests = [e for e in self.store.events(REVIEW_ID) if e["action"] == "phase_pause_requested"]
        self.assertEqual(len(requests), 1, "a second press is the same request")
        self.service.stop_phase("ai_screening")
        self.assertEqual((self.store.get_state(REVIEW_ID)["execution_control"] or {}).get("state"), "stop_requested")
        with self.assertRaises(RuntimeError):
            self.service.pause_phase("ai_screening")      # already stopping
        self.gate.release.set(); join(self.service)
        self.assertEqual(self.row()["status"], "STOPPED")


class InvalidTransitions(Base):
    def test_backend_refuses_what_the_state_does_not_allow(self):
        self.to_screening()
        with self.assertRaises(RuntimeError):
            self.service.pause_phase("ai_screening")        # READY, not running
        with self.assertRaises(RuntimeError):
            self.service.resume_phase("ai_screening")       # nothing paused
        with self.assertRaises(RuntimeError):
            self.service.pause_phase("synthesis")           # one action: no pause
        with self.assertRaises(RuntimeError):
            self.service.stop_phase("deduplication")
        with self.assertRaises(ValueError):
            self.service.reset_phase("criteria", "x")       # not an execution
        with self.assertRaises(ValueError):
            self.service.reset_phase("human_screening", "x")
        self.start()
        with self.assertRaises(RuntimeError):
            self.service.rerun_phase("ai_screening", "x")   # running
        with self.assertRaises(RuntimeError):
            self.service.reset_phase("ai_screening", "x")
        self.gate.release.set(); join(self.service)

    def test_capabilities_per_phase(self):
        self.assertEqual(PHASE_CONTROLS["criteria"], frozenset()); self.assertEqual(PHASE_CONTROLS["human_screening"], frozenset())
        self.assertNotIn("pause", PHASE_CONTROLS["deduplication"]); self.assertNotIn("pause", PHASE_CONTROLS["synthesis"])
        self.assertIn("pause", PHASE_CONTROLS["ai_screening"]); self.assertIn("pause", PHASE_CONTROLS["retrieval"])
        self.assertEqual(MULTI_AGENT_PHASES["ai_screening"]["controls"], "phase")
        for ph in ("criteria", "search", "deduplication"):
            self.service.run_phase(ph)
        row = self.row(); self.assertEqual(row["details"]["evaluators"]["controls"], "phase")
        self.assertEqual(self.row("deduplication")["actions"], ["VIEW", "RERUN", "RESET"])
        self.assertEqual(self.row("criteria")["actions"], ["VIEW"])


class RerunAndReset(Base):
    mode = "step_by_step"

    def test_rerun_after_completion_replaces_outputs_and_invalidates_downstream(self):
        self.to_screening(); self.gate.release.set()
        self.service.run_phase("ai_screening"); self.service.run_phase("retrieval")
        state = self.store.get_state(REVIEW_ID)
        self.assertTrue(live(state, "retrieval")); self.assertTrue(live(state, "fulltext_eligibility"))
        self.assertEqual(self.row()["status"], "COMPLETED"); self.assertEqual(self.row()["actions"], ["VIEW", "RERUN", "RESET"])
        self.assertIn("Full-text retrieval", self.row()["reset_scope"]["withdraws_downstream"])
        self.service.rerun_phase("ai_screening", "criteria clarified"); join(self.service)
        state = self.store.get_state(REVIEW_ID)
        self.assertEqual(len(live(state)), 4); self.assertEqual(len(screening_events(self.store)), 8)
        self.assertFalse(live(state, "retrieval"), "automated decisions may change: what stood on them is withdrawn")
        self.assertFalse(live(state, "fulltext_eligibility")); self.assertIsNone(state.get("fulltext_complete"))
        reset = next(e for e in reversed(self.store.events(REVIEW_ID)) if e["action"] == "phase_reset")
        self.assertTrue(json.loads(reset["input_json"])["downstream_invalidated"])
        self.assertEqual(self.row()["status"], "COMPLETED"); self.assertEqual(self.row("retrieval")["status"], "READY")

    def test_reset_leaves_the_phase_ready_and_runs_nothing(self):
        self.to_screening(); self.gate.release.set(); self.service.run_phase("ai_screening")
        self.service.reset_phase("ai_screening", "start over")
        self.assertEqual(self.row()["status"], "READY"); self.assertFalse(self.service.agent_running)
        self.assertEqual(len(live(self.store.get_state(REVIEW_ID))), 0)
        self.assertEqual(len(screening_events(self.store)), 4, "a reset runs nothing")

    def test_deduplication_reset_does_not_cascade(self):
        self.to_screening(); self.gate.release.set(); self.service.run_phase("ai_screening")
        self.service.reset_phase("deduplication", "re-check duplicates")
        state = self.store.get_state(REVIEW_ID)
        self.assertEqual(len(live(state)), 4, "screening is not withdrawn by a deduplication reset")
        self.assertIsNone(state.get("deduplicated")); self.assertEqual(len(state["records"]), 4)
        self.service.run_phase("deduplication")
        self.assertTrue(self.store.get_state(REVIEW_ID).get("deduplicated"))


class HumanDecisionsSurviveARerun(Base):
    mode = "step_by_step"; checkpoints = ["screening"]

    def test_reviewer_decisions_are_kept_and_downstream_is_not_invalidated(self):
        self.to_screening(); self.gate.release.set(); self.service.run_phase("ai_screening")
        for _ in range(8):
            actions = [a for a in self.service.queue()["actions"] if a["kind"] == "evidence_decision"]
            if not actions:
                break
            rid = actions[0]["target_id"]; d, r = DECISIONS[rid]
            self.service.submit(rid, d, r, note="mine"); self.service.run()
        if statuses(self.service.phases())["human_screening"] in {"AWAITING_HUMAN", "READY"}:
            self.service.run_phase("human_screening")
        self.service.run_phase("retrieval")
        before = self.store.get_state(REVIEW_ID)
        human = {k: v["human_final_decision"]["decision"] for k, v in live(before).items()}
        self.assertEqual(len(human), 4); retrieval_before = set(live(before, "retrieval"))
        self.assertTrue(retrieval_before)
        self.assertFalse(self.row()["reset_scope"]["withdraws_downstream"], "nothing stands on an automated decision")
        self.service.reset_phase("ai_screening", "second look by the agents")
        state = self.store.get_state(REVIEW_ID)
        for k, v in live(state).items():
            self.assertEqual(v["human_final_decision"]["decision"], human[k], "the reviewer's decision survives")
            self.assertIsNone(v.get("agent_decision_a")); self.assertTrue(v.get("reset"))
            self.assertEqual(len(v["assessment_history"]), 1, "the previous votes are archived on the entry")
        self.assertEqual(set(live(state, "retrieval")), retrieval_before, "downstream stood on human decisions: kept")
        self.assertEqual(state.get("fulltext_complete"), before.get("fulltext_complete"), "downstream flags untouched")
        reset = next(e for e in reversed(self.store.events(REVIEW_ID)) if e["action"] == "phase_reset")
        self.assertEqual(sorted(json.loads(reset["input_json"])["human_decisions_kept"]), sorted(human))
        self.service.run_phase("ai_screening")
        state = self.store.get_state(REVIEW_ID)
        for k, v in live(state).items():
            self.assertEqual(v["human_final_decision"]["decision"], human[k])
            self.assertIsNotNone(v.get("agent_decision_a")); self.assertFalse(v.get("reset"))
            self.assertEqual(len(v["assessment_history"]), 1)


class HumanInTheLoop(Base):
    mode = "human_in_loop"; checkpoints = ["screening", "final"]

    def test_pause_and_resume_then_the_human_gate(self):
        self.start(); self.service.pause_phase("ai_screening"); self.gate.release.set(); join(self.service)
        self.assertEqual(self.row()["status"], "PAUSED")
        self.service.resume_phase("ai_screening"); join(self.service)
        state = self.store.get_state(REVIEW_ID)
        self.assertEqual(len(live(state)), 4)
        self.assertTrue(state["status"].startswith("awaiting_human")); self.assertEqual(state.get("pending_gate"), "evidence_human_review")


class StepByStep(Base):
    mode = "step_by_step"

    def test_pause_within_a_step_and_resume_runs_only_that_phase(self):
        self.start()                                    # the button runs the next phase: screening
        self.service.pause_phase("ai_screening"); self.gate.release.set(); join(self.service)
        self.assertEqual(self.row()["status"], "PAUSED")
        self.service.resume_phase("ai_screening"); join(self.service)
        s = statuses(self.service.phases())
        self.assertEqual(s["ai_screening"], "COMPLETED"); self.assertEqual(s["retrieval"], "READY", s)
        self.assertFalse(live(self.store.get_state(REVIEW_ID), "retrieval"), "nothing downstream ran")


class RestartAfterPauseOrStop(Base):
    def test_a_new_process_sees_the_pause_and_resumes_from_the_store(self):
        self.start(); self.service.pause_phase("ai_screening"); self.gate.release.set(); join(self.service)
        from kherad.application import HumanReviewService
        from kherad.application.composition import build_default_orchestrator
        fresh = HumanReviewService(self.store, REVIEW_ID, "researcher", build_default_orchestrator(REVIEW_ID, self.store),
                                   orchestrator_factory=lambda: build_default_orchestrator(REVIEW_ID, self.store))
        row = next(r for r in fresh.phases()["phases"] if r["key"] == "ai_screening")
        self.assertEqual(row["status"], "PAUSED")
        with self.assertRaises(RuntimeError):
            fresh.start_run()
        fresh.resume_phase("ai_screening"); join(fresh)
        self.assertEqual(len(live(self.store.get_state(REVIEW_ID))), 4)
        self.assertEqual(len(screening_events(self.store)), 4)


class AStopTheProcessDidNotLiveToRecord(Base):
    def test_a_stop_requested_before_a_restart_reads_as_stopped_and_can_be_resumed(self):
        """The request is in the state; the thread that would settle it died with the process."""
        self.start(); self.service.stop_phase("ai_screening")
        self.assertEqual(self.row()["status"], "STOPPING")
        from kherad.application import HumanReviewService
        from kherad.application.composition import build_default_orchestrator
        fresh = HumanReviewService(self.store, REVIEW_ID, "researcher", build_default_orchestrator(REVIEW_ID, self.store),
                                   orchestrator_factory=lambda: build_default_orchestrator(REVIEW_ID, self.store))
        row = next(r for r in fresh.phases()["phases"] if r["key"] == "ai_screening")
        self.assertEqual(row["status"], "STOPPED")
        self.assertEqual(row["actions"], ["RESUME", "RERUN", "RESET"])
        self.assertIn("restarted", row["note"])
        self.gate.release.set(); join(self.service)
        fresh.resume_phase("ai_screening"); join(fresh)
        self.assertEqual(len(live(self.store.get_state(REVIEW_ID))), 4)
        self.assertEqual(len(screening_events(self.store)), 4, "no record was screened twice")


class PauseOnTheLastItem(Base):
    def test_a_pause_that_lands_on_the_last_item_is_spent_and_resume_continues(self):
        self.gate.after = 4                                   # the demo has four records
        self.start()
        self.service.pause_phase("ai_screening"); self.gate.release.set(); join(self.service)
        state = self.store.get_state(REVIEW_ID)
        self.assertEqual(len(live(state)), 4)
        self.assertEqual((state.get("execution_control") or {}).get("state"), "paused")
        self.assertEqual(self.row()["status"], "COMPLETED", "the phase finished under the pause")
        self.service.resume_phase("ai_screening"); join(self.service)
        state = self.store.get_state(REVIEW_ID)
        self.assertIsNone(state.get("execution_control"))
        self.assertTrue(state.get("screening_complete")); self.assertTrue(live(state, "retrieval"), "the review went on")
        self.assertEqual(len(screening_events(self.store)), 4)


class ACompletedReviewOffersNothingItWouldRefuse(Base):
    """The panel must not show a button the service is right to refuse."""

    def test_no_run_rerun_or_reset_once_the_review_is_signed_off(self):
        for phase in ("criteria", "search", "deduplication", "ai_screening", "retrieval",
                      "ai_eligibility", "extraction", "risk_bias", "synthesis", "prisma", "completion"):
            if statuses(self.service.phases())[phase] != "COMPLETED":
                self.service.run_phase(phase)
        self.assertEqual(self.store.get_state(REVIEW_ID)["status"], "completed")
        table = self.service.phases()
        self.assertTrue(table["review_complete"])
        self.assertIn("new configuration version", table["closed_reason"])
        self.assertIsNone(table["next_action"])
        for row in table["phases"]:
            self.assertTrue(set(row["actions"]) <= {"VIEW", "OPEN_REVIEW"}, (row["key"], row["actions"]))
            self.assertIn(row["action"], {None, "VIEW", "OPEN_REVIEW"}, row["key"])
        # And the service still refuses, so the two agree instead of contradicting.
        for call in (lambda: self.service.reset_phase("retrieval", "try the new route"),
                     lambda: self.service.rerun_phase("retrieval", "try the new route"),
                     lambda: self.service.run_phase("retrieval")):
            with self.assertRaises(RuntimeError):
                call()


class StopTheWholeRun(Base):
    """A researcher watching a run go wrong should not have to name a phase."""

    def start_running(self):
        self.to_screening()
        self.assertTrue(self.service.start_run().get("started"))
        self.assertTrue(self.gate.reached.wait(10), "the run never reached the gate")

    def test_stop_ends_the_run_after_the_current_item_and_keeps_it(self):
        self.start_running()
        table = self.service.stop_run("this is the wrong query")
        self.assertEqual(table["run_control"]["state"], "stop_requested")
        self.assertEqual(table["run_control"]["scope"], "review")
        self.assertTrue(table["run_control"]["settling"])
        self.gate.release.set(); join(self.service)
        state = self.store.get_state(REVIEW_ID)
        self.assertEqual(len(live(state)), 1, "the item in flight was finished and kept")
        self.assertEqual(state["status"], "running", "stopping the agents is not an outcome of the review")
        self.assertEqual((state.get("execution_control") or {}).get("state"), "stopped")
        actions = [e["action"] for e in self.store.events(REVIEW_ID)]
        self.assertIn("run_stop_requested", actions)
        self.assertIn("phase_stopped", actions)

    def test_resume_carries_on_without_redoing_anything(self):
        self.start_running()
        self.service.stop_run("hold on")
        self.gate.release.set(); join(self.service)
        self.gate.release.set()
        self.service.resume_run(); join(self.service)
        state = self.store.get_state(REVIEW_ID)
        self.assertEqual(len(live(state)), 4)
        self.assertEqual(len(screening_events(self.store)), 4, "nothing was screened twice")
        self.assertIsNone(state.get("execution_control"))

    def test_pause_then_stop_supersedes_and_a_repeat_is_one_request(self):
        self.start_running()
        self.service.pause_run("wait")
        self.service.pause_run("wait")
        self.assertEqual(len([e for e in self.store.events(REVIEW_ID) if e["action"] == "run_pause_requested"]), 1)
        self.service.stop_run("actually stop")
        self.assertEqual((self.store.get_state(REVIEW_ID)["execution_control"] or {}).get("state"), "stop_requested")
        self.service.stop_run("again")
        self.assertEqual(len([e for e in self.store.events(REVIEW_ID) if e["action"] == "run_stop_requested"]), 1)
        self.gate.release.set(); join(self.service)

    def test_it_is_refused_when_nothing_is_running(self):
        self.to_screening()
        for call in (self.service.stop_run, self.service.pause_run):
            with self.assertRaises(RuntimeError):
                call("nothing to stop")
        with self.assertRaises(RuntimeError):
            self.service.resume_run()


class ResettingAnEmptyPhase(Base):
    """A reset must leave an empty collection empty, not null it."""

    def test_a_cascade_over_phases_that_never_ran_keeps_them_readable(self):
        self.gate.release.set()
        for phase in ("criteria", "search", "deduplication", "ai_screening"):
            self.service.run_phase(phase)
        state = self.store.get_state(REVIEW_ID)
        for key in ("retrieval", "fulltext_eligibility", "extraction", "risk_of_bias"):
            self.assertEqual(state.get(key) or {}, {}, f"{key} should be empty before the reset")
        self.service.reset_phase("ai_screening", "criteria were clarified")
        state = self.store.get_state(REVIEW_ID)
        for key in ("retrieval", "fulltext_eligibility", "extraction", "risk_of_bias"):
            self.assertIsNotNone(state.get(key, {}), f"{key} was nulled by the cascade")
        # The views that read those collections must still answer.
        self.assertTrue(self.service.queue()["review_id"])
        self.assertTrue(self.service.overview()["counts"] is not None)
        self.assertTrue(self.service.phases()["phases"])
        self.assertEqual(self.store.reconstruct_state(REVIEW_ID), state)


class PhaseRunsInTheBackground(Base):
    """The panel's Run button must not hold an HTTP request for the whole phase.

    It did: the browser gave up minutes into a six-thousand-record screen, the
    header showed nothing running, and a working review looked stopped.
    """
    mode = "step_by_step"

    def test_start_phase_returns_at_once_and_the_header_can_see_the_run(self):
        self.to_screening()
        started = self.service.start_phase("ai_screening")
        self.assertEqual(started, {"started": True})
        self.assertTrue(self.gate.reached.wait(10), "screening never started")
        self.assertTrue(self.service.agent_running, "the run thread is what the header reports")
        self.assertEqual(self.service.busy_with()["kind"], "run")
        self.gate.release.set(); join(self.service)
        self.assertIsNone(self.service._run_error)
        self.assertEqual(self.row()["status"], "COMPLETED")
        self.assertEqual(len(live(self.store.get_state(REVIEW_ID))), 4)

    def test_it_refuses_a_phase_that_is_not_next_before_starting_anything(self):
        with self.assertRaises(RuntimeError):
            self.service.start_phase("retrieval")
        self.assertFalse(self.service.agent_running)

    def test_a_second_start_while_running_is_not_a_second_run(self):
        self.to_screening(); self.service.start_phase("ai_screening")
        self.assertTrue(self.gate.reached.wait(10))
        with self.assertRaises(RuntimeError):
            self.service.start_phase("ai_screening")
        self.gate.release.set(); join(self.service)


class AFailedRunIsLogged(Base):
    def test_the_exception_reaches_the_log_with_its_traceback_as_well_as_the_overview(self):
        def work():
            raise RuntimeError("the planner exploded")
        with self.assertLogs("kherad.application.service.running", level="ERROR") as logs:
            self.service._launch_thread(work); join(self.service)
        self.assertEqual(self.service._run_error, "RuntimeError: the planner exploded")
        self.assertIn("run failed", logs.output[0])
        self.assertIn("Traceback", logs.output[0])
