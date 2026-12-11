"""Mode C: the researcher runs one phase at a time, and the backend holds the order.

Same workflow, same state machine, same ledger as the other two modes — the only
difference is that each call advances exactly one phase and stops.
"""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from kherad.domain.audits import validate_completion
from kherad.domain.execution import PHASE_ORDER_KEYS, ExecutionPolicy
from tests.support.demo_review import DECISIONS, REVIEW_ID, demo_service, statuses


class StepByStep(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(); self.addCleanup(self.tmp.cleanup)
        self.store, self.service = demo_service(Path(self.tmp.name), ["screening", "eligibility", "final"])

    def test_phases_run_one_at_a_time_in_order_and_nothing_runs_ahead(self):
        s = statuses(self.service.phases())
        self.assertEqual(s["criteria"], "READY")
        self.assertTrue(all(s[k] == "NOT_STARTED" for k in PHASE_ORDER_KEYS if k not in {"criteria", "human_screening", "human_eligibility"}), s)

        # Out of order is refused by the backend, not merely greyed out.
        with self.assertRaises(RuntimeError):
            self.service.run_phase("ai_screening")

        s = statuses(self.service.run_phase("criteria"))
        self.assertEqual(s["criteria"], "COMPLETED"); self.assertEqual(s["search"], "READY")
        self.assertEqual(len(self.store.get_state(REVIEW_ID).get("screening") or {}), 0, "screening ran ahead")

        s = statuses(self.service.run_phase("search"))
        self.assertEqual(s["search"], "COMPLETED"); self.assertEqual(s["deduplication"], "READY")

        s = statuses(self.service.run_phase("deduplication"))
        self.assertEqual(s["deduplication"], "COMPLETED"); self.assertEqual(s["ai_screening"], "READY")
        self.assertEqual(len(self.store.get_state(REVIEW_ID).get("screening") or {}), 0, "screening ran ahead")

        s = statuses(self.service.run_phase("ai_screening"))
        state = self.store.get_state(REVIEW_ID)
        self.assertEqual(len(state["screening"]), 4, "AI screening did not assess every record")
        self.assertEqual(s["ai_screening"], "COMPLETED")
        # The person's phase is next, and it waits.
        self.assertEqual(s["human_screening"], "AWAITING_HUMAN")
        self.assertTrue(all(v.get("human_final_decision") is None for v in state["screening"].values()))
        self.assertEqual(len(state.get("retrieval") or {}), 0, "retrieval ran ahead of the human decision")

    def test_a_human_phase_is_worked_through_the_ordinary_queue(self):
        for phase in ("criteria", "search", "deduplication", "ai_screening"):
            self.service.run_phase(phase)
        with self.assertRaises(RuntimeError):
            self.service.run_phase("retrieval")          # screening decisions are still the person's
        while True:
            actions = [a for a in self.service.queue()["actions"] if a["kind"] == "evidence_decision"]
            if not actions:
                break
            rid = actions[0]["target_id"]; d, r = DECISIONS[rid]
            self.service.submit(rid, d, r, note="step-by-step reviewer")
            self.service.run()  # the orchestrator raises the next record's gate
        s = statuses(self.service.phases())
        # Every record is decided but the phase's own completion gate is still open;
        # the approval is not a human checkpoint here, so confirming it is a RUN.
        self.assertEqual(s["human_screening"], "READY", s)
        self.service.run_phase("human_screening")
        s = statuses(self.service.phases())
        self.assertEqual(s["human_screening"], "COMPLETED", s)
        self.assertEqual(s["retrieval"], "READY", s)

    def test_the_whole_review_can_be_completed_one_step_at_a_time(self):
        for phase in ("criteria", "search", "deduplication", "ai_screening"):
            self.service.run_phase(phase)
        for _ in range(8):
            actions = [a for a in self.service.queue()["actions"] if a["kind"] == "evidence_decision"]
            if not actions:
                break
            rid = actions[0]["target_id"]; d, r = DECISIONS[rid]
            self.service.submit(rid, d, r, note="x"); self.service.run()
        if statuses(self.service.phases())["human_screening"] in {"AWAITING_HUMAN", "READY"}:
            self.service.run_phase("human_screening")
        # Retrieval, eligibility and extraction are one step per report; a human
        # eligibility checkpoint pauses that step at each record.
        self.service.run_phase("retrieval")
        s = statuses(self.service.phases())
        self.assertEqual(s["human_eligibility"], "AWAITING_HUMAN", s)
        self.assertEqual(s["risk_bias"], "NOT_STARTED", s)
        for _ in range(8):
            actions = [a for a in self.service.queue()["actions"] if a["kind"] == "evidence_decision"]
            if not actions:
                break
            rid = actions[0]["target_id"]
            item = self.store.get_state(REVIEW_ID)["fulltext_eligibility"][rid]
            if item.get("full_text_available") is False:
                self.service.submit(rid, "exclude", "full_text_unavailable", note="no text")
            else:
                self.service.submit(rid, "include", None, note="eligible")
            self.service.run()
        if statuses(self.service.phases())["human_eligibility"] in {"AWAITING_HUMAN", "READY"}:
            self.service.run_phase("human_eligibility")
        for phase in ("retrieval", "ai_eligibility", "extraction", "risk_bias", "synthesis", "prisma"):
            s = statuses(self.service.phases())
            if s[phase] == "COMPLETED":
                continue
            self.assertIn(s[phase], {"READY", "AWAITING_HUMAN"}, (phase, s))
            s = statuses(self.service.run_phase(phase))
            self.assertEqual(s[phase], "COMPLETED", (phase, s))
        # Nothing raises the sign-off unasked: completion is READY, running it
        # opens the gate, and "final" being a human checkpoint it then waits.
        s = statuses(self.service.phases())
        self.assertEqual(s["completion"], "READY", s)
        s = statuses(self.service.run_phase("completion"))
        self.assertEqual(s["completion"], "AWAITING_HUMAN", s)
        self.assertNotEqual(self.store.get_state(REVIEW_ID)["status"], "completed")
        self.service.resolve_gate(True, "signed off step by step")
        state = self.store.get_state(REVIEW_ID)
        self.assertEqual(state["status"], "completed")
        self.assertTrue(validate_completion(state).complete)
        from kherad.agents.reporting import reconcile_prisma
        self.assertEqual(reconcile_prisma(state), [], "stored counters must equal the derived flow")
        self.assertEqual(self.store.reconstruct_state(REVIEW_ID), state)

    def test_reset_withdraws_downstream_and_is_recorded(self):
        for phase in ("criteria", "search", "deduplication", "ai_screening"):
            self.service.run_phase(phase)
        n_before = len(self.store.get_state(REVIEW_ID)["screening"])
        with self.assertRaises(ValueError):
            self.service.reset_phase("ai_screening", "")       # a reason is required
        table = self.service.reset_phase("ai_screening", "criteria were clarified")
        state = self.store.get_state(REVIEW_ID)
        self.assertTrue(all(v.get("withdrawn") for v in state["screening"].values()))
        self.assertEqual(statuses(table)["ai_screening"], "READY")
        self.assertIn("phase_reset", [e["action"] for e in self.store.events(REVIEW_ID)])
        # Rerunning screens the corpus again, without the withdrawn entries counting.
        self.service.run_phase("ai_screening")
        live = [v for v in self.store.get_state(REVIEW_ID)["screening"].values() if not v.get("withdrawn")]
        self.assertEqual(len(live), n_before)


class FullyAutomatedStepMode(unittest.TestCase):
    """Step mode with no human checkpoints: each RUN completes its phase outright."""

    def test_every_phase_completes_on_its_own_run(self):
        tmp = tempfile.TemporaryDirectory(); self.addCleanup(tmp.cleanup)
        store, service = demo_service(Path(tmp.name), [])
        s = statuses(service.phases())
        self.assertEqual(s["human_screening"], "SKIPPED"); self.assertEqual(s["human_eligibility"], "SKIPPED")
        for phase in ("criteria", "search", "deduplication", "ai_screening", "retrieval", "ai_eligibility",
                      "extraction", "risk_bias", "synthesis", "prisma", "completion"):
            s = statuses(service.phases())
            if s[phase] == "COMPLETED":      # eligibility completes with retrieval: one step per report
                continue
            self.assertEqual(s[phase], "READY", (phase, s))
            s = statuses(service.run_phase(phase))
            self.assertEqual(s[phase], "COMPLETED", (phase, s))
            later = PHASE_ORDER_KEYS[PHASE_ORDER_KEYS.index(phase) + 1:]
            ran_ahead = [k for k in later if s[k] in {"COMPLETED", "RUNNING"}
                         and not (phase == "retrieval" and k in {"ai_eligibility", "extraction"})]
            self.assertEqual(ran_ahead, [], (phase, s))
        self.assertEqual(store.get_state(REVIEW_ID)["status"], "completed")


class ExecutionModeSetting(unittest.TestCase):
    """The mode is a run setting: changeable on a running review, validated, and one answer."""

    def test_round_trip_and_validation(self):
        tmp = tempfile.TemporaryDirectory(); self.addCleanup(tmp.cleanup)
        store, service = demo_service(Path(tmp.name), ["screening", "eligibility", "final"])
        service.update_configuration({"execution_policy": {"mode": "automated", "human_checkpoints": []}})
        policy = ExecutionPolicy.from_state(store.get_state(REVIEW_ID))
        self.assertTrue(policy.automated); self.assertEqual(policy.human_checkpoints, frozenset())
        self.assertIs(service.configuration()["screening_policy"]["human_required"], False)
        self.assertEqual(service.phases()["execution_mode"], "automated")

        service.update_configuration({"execution_policy": {"mode": "step_by_step", "human_checkpoints": ["final", "screening"]}})
        policy = ExecutionPolicy.from_state(store.get_state(REVIEW_ID))
        self.assertTrue(policy.step_by_step)
        self.assertEqual(service.phases()["human_checkpoints"], ["screening", "final"])   # canonical order
        self.assertIs(service.configuration()["screening_policy"]["human_required"], True)
        self.assertTrue(service.configuration()["execution_policy"]["allow_heuristic_evaluators"], "deployment flag carried over")

        for bad in ({"mode": "manual"}, {"mode": "automated", "human_checkpoints": ["final"]},
                    {"mode": "human_in_loop", "human_checkpoints": ["nope"]}, "automated"):
            with self.assertRaises(ValueError, msg=bad):
                service.update_configuration({"execution_policy": bad})
