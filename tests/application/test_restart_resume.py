"""Stop the process, start it again, carry on — in each execution mode.

"Restart" here is the real thing: the service and orchestrator objects are
discarded, the SQLite file is reopened from disk, and everything is rebuilt from
the persisted state alone. What must survive: completed work stays completed,
pending work stays pending, an open human checkpoint is still open, and nothing
already done is done again.
"""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from examples.research_demo_review import RECORDS, OfflineAdapter, build_review
from kherad.application import HumanReviewService
from kherad.application.automation import run_unattended
from kherad.application.composition import build_default_orchestrator
from kherad.domain.audits import validate_completion
from kherad.domain.state import new_event_id
from kherad.infrastructure.store import ReviewStateStore

REVIEW_ID = "demo-readmission-review"


def _open(root: Path):
    """Reopen the review from disk as a fresh process would."""
    store = ReviewStateStore(root / "review.sqlite3")
    service = HumanReviewService(store, REVIEW_ID, "runner", build_default_orchestrator(REVIEW_ID, store),
                                 adapters={"pubmed": OfflineAdapter(RECORDS)},
                                 orchestrator_factory=lambda: build_default_orchestrator(REVIEW_ID, store))
    return store, service


def _fresh(tmp: Path, policy: dict | None) -> Path:
    store, root = build_review(tmp)
    if policy is not None:
        config = {**store.get_state(REVIEW_ID)["review_config"], "execution_policy": policy}
        store.record_event(REVIEW_ID, event_id=new_event_id(REVIEW_ID, "config"), agent="human",
                           action="review_configuration_updated", state_update={"review_config": config})
    store.close()
    store, service = _open(root)
    service.search_metadata({"query": "readmission", "sources": ["pubmed"]})
    store.close()
    return root


def _screening_events(store):
    return [e for e in store.events(REVIEW_ID) if e["action"] == "screen_title_abstract"]


class RestartAutomated(unittest.TestCase):
    def test_a_run_interrupted_mid_screening_resumes_and_completes(self):
        tmp = tempfile.TemporaryDirectory(); self.addCleanup(tmp.cleanup)
        root = _fresh(Path(tmp.name), {"mode": "automated", "allow_heuristic_evaluators": True})
        store, service = _open(root)
        # Resolve the two gates before screening, then advance a few steps into
        # screening and "crash" there. A bare orchestrator.run() opens gates; it is
        # the runner that resolves them per policy, so the runner drives to the
        # gate and a bounded run() does the interrupted part.
        run_unattended(service, max_gates=2)
        service.orchestrator.max_steps = 3
        service.run()
        before = store.get_state(REVIEW_ID)
        screened_before = set(before.get("screening") or {})
        events_before = len(_screening_events(store))
        self.assertTrue(screened_before, "nothing was screened before the restart, so the test proves nothing")
        del service; store.close()

        store, service = _open(root)                     # the restart
        self.assertEqual(set(store.get_state(REVIEW_ID)["screening"]), screened_before)
        result = run_unattended(service, max_gates=60)
        state = store.get_state(REVIEW_ID)
        self.assertEqual(state["status"], "completed", result.reason)
        # Nothing screened before the restart was screened again.
        after = _screening_events(store)
        self.assertEqual(len(after), events_before + (len(state["screening"]) - len(screened_before)))
        self.assertTrue(validate_completion(state).complete)
        self.assertEqual(store.reconstruct_state(REVIEW_ID), state)


class RestartHumanInTheLoop(unittest.TestCase):
    def test_an_open_checkpoint_survives_a_restart(self):
        tmp = tempfile.TemporaryDirectory(); self.addCleanup(tmp.cleanup)
        root = _fresh(Path(tmp.name), None)
        store, service = _open(root)
        result = run_unattended(service)
        self.assertEqual(result.stopped_at, "evidence_human_review")
        open_before = [i for i in store.get_state(REVIEW_ID)["human_review_queue"] if i["status"] == "open"]
        self.assertEqual(len(open_before), 1)
        del service; store.close()

        store, service = _open(root)                     # the restart
        state = store.get_state(REVIEW_ID)
        self.assertEqual(state["pending_gate"], "evidence_human_review")
        open_after = [i for i in state["human_review_queue"] if i["status"] == "open"]
        self.assertEqual(open_after, open_before, "the open checkpoint changed across the restart")
        # The rebuilt orchestrator knows about it without being told.
        service.orchestrator._restore_pending_human()
        self.assertEqual(service.orchestrator.pending_human.input["gate_id"], open_before[0]["gate_id"])
        # And the reviewer can act on it exactly as if nothing had happened.
        record = next(a for a in service.queue()["actions"] if a["kind"] == "evidence_decision")["target_id"]
        service.submit(record, "include")
        self.assertEqual(store.get_state(REVIEW_ID)["screening"][record]["human_final_decision"]["decision"], "include")
        # Running again does not re-screen the records already assessed.
        n = len(_screening_events(store))
        run_unattended(service)
        self.assertEqual(len(_screening_events(store)), n)

    def test_automated_mode_never_waits_for_a_person_after_a_restart(self):
        tmp = tempfile.TemporaryDirectory(); self.addCleanup(tmp.cleanup)
        root = _fresh(Path(tmp.name), {"mode": "automated", "allow_heuristic_evaluators": True})
        from kherad.domain.execution import ExecutionPolicy
        for _ in range(4):                                # restart repeatedly, mid-run
            store, service = _open(root)
            service.orchestrator.max_steps = 4
            result = run_unattended(service, max_gates=1)  # one checkpoint per "process lifetime"
            state = store.get_state(REVIEW_ID)
            # The orchestrator may pause on a gate; what must never happen is the
            # runner stopping at one the policy says a person must answer.
            self.assertNotIn(result.stopped_at, {"evidence_human_review", "complete_review"}, result.reason)
            if str(state["status"]).startswith("awaiting_human"):
                policy = ExecutionPolicy.from_state(state)
                self.assertFalse(policy.gate_requires_human(state["pending_gate"]),
                                 f"automated mode is waiting on {state['pending_gate']}")
            store.close()
        store, service = _open(root)
        run_unattended(service, max_gates=60)
        self.assertEqual(store.get_state(REVIEW_ID)["status"], "completed")
