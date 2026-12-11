"""One workflow, three ways of driving it — and the same review at the end of each.

The fixture is the offline demo: five occurrences of four records, two with full
texts. Everything here runs against the real persisted store, the real
orchestrator and the heuristic evaluators, which the protocol declares it allows.
"""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from examples.research_demo_review import RECORDS, OfflineAdapter, build_review
from kherad.agents.reporting import reconcile_prisma
from kherad.application import HumanReviewService
from kherad.application.automation import run_unattended
from kherad.application.composition import build_default_orchestrator
from kherad.domain.audits import provenance_audit, validate_completion
from kherad.domain.derivations import automated_approvals, derive_prisma_counts
from kherad.domain.execution import ExecutionPolicy
from kherad.domain.state import new_event_id

REVIEW_ID = "demo-readmission-review"


def _review(tmp: Path, policy: dict | None):
    store, _ = build_review(tmp)
    if policy is not None:
        state = store.get_state(REVIEW_ID)
        config = {**state["review_config"], "execution_policy": policy}
        store.record_event(REVIEW_ID, event_id=new_event_id(REVIEW_ID, "config"), agent="human",
                           action="review_configuration_updated", state_update={"review_config": config})
    orchestrator = build_default_orchestrator(REVIEW_ID, store)
    service = HumanReviewService(store, REVIEW_ID, "runner", orchestrator,
                                 adapters={"pubmed": OfflineAdapter(RECORDS)},
                                 orchestrator_factory=lambda: build_default_orchestrator(REVIEW_ID, store))
    service.search_metadata({"query": "readmission", "sources": ["pubmed"]})
    return store, service


class FullyAutomated(unittest.TestCase):
    """Mode A: nobody is asked anything, and the review still has to be right."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(); self.addCleanup(self.tmp.cleanup)
        self.store, self.service = _review(Path(self.tmp.name),
                                           {"mode": "automated", "allow_heuristic_evaluators": True})
        self.result = run_unattended(self.service, max_gates=60)
        self.state = self.store.get_state(REVIEW_ID)

    def test_it_runs_to_completion_without_a_person(self):
        self.assertIsNone(self.result.stopped_at, self.result.reason)
        self.assertEqual(self.state["status"], "completed")
        self.assertTrue(self.state.get("final_approval"))
        self.assertIn("complete_review", {a["gate"] for a in automated_approvals(self.state)})

    def test_no_decision_is_written_where_a_persons_goes(self):
        for phase in ("screening", "fulltext_eligibility"):
            for key, item in self.state[phase].items():
                self.assertIsNone(item.get("human_final_decision"), f"{phase}/{key} has a human decision")
                self.assertTrue(item.get("automated_final_decision", {}).get("automated"), f"{phase}/{key}")

    def test_extraction_actually_happens(self):
        """The bug: extraction only fired on a reviewer's inclusion, so an
        unattended review completed extraction over nothing."""
        included = [k for k, v in self.state["fulltext_eligibility"].items()
                    if v["automated_final_decision"]["decision"] == "include"]
        self.assertTrue(included, "nothing was eligible, so the test proves nothing")
        for key in included:
            self.assertIn(key, self.state["extraction"], f"{key} was included but never extracted")
            self.assertTrue(self.state["extraction"][key].get("fields"))

    def test_synthesis_sees_the_included_studies(self):
        """The bug: synthesis read only human decisions, so it was always narrative over n=0."""
        synthesis = self.state["synthesis"]
        included = [k for k, v in self.state["fulltext_eligibility"].items()
                    if v["automated_final_decision"]["decision"] == "include"]
        self.assertEqual(len(synthesis["groups"]) > 0 or synthesis["result"].get("n", 0) > 0, True,
                         f"synthesis saw no studies although {len(included)} were included")

    def test_risk_of_bias_uncertainty_does_not_block(self):
        """Uncertain domains stay recorded, unadjudicated, and the review still completes."""
        rob = self.state["risk_of_bias"]
        self.assertTrue(rob)
        self.assertTrue(any(any(i["judgment"] in {"unclear", "high"} for i in a["items"]) for a in rob.values()),
                        "the fixture produced no uncertain domain, so the test proves nothing")
        self.assertTrue(all(a.get("final_adjudication") is None for a in rob.values()))

    def test_the_audits_pass_and_the_flow_reconciles(self):
        validation = validate_completion(self.state)
        self.assertTrue(validation.complete, validation.unresolved + validation.errors)
        self.assertEqual(reconcile_prisma(self.state), [])
        self.assertEqual(provenance_audit(self.store.events(REVIEW_ID), self.state), [])
        self.assertEqual(self.store.reconstruct_state(REVIEW_ID), self.state)

    def test_the_study_set_is_accounted_for_at_every_step(self):
        c = derive_prisma_counts(self.state, self.service._repository_counts())
        self.assertEqual((c["records_identified"], c["unique_records"]), (5, 4))
        self.assertEqual(c["records_screened"], 4)
        self.assertEqual(c["records_screened"], c["title_abstract_excluded"] + c["records_requiring_full_text"])
        self.assertEqual(c["records_requiring_full_text"], c["reports_not_retrieved"] + c["reports_assessed"])
        self.assertEqual(c["reports_assessed"], c["reports_included"] + c["reports_excluded"]
                         + c["reports_awaiting_classification"])
        self.assertEqual(len(self.state["extraction"]), c["reports_included"])


class HumanInTheLoop(unittest.TestCase):
    """Mode B: the runner stops at the person's checkpoints and nowhere else."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(); self.addCleanup(self.tmp.cleanup)
        self.store, self.service = _review(Path(self.tmp.name), None)  # legacy protocol

    def test_the_policy_is_derived_from_the_legacy_protocol(self):
        policy = ExecutionPolicy.from_state(self.store.get_state(REVIEW_ID))
        self.assertEqual(policy.mode, "human_in_loop")
        # risk_bias is here because the assessment tool already behaved as
        # though it were: it raised the adjudication gate whenever the review
        # was not fully automated, and the runner then answered it from the
        # worst assessed domain. A review that says human-in-the-loop gets the
        # adjudication it asked for.
        self.assertEqual(policy.human_checkpoints,
                         frozenset({"screening", "eligibility", "risk_bias", "final"}))

    def test_it_stops_at_every_judgment_and_runs_to_sign_off(self):
        """The whole of mode B, end to end: it stops only where a person decides.

        Every record decision, every risk-of-bias adjudication, then sign-off --
        and between them it runs. A stop the reviewer cannot answer, or one the
        runner answers for them, would show up here as a loop that never
        reaches complete_review.
        """
        decisions = {"10.1000/demo.1": "include", "10.1000/demo.2": "include",
                     "10.1000/demo.3": "exclude", "10.1000/demo.4": "exclude"}
        reasons = {"10.1000/demo.3": "wrong_population", "10.1000/demo.4": "wrong_publication_type"}
        stops = []
        for _ in range(40):
            result = run_unattended(self.service)
            stops.append(result.stopped_at)
            if result.stopped_at == "evidence_human_review":
                record = next(a for a in self.service.queue()["actions"]
                              if a["kind"] == "evidence_decision")["target_id"]
                d = decisions.get(record, "include")
                self.service.submit(record, d, reasons.get(record) if d == "exclude" else None, "reviewed")
            elif result.stopped_at in {"risk_bias_human_review", "select_risk_framework"}:
                action = next(a for a in self.service.queue()["actions"]
                              if a["gate"] == result.stopped_at)
                answer = "ai_prediction" if result.stopped_at == "select_risk_framework" else "some_concerns"
                self.service.resolve_gate(True, "adjudicated", decision=answer,
                                          gate_id=action.get("gate_id"))
            elif result.stopped_at == "risk_of_bias_complete":
                # Confirming the phase is the reviewer's too once the
                # assessment is theirs; the runner may not close it for them.
                self.service.resolve_gate(True, "reviewed")
            else:
                break
        self.assertIn("risk_bias_human_review", stops, "mode B never brought the assessment to the reviewer")
        self.assertEqual(result.stopped_at, "complete_review")
        self.assertNotIn("completed", [self.store.get_state(REVIEW_ID)["status"]])
        state = self.store.get_state(REVIEW_ID)
        for item in state["screening"].values():
            self.assertIsNotNone(item.get("human_final_decision"))
            self.assertNotIn("automated_final_decision", item)
        self.service.resolve_gate(True, "signed off")
        self.assertEqual(self.store.get_state(REVIEW_ID)["status"], "completed")
        self.assertTrue(validate_completion(self.store.get_state(REVIEW_ID)).complete)


class ExplicitCheckpoints(unittest.TestCase):
    """A protocol may name exactly which checkpoints are a person's."""

    def test_only_the_named_checkpoints_stop_the_runner(self):
        tmp = tempfile.TemporaryDirectory(); self.addCleanup(tmp.cleanup)
        store, service = _review(Path(tmp.name), {"mode": "human_in_loop", "human_checkpoints": ["final"],
                                                  "allow_heuristic_evaluators": True})
        result = run_unattended(service, max_gates=60)
        self.assertEqual(result.stopped_at, "complete_review", result.reason)
        state = store.get_state(REVIEW_ID)
        self.assertTrue(all(i.get("automated_final_decision") for i in state["screening"].values()))
        service.resolve_gate(True, "signed off")
        self.assertEqual(store.get_state(REVIEW_ID)["status"], "completed")
