"""The guarantees that make this a human-in-the-loop system rather than a pipeline.

Every test here asserts something that must stay true no matter how agentic the
rest of the system becomes: a recommendation is not a decision, an unattended
runner is not a reviewer, and a phase cannot be declared finished over records
nobody decided.
"""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from examples.research_demo_review import RECORDS, OfflineAdapter, build_review
from kherad.application import HumanReviewService, undecided_records
from kherad.application.automation import HUMAN_ONLY_GATES, run_unattended
from kherad.application.composition import build_default_orchestrator
from kherad.domain.audits import validate_completion
from kherad.domain.contracts import HumanDecision
from kherad.domain.derivations import automated_approvals, derive_workflow
from kherad.infrastructure.store import ReviewStateStore


def _service(tmp: Path):
    store, root = build_review(tmp)
    review_id = "demo-readmission-review"
    orchestrator = build_default_orchestrator(review_id, store)
    service = HumanReviewService(store, review_id, "unattended-runner", orchestrator,
                                 adapters={"pubmed": OfflineAdapter(RECORDS)})
    # The runner refuses to approve a search that found nothing, so give the
    # review an evidence base the way the workspace does.
    service.search_metadata({"query": "readmission", "sources": ["pubmed"]})
    return store, service, review_id


class UnattendedRunnerTests(unittest.TestCase):
    """The runner advances process checkpoints and stops at the judgments."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.store, self.service, self.review_id = _service(Path(self.tmp.name))

    def test_the_runner_never_decides_whether_a_record_is_included(self):
        result = run_unattended(self.service)
        self.assertEqual(result.stopped_at, "evidence_human_review")
        state = self.store.get_state(self.review_id)
        for record_id, item in (state.get("screening") or {}).items():
            self.assertIsNone(item.get("human_final_decision"),
                              f"the runner recorded a screening decision for {record_id}")

    def test_an_include_exclude_decision_cannot_be_recorded_as_automated(self):
        run_unattended(self.service)
        self.service.orchestrator._restore_pending_human()
        pending = self.service.orchestrator.pending_human
        self.assertEqual(pending.name, "evidence_human_review")
        with self.assertRaises(RuntimeError) as caught:
            self.service.orchestrator.approve_human(
                HumanDecision(True, "runner", "auto", decision="include", automated=True,
                              workflow_version=1))
        self.assertIn("cannot be resolved automatically", str(caught.exception))

    def test_the_runner_never_signs_the_review_off(self):
        self.assertIn("complete_review", HUMAN_ONLY_GATES)

    def test_automatic_approvals_are_marked_in_state_not_just_noted(self):
        run_unattended(self.service)
        state = self.store.get_state(self.review_id)
        resolved = [i for i in state["human_review_queue"] if i.get("status") == "resolved"]
        self.assertTrue(resolved, "the runner resolved nothing")
        self.assertTrue(all(i.get("automated") is True for i in resolved),
                        "an automatic approval is not marked as one")
        approvals = automated_approvals(state)
        self.assertEqual({a["gate"] for a in approvals}, {i["gate"] for i in resolved})

    def test_the_workspace_reports_that_the_review_ran_itself(self):
        run_unattended(self.service)
        overview = self.service.overview()
        self.assertTrue(overview["automated_approvals"])
        self.assertTrue(all(a["title"] for a in overview["automated_approvals"]))

    def test_a_human_decision_through_the_service_is_never_marked_automated(self):
        run_unattended(self.service)
        record_id = self.service.queue()["actions"][0]["target_id"]
        self.service.submit(record_id, "include")
        item = self.store.get_state(self.review_id)["screening"][record_id]
        self.assertEqual(item["human_final_decision"]["decision"], "include")
        self.assertNotEqual(item["human_final_decision"].get("automated"), True)


class UnattendedEndToEndTests(unittest.TestCase):
    """A full unattended run: every process gate resolved, both judgments left."""

    def test_a_fully_decided_review_still_waits_for_the_reviewer_to_sign_it_off(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        store, service, review_id = _service(Path(tmp.name))
        decisions = {"10.1000/demo.1": "include", "10.1000/demo.2": "include",
                     "10.1000/demo.3": "exclude", "10.1000/demo.4": "exclude"}
        reasons = {"10.1000/demo.3": "wrong_population", "10.1000/demo.4": "wrong_publication_type"}

        for _ in range(40):
            result = run_unattended(service)
            if result.stopped_at == "evidence_human_review":
                action = next(a for a in service.queue()["actions"] if a["kind"] == "evidence_decision")
                record_id = action["target_id"]
                decision = decisions.get(record_id, "include")
                service.submit(record_id, decision, reasons.get(record_id) if decision == "exclude" else None,
                               "audited")
            elif result.stopped_at in {"risk_bias_human_review", "select_risk_framework"}:
                # This review is human-in-the-loop, so the assessment is the
                # reviewer's too; the runner is not allowed to answer it.
                action = next(a for a in service.queue()["actions"] if a["gate"] == result.stopped_at)
                answer = "ai_prediction" if result.stopped_at == "select_risk_framework" else "some_concerns"
                service.resolve_gate(True, "audited", decision=answer, gate_id=action.get("gate_id"))
            elif result.stopped_at == "risk_of_bias_complete":
                # Confirming the phase is the reviewer's too once the
                # assessment is theirs; the runner may not close it for them.
                service.resolve_gate(True, "audited")
            else:
                break
        else:
            self.fail("the unattended run never left the record decisions")

        state = store.get_state(review_id)
        # It got all the way to the end and stopped at the one thing it must not do.
        self.assertEqual(result.stopped_at, "complete_review")
        self.assertEqual(state["status"], "awaiting_human")
        self.assertNotEqual(state.get("status"), "completed")
        self.assertFalse(state.get("final_approval"))

        # Everything it did resolve is marked, and the reviewer's own decisions are not.
        approvals = {a["gate"] for a in automated_approvals(state)}
        self.assertIn("screening_complete", approvals)
        self.assertNotIn("evidence_human_review", approvals)
        for item in state["screening"].values():
            self.assertNotEqual((item.get("human_final_decision") or {}).get("automated"), True)

        # And the reviewer can then complete it, which is the only way it completes.
        service.resolve_gate(True, "checked and approved")
        self.assertEqual(store.get_state(review_id)["status"], "completed")
        validation = validate_completion(store.get_state(review_id))
        self.assertTrue(validation.complete, validation.unresolved + validation.errors)
        self.assertTrue(validation.automated, "the audit does not report that the review ran itself")


class PhaseCompletionTests(unittest.TestCase):
    """A phase gate asserts the phase is done; it must check that it is."""

    def _state_with_undecided(self):
        store = ReviewStateStore(":memory:")
        self.addCleanup(store.close)
        store.create("p", 1, {
            "status": "awaiting_human", "pending_gate": "screening_complete",
            "criteria_approved": True, "search_sufficient": True, "deduplicated": True,
            "screening": {
                "decided": {"human_final_decision": {"decision": "include", "reviewer": "r"}},
                "undecided": {"automated_consensus": {"recommendation": "include", "agreement": "3/3 agreement"},
                              "human_final_decision": None},
            },
            "human_review_queue": [{"gate": "screening_complete", "gate_id": "g", "status": "open",
                                    "input": {"gate": "screening_approval", "gate_id": "g"}}],
        })
        return store

    def test_undecided_records_are_identified(self):
        store = self._state_with_undecided()
        self.assertEqual(undecided_records(store.get_state("p"), "screening"), ["undecided"])

    def test_screening_cannot_be_declared_complete_over_an_undecided_record(self):
        store = self._state_with_undecided()
        from kherad.application.orchestrator import Orchestrator

        class Planner:
            name = "production_review_orchestrator"
            def choose_action(self, state):
                return None

        orchestrator = Orchestrator("p", store, Planner(), {})
        service = HumanReviewService(store, "p", "reviewer", orchestrator)
        with self.assertRaises(RuntimeError) as caught:
            service.resolve_gate(True, "looks done")
        self.assertIn("no human decision", str(caught.exception))

    def test_a_withdrawn_entry_does_not_block_the_phase(self):
        store = self._state_with_undecided()
        state = store.get_state("p")
        state["screening"]["undecided"]["withdrawn"] = True
        store.record_event("p", event_id="w", action="withdraw", state_update={"screening": state["screening"]})
        self.assertEqual(undecided_records(store.get_state("p"), "screening"), [])


class AdjudicationHonestyTests(unittest.TestCase):
    """An adjudication a runner derived is not a reviewer's judgment."""

    def _state(self, automated: bool):
        return {
            "status": "running", "records": {"r1": {"title": "t"}},
            "fulltext_eligibility": {"r1": {"human_final_decision": {"decision": "include"}}},
            "risk_of_bias": {"r1": {"framework": "ai_prediction",
                                    "items": [{"domain": "d", "judgment": "high"}],
                                    "final_adjudication": {"reviewer": "runner", "overall_judgment": "high",
                                                           "automated": automated}}},
        }

    def test_an_automatic_adjudication_is_not_counted_as_human(self):
        stages = {s["key"]: s for s in derive_workflow(self._state(True))["stages"]}
        metrics = stages["risk_of_bias"]["metrics"]
        self.assertEqual(metrics["human_adjudicated"], 0)
        self.assertEqual(metrics["auto_adjudicated"], 1)
        self.assertTrue(any("derived automatically" in w for w in stages["risk_of_bias"]["warnings"]))

    def test_a_reviewer_adjudication_is_counted_as_human(self):
        stages = {s["key"]: s for s in derive_workflow(self._state(False))["stages"]}
        metrics = stages["risk_of_bias"]["metrics"]
        self.assertEqual(metrics["human_adjudicated"], 1)
        self.assertEqual(metrics["auto_adjudicated"], 0)

    def test_the_record_view_distinguishes_them(self):
        from kherad.domain.derivations import record_pipeline_status
        auto = record_pipeline_status(self._state(True), "r1")["risk_of_bias"]
        human = record_pipeline_status(self._state(False), "r1")["risk_of_bias"]
        self.assertEqual((auto["adjudicated"], auto["auto_adjudicated"]), (False, True))
        self.assertEqual((human["adjudicated"], human["auto_adjudicated"]), (True, False))


class CompletionDisclosureTests(unittest.TestCase):
    def test_completion_reports_which_checkpoints_ran_themselves(self):
        state = {
            "human_review_queue": [
                {"gate": "approve_criteria", "status": "resolved", "automated": True},
                {"gate": "search_complete", "status": "resolved"},
            ],
        }
        self.assertEqual(validate_completion(state, require_status=False).automated, ["approve_criteria"])


if __name__ == "__main__":
    unittest.main()


class UnitOfAnalysisTests(unittest.TestCase):
    """Two reports of one study are one observation, not two."""

    @staticmethod
    def _measure(report_id: str, value: float):
        return {"report_id": report_id, "field": "AUROC", "original_value": value,
                "original_metric": "auroc", "normalized_value": value, "normalized_metric": "auroc",
                "units": None, "transformation": "identity", "assumptions": [],
                "evidence_span": f"AUROC: {value}", "standard_error": 0.02}

    def _run(self, links):
        from kherad.agents.synthesis import SynthesisTool
        from kherad.domain.contracts import Action
        studies = {r: {"population": "adults", "outcome": "readmission",
                       "metric": "auroc", "time_horizon": "30d"} for r in ("r1", "r2")}
        action = Action("synthesize_evidence", "evidence_synthesis", {
            "measures": [self._measure("r1", 0.81), self._measure("r2", 0.74)],
            "studies": studies, "allow_meta_analysis": True,
            "report_study_links": links,
        })
        return SynthesisTool().execute({}, action).result["synthesis"]

    def test_independent_reports_may_be_pooled(self):
        payload = self._run({})
        self.assertEqual(payload["method"], "meta-analysis")
        self.assertEqual(payload["validation_issues"], [])

    def test_two_reports_of_one_study_are_not_pooled(self):
        payload = self._run({"r1": "study-a", "r2": "study-a"})
        self.assertNotEqual(payload["method"], "meta-analysis")
        self.assertTrue(any("same study" in issue for issue in payload["validation_issues"]),
                        payload["validation_issues"])


class DocumentProvenanceTests(unittest.TestCase):
    """A document that could not be confirmed must say so where it is decided."""

    def _state(self, verified: bool):
        return {
            "status": "awaiting_human_eligibility", "pending_gate": "evidence_human_review",
            "screening_complete": True,
            "records": {"r1": {"title": "t"}},
            "retrieval": {"r1": {"available": True, "verified": verified,
                                 "verification": "accepted as supplied by the reviewer, but the PDF is only 49 bytes",
                                 "source": "supplied_artifact"}},
            "fulltext_eligibility": {"r1": {"full_text_available": True, "human_final_decision": None}},
            "human_review_queue": [{"gate": "evidence_human_review", "gate_id": "g", "status": "open",
                                    "input": {"target": "fulltext_eligibility", "target_id": "r1"}}],
        }

    def _queue(self, verified: bool):
        store = ReviewStateStore(":memory:")
        self.addCleanup(store.close)
        store.create("d", 1, self._state(verified))
        return HumanReviewService(store, "d", "reviewer").queue()

    def test_the_eligibility_item_carries_whether_the_document_was_confirmed(self):
        item = self._queue(False)["items"][0]
        self.assertEqual(item["retrieval"]["verified"], False)
        self.assertIn("only 49 bytes", item["retrieval"]["verification"])

    def test_a_confirmed_document_is_marked_as_such(self):
        self.assertTrue(self._queue(True)["items"][0]["retrieval"]["verified"])

    def test_the_retrieval_stage_warns_about_unconfirmed_documents(self):
        stages = {s["key"]: s for s in derive_workflow(self._state(False))["stages"]}
        self.assertEqual(stages["retrieval"]["metrics"]["unverified"], 1)
        self.assertTrue(any("could not be confirmed" in w for w in stages["retrieval"]["warnings"]))

    def test_a_confirmed_document_raises_no_warning(self):
        stages = {s["key"]: s for s in derive_workflow(self._state(True))["stages"]}
        self.assertEqual(stages["retrieval"]["metrics"]["unverified"], 0)
        self.assertFalse([w for w in stages["retrieval"]["warnings"] if "could not be confirmed" in w])
