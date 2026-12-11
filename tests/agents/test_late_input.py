"""A full text supplied, or a record added, while the review waits at a completion gate.

Traced on a real review: four PDFs were uploaded while the review sat at
"extraction complete"; the gate was then approved and the phase signed off
with the four reports never assessed.
"""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from kherad.domain.execution import phase_gate_prerequisites
from kherad.domain.state import new_event_id
from tests.support.demo_review import REVIEW_ID, demo_service, statuses


class LateFullText(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(); self.addCleanup(self.tmp.cleanup)
        self.store, self.service = demo_service(Path(self.tmp.name), [])
        for ph in ("criteria", "search", "deduplication", "ai_screening", "retrieval"):
            self.service.run_phase(ph)
        state = self.store.get_state(REVIEW_ID)
        self.assertEqual(state.get("pending_gate"), "fulltext_extraction_complete", "the phase waits at its completion gate")
        self.key = next(k for k, v in state["retrieval"].items() if not v.get("available"))

    def test_upload_at_the_open_gate_withdraws_it_and_the_gate_refuses_until_assessed(self):
        self.service.upload_fulltext(self.key, b"Full text. Methods: adults readmitted within 30 days. " * 40,
                                     filename="paper.txt", content_type="text/plain", note="from the author")
        state = self.store.get_state(REVIEW_ID)
        self.assertIsNone(state.get("pending_gate")); self.assertEqual(state["status"], "running")
        self.assertFalse([i for i in state["human_review_queue"] if i.get("status") == "open"])
        unmet = phase_gate_prerequisites(state, "fulltext_extraction_complete")
        self.assertTrue(any("no eligibility assessment" in u and self.key in u for u in unmet), unmet)
        with self.assertRaises(RuntimeError):
            self.service.resolve_gate(True, "approve anyway")     # no gate is open, and it would be refused
        s = statuses(self.service.phases()); self.assertEqual(s["retrieval"], "READY", s)
        self.service.run_phase("retrieval")
        state = self.store.get_state(REVIEW_ID)
        self.assertTrue(state["retrieval"][self.key].get("available"))
        self.assertIsNot(state["fulltext_eligibility"][self.key].get("full_text_available"), False)
        self.assertEqual(state.get("pending_gate"), "fulltext_extraction_complete", "the gate is raised afresh")
        self.assertEqual(phase_gate_prerequisites(state, "fulltext_extraction_complete"), [])

    def test_a_record_without_a_screening_entry_blocks_screening_complete(self):
        state = self.store.get_state(REVIEW_ID)
        records = dict(state["records"]); records["10.1000/late"] = {"title": "A late record", "doi": "10.1000/late"}
        self.store.record_event(REVIEW_ID, event_id=new_event_id(REVIEW_ID, "x"), agent="human", action="record_hand_searched",
                                state_update={"records": {"10.1000/late": records["10.1000/late"]}})
        unmet = phase_gate_prerequisites(self.store.get_state(REVIEW_ID), "screening_complete")
        self.assertTrue(any("not been screened" in u and "10.1000/late" in u for u in unmet), unmet)


class WithdrawnWorkIsRedone(unittest.TestCase):
    def test_fulltext_agent_extracts_again_when_the_extraction_was_withdrawn(self):
        from kherad.agents.fulltext.agent import FullTextAgent
        state = {"status": "running",
                 "review_config": {"execution_policy": {"mode": "automated", "human_checkpoints": []}},
                 "screening": {"r1": {"automated_final_decision": {"decision": "include", "automated": True}}},
                 "retrieval": {"r1": {"available": True, "artifact_path": "x.txt"}},
                 "fulltext_eligibility": {"r1": {"full_text_available": True,
                                                 "automated_final_decision": {"decision": "include", "automated": True}}},
                 "extraction": {"r1": {"withdrawn": True, "reset": True, "fields": []}}}
        action = FullTextAgent(None, ["adults"], ["n"]).choose_action(state)
        self.assertEqual(action.name, "extract_evidence", action)
        state["extraction"]["r1"] = {"fields": [{"name": "n", "value": 3}]}
        # Extraction is done, so the phase asks which reports describe one study
        # before it is signed off; once that is answered it reaches its gate.
        action = FullTextAgent(None, ["adults"], ["n"]).choose_action(state)
        self.assertEqual(action.name, "link_studies", action)
        state["studies_linked"] = True
        action = FullTextAgent(None, ["adults"], ["n"]).choose_action(state)
        self.assertEqual(action.name, "fulltext_extraction_complete", action)

    def test_risk_of_bias_agent_assesses_again_when_the_assessment_was_withdrawn(self):
        from kherad.agents.risk_bias.agent import RiskBiasAgent
        state = {"status": "running",
                 "review_config": {"execution_policy": {"mode": "automated", "human_checkpoints": []}},
                 "fulltext_eligibility": {"r1": {"full_text_available": True,
                                                 "automated_final_decision": {"decision": "include", "automated": True}}},
                 "extraction": {"r1": {"fields": [{"name": "study_design", "value": "randomised controlled trial"}]}},
                 "risk_of_bias": {"r1": {"withdrawn": True, "reset": True}}}
        action = RiskBiasAgent(None, {}, configured_framework="rob2").choose_action(state)
        # Not skipped: the report is taken up again (assessed, or its framework asked for),
        # rather than the phase declared complete over a withdrawn entry.
        self.assertNotEqual(action.name, "risk_of_bias_complete", action)
        self.assertEqual(action.input.get("report_id"), "r1")
