"""Full-text eligibility and extraction on the same document: what each reads and verifies."""
import tempfile
import unittest
from pathlib import Path

from kherad.agents.extraction import ExtractionTool, link_report_to_study, simple_extractor
from kherad.agents.extraction.verification import verify_extraction
from kherad.agents.fulltext import FullTextEligibilityTool, conservative_eligibility_evaluator


class FullTextTests(unittest.TestCase):
    def test_eligibility_and_configured_extraction(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "paper.txt"
            path.write_text("Population: adults\nAUROC: 92 %\nThis is eligible evidence.", encoding="utf-8")
            state = {"retrieval": {"r1": {"artifact_path": str(path)}}, "prisma": {}}
            eligibility = FullTextEligibilityTool(conservative_eligibility_evaluator).execute(
                state, type("Action", (), {"input": {"report_id": "r1", "criteria": ["population"]}})())
            self.assertEqual(eligibility.result["decision"]["automated_consensus"]["recommendation"], "include")
            extracted = ExtractionTool(simple_extractor).execute(
                {**state, **eligibility.result["state_update"]},
                type("Action", (), {"input": {"report_id": "r1", "document": path.read_text(), "document_hash": "hash", "schema": ["Population", "AUROC"]}})())
            self.assertTrue(extracted.success)
            self.assertEqual(extracted.result["state_update"]["extraction"]["r1"]["fields"][1]["value"], 92.0)
            self.assertFalse(verify_extraction(str(path), extracted.result["state_update"]["extraction"]["r1"]["fields"]).requires_human)
            self.assertEqual(link_report_to_study({}, "r1", "s1"), {"report_study_links": {"r1": "s1"}})

    def test_ambiguous_and_controlled_exclusion(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "paper.txt"
            path.write_text("insufficient evidence", encoding="utf-8")
            result = FullTextEligibilityTool(conservative_eligibility_evaluator).execute(
                {"retrieval": {"r1": {"artifact_path": str(path)}}, "prisma": {}},
                type("Action", (), {"input": {"report_id": "r1", "criteria": ["population"]}})())
            self.assertTrue(result.result["needs_human"])
            path.write_text("animal-only population", encoding="utf-8")
            result = FullTextEligibilityTool(conservative_eligibility_evaluator).execute(
                {"retrieval": {"r1": {"artifact_path": str(path)}}, "prisma": {}},
                type("Action", (), {"input": {"report_id": "r1", "criteria": ["population"]}})())
            # One taxonomy for agents, reviewers and PRISMA: the mock used to name a
            # reason that existed nowhere else, so its exclusions could never be
            # counted under a PRISMA reason.
            self.assertEqual(result.result["decision"]["agent_decision_a"]["exclusion_reason"], "wrong_population")


if __name__ == "__main__":
    unittest.main()
