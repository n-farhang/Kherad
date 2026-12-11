"""What the trace on a real review taught: votes, reasons and counters at full text."""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from kherad.agents.fulltext.tool import EligibilityDecision, Evidence, FullTextEligibilityTool
from kherad.agents.screening.models import normalise_exclusion_reason
from kherad.domain.consensus import automated_decision
from kherad.domain.contracts import Action

DOC = ("Participants were 120 adults aged 40-69 wearing a wrist accelerometer for seven days. "
       "A random forest predicted incident type 2 diabetes; AUROC was 0.81. " * 20)


def decide(decision, spans, reason=None):
    def evaluator(document, criteria, report_id, digest):
        return EligibilityDecision(report_id, decision, list(criteria),
                                   [Evidence(f"C{i}", s, s) for i, s in enumerate(spans)], "r", "low", reason, digest)
    return evaluator


def run(evaluators, tmp):
    txt = Path(tmp) / "10.1000_x.txt"; txt.write_text(DOC, encoding="utf-8")
    tool = FullTextEligibilityTool(evaluator=evaluators, human_required=False)
    state = {"retrieval": {"10.1000/x": {"artifact_path": str(txt), "available": True}}, "records": {"10.1000/x": {}},
             "fulltext_eligibility": {}, "screening": {"10.1000/x": {"automated_final_decision": {"decision": "include"}}},
             "review_config": {"screening_policy": {"human_required": False}}, "prisma": {"reports_not_retrieved": 7}}
    obs = tool.execute(state, Action("assess_fulltext_eligibility", "fulltext_eligibility", {"report_id": "10.1000/x", "criteria": ["adults"]}))
    assert obs.success, obs.message
    return obs.result["state_update"]


class Votes(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(); self.addCleanup(self.tmp.cleanup)

    def test_one_paraphrased_quote_does_not_void_an_include(self):
        spans = ["120 adults aged 40-69", "wrist accelerometer for seven days", "random forest predicted", "AUROC was 0.81",
                 "this sentence is not in the paper"]
        update = run([decide("include", spans)] * 3, self.tmp.name)
        entry = update["fulltext_eligibility"]["10.1000/x"]
        self.assertEqual(entry["agent_decision_a"]["decision"], "include")
        self.assertEqual(entry["agent_decision_a"]["verification"]["grounded"], 4)
        self.assertEqual(entry["automated_final_decision"]["decision"], "include")

    def test_a_vote_citing_nothing_in_the_paper_keeps_the_report_flagged(self):
        update = run([decide("include", ["not here", "nor this"])] * 3, self.tmp.name)
        entry = update["fulltext_eligibility"]["10.1000/x"]
        # Voided, and full text has no "uncertain": a vote that showed nothing cannot
        # exclude, so the report is kept -- and, resting on nothing real, flagged.
        self.assertEqual(entry["agent_decision_a"]["decision"], "include")
        final = entry["automated_final_decision"]
        self.assertEqual((final["decision"], final["standardized_reason"]), ("include", None))
        self.assertTrue(final["needs_verification"]); self.assertNotIn("awaiting_classification", final)

    def test_counters_are_written_with_the_automated_decision_not_incremented(self):
        update = run([decide("include", ["AUROC was 0.81"])] * 3, self.tmp.name)
        self.assertEqual(update["prisma"]["reports_assessed"], 1)
        self.assertEqual(update["prisma"]["reports_not_retrieved"], 0, "counted from entries, not carried over")


class Rules(unittest.TestCase):
    def test_no_consensus_is_never_an_exclusion(self):
        c = {"recommendation": "uncertain", "agreement": "no consensus"}
        self.assertEqual(automated_decision(c, "m", [])["decision"], "include")                       # title/abstract
        d = automated_decision(c, "m", [], phase="eligibility")
        # At full text no consensus is not an exclusion either: the report is kept, for a person to check.
        self.assertEqual((d["decision"], d["standardized_reason"]), ("include", None))
        self.assertTrue(d["needs_verification"])

    def test_reasons_map_onto_the_taxonomy_and_keep_the_wording(self):
        self.assertEqual(normalise_exclusion_reason("wrong_population"), ("wrong_population", "wrong_population"))
        self.assertEqual(normalise_exclusion_reason("publication_type_not_eligible")[0], "wrong_publication_type")
        self.assertEqual(normalise_exclusion_reason("Unpublished preprint, not peer reviewed")[0], "wrong_publication_type")
        self.assertEqual(normalise_exclusion_reason("no accelerometer data; self-report only")[0], "wrong_data_source")
        self.assertEqual(normalise_exclusion_reason("banana"), ("other", "banana"))
        self.assertEqual(normalise_exclusion_reason(None), (None, None))

    def test_a_cue_is_a_whole_word_and_another_fields_nouns_name_no_category(self):
        """ "age" inside "voltage" made a converter's exclusion one for the wrong population."""
        for wording in ("wrong voltage range", "image dataset, not source code", "uses a different sensor",
                        "no trained model", "package-level only", "target hardware is an FPGA"):
            with self.subTest(wording=wording):
                self.assertEqual(normalise_exclusion_reason(wording), ("other", wording))
        for wording, term in (("participants under the age of 18", "wrong_population"), ("wrong age group", "wrong_population"),
                              ("simulation only, no prototype", "wrong_study_design"), ("no comparator", "wrong_intervention"),
                              ("outcome_not_reported", "wrong_outcome")):
            with self.subTest(wording=wording):
                self.assertEqual(normalise_exclusion_reason(wording)[0], term)


class AnAgreementBuiltOnAFabricatedQuote(unittest.TestCase):
    """Three evaluators can agree while one of them cites a sentence that is not
    in the paper. The vote survives -- voiding it would trade a citation defect
    for an exclusion, and at full text that is the error that cannot be
    recovered -- but the decision must not close silently.
    """

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(); self.addCleanup(self.tmp.cleanup)

    def test_it_stands_but_is_marked_for_a_person(self):
        spans = ["120 adults aged 40-69", "wrist accelerometer for seven days", "random forest predicted",
                 "AUROC was 0.81", "this sentence is not in the paper"]
        update = run([decide("include", spans)] * 3, self.tmp.name)
        entry = update["fulltext_eligibility"]["10.1000/x"]
        final = entry["automated_final_decision"]
        self.assertEqual(final["decision"], "include", "the paper is not excluded over a citation")
        self.assertTrue(final["needs_verification"], "an agreement on ungrounded evidence is not a clean one")
        self.assertEqual(final["unverified_evidence"], 3)

    def test_a_clean_agreement_carries_no_concern(self):
        update = run([decide("include", ["120 adults aged 40-69", "AUROC was 0.81"])] * 3, self.tmp.name)
        final = update["fulltext_eligibility"]["10.1000/x"]["automated_final_decision"]
        self.assertEqual(final["decision"], "include")
        self.assertFalse(final["needs_verification"])
        self.assertIsNone(final["unverified_evidence"])
